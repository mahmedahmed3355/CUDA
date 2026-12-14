// ============================================================================
//  SCATTER-REDUCE  out[idx[i]] += val[i]  (index_add / scatter_add) — OPTIMIZATION STRATEGIES
// ============================================================================
//  A scatter where colliding writes must be COMBINED (here: summed):
//      for i: out[idx[i]] += val[i]
//  PyTorch index_add_ / scatter_add_ / scatter_reduce, segment sums in GNNs,
//  the backward pass of every gather (embedding gradients, x[col] in SpMV^T),
//  force accumulation in particle codes, assembling finite-element matrices.
//
//  The difficulty depends on the COLLISION RATE = N / M (writes per
//  destination): M = 1K -> 32K additions per address (pure contention);
//  M = 16M -> ~2 per address (almost no contention, random traffic).
//  And float addition is not associative: atomics give a different rounding
//  each run (non-deterministic results).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo gs_scatter_reduce_optimized.cu -o gs_scatter_reduce
//  Run:     ./gs_scatter_reduce
//
//  Strategy list:
//   BASIC
//     1. Global float atomicAdd per element
//     2. Shared-memory privatization (only when M fits: here M <= 8K floats)
//   ADVANCED
//     3. Warp aggregation: __match_any_sync groups lanes with the same index, the group's
//        values are summed with shuffles, one atomic per group
//     4. Sort + reduce-by-key (CUB SortPairs + ReduceByKey) + scatter of the sums: no atomics
//     5. 64-bit fixed-point integer atomics: order-independent, bitwise deterministic
//     6. PUSH -> PULL: build once the CSR list of contributors per destination, then each
//        destination GATHERS and sums its own values (no atomics, deterministic, reusable)
//   COMBINED
//     7. Collision sweep M = 1K / 1M / 16M + determinism check (two runs compared bitwise)
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error: %s (%s:%d)\n",                 \
                         cudaGetErrorString(err__), __FILE__, __LINE__);      \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)
#define CUDA_KERNEL_CHECK() CUDA_CHECK(cudaGetLastError())

constexpr int BLOCK = 256;
constexpr int SMEM_MAX_M = 8192;                // 32 KB of float bins
constexpr double FIX = 1099511627776.0;         // 2^40: fixed-point scale for |val| <= 1
constexpr unsigned FULL_MASK = 0xffffffffu;

struct AddF { __host__ __device__ float operator()(float a, float b) const { return a + b; } };


// ============================================================
// 1. GLOBAL FLOAT ATOMICS
// ============================================================
// Definition: atomicAdd(&out[idx[i]], val[i]).
// Idea: let L2 serialize colliding additions (float atomics are native).
// Advantages: one line, any M. Disadvantages: hot destinations serialize;
//   result rounding depends on the order -> not reproducible.

__global__ void __launch_bounds__(BLOCK)
r_atomic(const int* __restrict__ idx, const float* __restrict__ val, float* __restrict__ out, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) atomicAdd(&out[idx[i]], val[i]);
}


// ============================================================
// 2. SHARED-MEMORY PRIVATIZATION (small M)
// ============================================================
// Definition: a private copy of all M sums per block in shared memory,
//   grid-stride accumulation, merge with one global atomic per bin.
// Idea: exactly the histogram trick, with float values.
// Advantages: contention moves on chip. Disadvantages: only for small M.

__global__ void __launch_bounds__(BLOCK)
r_shared(const int* __restrict__ idx, const float* __restrict__ val, float* __restrict__ out, int n, int m)
{
    __shared__ float s[SMEM_MAX_M];
    for (int q = threadIdx.x; q < m; q += BLOCK) s[q] = 0.0f;
    __syncthreads();
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += gridDim.x * BLOCK) atomicAdd(&s[idx[i]], val[i]);
    __syncthreads();
    for (int q = threadIdx.x; q < m; q += BLOCK) if (s[q] != 0.0f) atomicAdd(&out[q], s[q]);
}


// ============================================================
// 3. WARP AGGREGATION WITH VALUE REDUCTION
// ============================================================
// Definition: peers = __match_any_sync(idx). Every lane broadcasts its
//   value in 32 uniform shuffle steps; each lane adds the values of its
//   peers; the group leader issues ONE atomicAdd with the group's sum.
// Idea: collapse k colliding additions inside a warp into one.
// Advantages: up to 32x fewer atomics on hot indices.
// Disadvantages: 32 shuffles per warp step: pure overhead when indices are
//   unique (large M). Use only with heavy collisions.

__global__ void __launch_bounds__(BLOCK)
r_warp_agg(const int* __restrict__ idx, const float* __restrict__ val, float* __restrict__ out, int n)
{
    const int lane = threadIdx.x & 31;
    for (int i0 = (blockIdx.x * BLOCK + threadIdx.x) - lane; i0 < n; i0 += gridDim.x * BLOCK) {
        const int i = i0 + lane;
        const int key = i < n ? idx[i] : -1;
        const float v = i < n ? val[i] : 0.0f;
        const unsigned peers = __match_any_sync(FULL_MASK, key);
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {                            // uniform loop: every lane participates
            const float o = __shfl_sync(FULL_MASK, v, k);
            if (peers & (1u << k)) sum += o;
        }
        if (key >= 0 && lane == __ffs(static_cast<int>(peers)) - 1) atomicAdd(&out[key], sum);
    }
}


// ============================================================
// 4. SORT + REDUCE-BY-KEY + SCATTER
// ============================================================
// Definition: CUB radix SortPairs (idx -> val), ReduceByKey (sum of each
//   run of equal keys), then out[unique[k]] = sums[k] (a collision-free
//   scatter).
// Idea: make equal destinations adjacent, then reduce without atomics.
// Advantages: no atomics, insensitive to skew, reproducible (stable sort,
//   fixed reduction tree for a given N).
// Disadvantages: sorting 8 B pairs several times costs more than atomics
//   when collisions are rare.

__global__ void __launch_bounds__(BLOCK)
r_scatter_sums(const int* __restrict__ uniq, const float* __restrict__ sums, const int* __restrict__ num, float* __restrict__ out)
{
    const int u = *num;
    for (int k = blockIdx.x * BLOCK + threadIdx.x; k < u; k += gridDim.x * BLOCK) out[uniq[k]] = sums[k];
}


// ============================================================
// 5. 64-BIT FIXED-POINT ATOMICS
// ============================================================
// Definition: val (|val| <= 1) -> llrint(val * 2^40) as int64; integer
//   atomicAdd (two's complement wraps correctly via unsigned add); convert
//   back on the host. Range: each value contributes < 2^40; with at most
//   ~2^15 writes per address (M >= 1K here) |sum| < 2^55, far inside int64.
// Idea: integer addition is associative -> every order gives the same bits.
// Advantages: deterministic and more precise than float accumulation.
// Disadvantages: needs a value range; 64-bit atomics; conversion pass.

__global__ void __launch_bounds__(BLOCK)
r_fixed(const int* __restrict__ idx, const float* __restrict__ val, unsigned long long* __restrict__ acc, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) atomicAdd(&acc[idx[i]], static_cast<unsigned long long>(__double2ll_rn(static_cast<double>(val[i]) * FIX)));
}

__global__ void __launch_bounds__(BLOCK)
r_fixed_to_float(const unsigned long long* __restrict__ acc, float* __restrict__ out, int m)
{
    const int q = blockIdx.x * BLOCK + threadIdx.x;
    if (q < m) out[q] = static_cast<float>(static_cast<double>(static_cast<long long>(acc[q])) / FIX);
}


// ============================================================
// 6. PUSH -> PULL (CSR of contributors, built once)
// ============================================================
// Definition: once: sort positions by destination (SortPairs idx -> i) and
//   build offsets[d] (the CSR of "who writes to d"). Then every run:
//   out[d] = sum over k in [offsets[d], offsets[d+1]) of val[perm[k]].
// Idea: the scatter-reduce becomes a GATHER-reduce owned by the
//   destination: no atomics, no races, fixed summation order. This is the
//   "push vs pull" choice of graph processing, and why PyTorch's
//   deterministic index_add sorts first.
// Advantages: deterministic, contention-free, the structure is reused
//   across calls with the same indices (e.g. every training step of a GNN).
// Disadvantages: the build is a sort; load imbalance with very uneven
//   destination degrees (warp-per-destination handles high degrees).

__global__ void __launch_bounds__(BLOCK)
r_offsets(const int* __restrict__ skey, int n, int m, int* __restrict__ offsets)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i > n) return;
    const int lo = i > 0 ? skey[i - 1] : -1, hi = i < n ? skey[i] : m;
    for (int d = lo + 1; d <= hi; ++d) offsets[d] = i;
}

// thread per destination: low degree
__global__ void __launch_bounds__(BLOCK)
r_pull_thread(const int* __restrict__ offsets, const int* __restrict__ perm, const float* __restrict__ val, float* __restrict__ out, int m)
{
    const int d = blockIdx.x * BLOCK + threadIdx.x;
    if (d >= m) return;
    float sum = 0.0f;
    for (int k = offsets[d]; k < offsets[d + 1]; ++k) sum += __ldg(&val[perm[k]]);
    out[d] = sum;
}

// warp per destination: high degree (lane-strided, then a fixed shuffle tree)
__global__ void __launch_bounds__(BLOCK)
r_pull_warp(const int* __restrict__ offsets, const int* __restrict__ perm, const float* __restrict__ val, float* __restrict__ out, int m)
{
    const int d = (blockIdx.x * BLOCK + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (d >= m) return;                                           // whole warp exits together
    float sum = 0.0f;
    for (int k = offsets[d] + lane; k < offsets[d + 1]; k += 32) sum += __ldg(&val[perm[k]]);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(FULL_MASK, sum, o);
    if (lane == 0) out[d] = sum;
}


// ============================================================
// HOST
// ============================================================

template <typename Launcher>
static float benchmark(Launcher launch)
{
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(start));
    launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float one_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&one_ms, start, stop));
    const int iterations = one_ms > 100.0f ? 2 : (one_ms > 5.0f ? 10 : 30);
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return total_ms / iterations;
}

int main()
{
    const int N = 1 << 25;
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s. N = %d (index, float value) pairs. Mupd/s = million updates per second.\n\n", prop.name, N);

    const int MMAX = 1 << 24;
    std::vector<int> hidx(N);
    std::vector<float> hval(N);
    uint32_t s = 31u;
    for (int i = 0; i < N; ++i) { s = s * 1664525u + 1013904223u; hval[i] = static_cast<float>(((s >> 8) / 16777216.0) * 2.0 - 1.0); }

    int *d_idx, *d_skey, *d_perm, *d_iota, *d_uniq, *d_num, *d_off;
    float *d_val, *d_sval, *d_sums, *d_out;
    unsigned long long* d_acc;
    CUDA_CHECK(cudaMalloc(&d_idx, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_skey, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_perm, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_iota, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_uniq, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_num, 4));
    CUDA_CHECK(cudaMalloc(&d_off, (MMAX + 1) * 4ull));
    CUDA_CHECK(cudaMalloc(&d_val, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_sval, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_sums, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_out, MMAX * 4ull)); CUDA_CHECK(cudaMalloc(&d_acc, MMAX * 8ull));
    CUDA_CHECK(cudaMemcpy(d_val, hval.data(), N * 4ull, cudaMemcpyHostToDevice));
    std::vector<int> iota(N);
    std::iota(iota.begin(), iota.end(), 0);
    CUDA_CHECK(cudaMemcpy(d_iota, iota.data(), N * 4ull, cudaMemcpyHostToDevice));
    size_t b1 = 0, b2 = 0, b3 = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, b1, d_idx, d_skey, d_val, d_sval, N));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, b2, d_idx, d_skey, d_iota, d_perm, N));
    CUDA_CHECK(cub::DeviceReduce::ReduceByKey(nullptr, b3, d_skey, d_uniq, d_sval, d_sums, d_num, AddF(), N));
    const size_t tmp_bytes = std::max(b1, std::max(b2, b3));
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    const unsigned g = (N + BLOCK - 1) / BLOCK;
    bool all_ok = true;
    for (int M : {1 << 10, 1 << 20, 1 << 24}) {
        int bits = 0;
        while ((1 << bits) < M) ++bits;
        for (int i = 0; i < N; ++i) { s = s * 1664525u + 1013904223u; hidx[i] = static_cast<int>((s >> 1) & (M - 1)); }
        std::vector<double> ref(M, 0.0), mag(M, 0.0);
        for (int i = 0; i < N; ++i) { ref[hidx[i]] += hval[i]; mag[hidx[i]] += std::fabs(hval[i]); }
        CUDA_CHECK(cudaMemcpy(d_idx, hidx.data(), N * 4ull, cudaMemcpyHostToDevice));
        // structure for strategy 6, built once per index set
        {
            size_t b = tmp_bytes;
            CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, b, d_idx, d_skey, d_iota, d_perm, N, 0, bits));
            r_offsets<<<(N + 1 + BLOCK - 1) / BLOCK, BLOCK>>>(d_skey, N, M, d_off);
            CUDA_KERNEL_CHECK();
        }
        const bool high_degree = N / M >= 32;
        auto zero = [&]() { CUDA_CHECK(cudaMemsetAsync(d_out, 0, M * 4ull)); };
        struct S { const char* name; bool enabled; std::function<void()> run; };
        const std::vector<S> st = {
            {"1. Global float atomics", true, [&]() { zero(); r_atomic<<<g, BLOCK>>>(d_idx, d_val, d_out, N); }},
            {"2. Shared privatization (M <= 8K)", M <= SMEM_MAX_M, [&]() { zero(); r_shared<<<numSMs * 4, BLOCK>>>(d_idx, d_val, d_out, N, M); }},
            {"3. Warp aggregation + shuffle sums", true, [&]() { zero(); r_warp_agg<<<numSMs * 8, BLOCK>>>(d_idx, d_val, d_out, N); }},
            {"4. Sort + reduce-by-key + scatter", true, [&]() {
                size_t b = tmp_bytes;
                CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, b, d_idx, d_skey, d_val, d_sval, N, 0, bits));
                b = tmp_bytes;
                CUDA_CHECK(cub::DeviceReduce::ReduceByKey(d_tmp, b, d_skey, d_uniq, d_sval, d_sums, d_num, AddF(), N));
                zero();
                r_scatter_sums<<<numSMs * 8, BLOCK>>>(d_uniq, d_sums, d_num, d_out); }},
            {"5. 64-bit fixed-point atomics", true, [&]() {
                CUDA_CHECK(cudaMemsetAsync(d_acc, 0, M * 8ull));
                r_fixed<<<g, BLOCK>>>(d_idx, d_val, d_acc, N);
                r_fixed_to_float<<<(M + BLOCK - 1) / BLOCK, BLOCK>>>(d_acc, d_out, M); }},
            {high_degree ? "6. Pull (CSR reused), warp per dst" : "6. Pull (CSR reused), thread per dst", true, [&]() {
                if (high_degree) r_pull_warp<<<static_cast<unsigned>((static_cast<long long>(M) * 32 + BLOCK - 1) / BLOCK), BLOCK>>>(d_off, d_perm, d_val, d_out, M);
                else r_pull_thread<<<(M + BLOCK - 1) / BLOCK, BLOCK>>>(d_off, d_perm, d_val, d_out, M); }},
        };
        std::printf("M = %d destinations (%d writes per destination on average)\n", M, N / M);
        std::printf("  %-40s %10s %10s %14s %14s\n", "Strategy", "ms", "Mupd/s", "max rel err", "bitwise repeat");
        std::printf("  %s\n", std::string(94, '-').c_str());
        std::vector<float> r1(M), r2(M);
        for (const S& x : st) {
            if (!x.enabled) { std::printf("  %-40s %10s\n", x.name, "skipped"); continue; }
            x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(r1.data(), d_out, M * 4ull, cudaMemcpyDeviceToHost));
            x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(r2.data(), d_out, M * 4ull, cudaMemcpyDeviceToHost));
            double err = 0;
            for (int d = 0; d < M; ++d) err = std::max(err, std::fabs(r1[d] - ref[d]) / std::max(1.0, mag[d]));
            const bool repeat = std::memcmp(r1.data(), r2.data(), M * 4ull) == 0;
            const bool ok = err < 1e-5;                           // error relative to sum |val| (float accumulation)
            all_ok = all_ok && ok;
            const float ms = benchmark(x.run);
            std::printf("  %-40s %10.3f %10.0f %14.2e %14s%s\n", x.name, ms, N / (ms * 1e-3) / 1e6, err, repeat ? "yes" : "no", ok ? "" : "  <-- WRONG");
        }
        std::printf("\n");
    }
    std::printf("7. Collision sweep = the three tables. Atomics (1-3) may print 'no' in the repeat column.\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_idx), static_cast<void*>(d_skey), static_cast<void*>(d_perm), static_cast<void*>(d_iota),
                    static_cast<void*>(d_uniq), static_cast<void*>(d_num), static_cast<void*>(d_off), static_cast<void*>(d_val),
                    static_cast<void*>(d_sval), static_cast<void*>(d_sums), static_cast<void*>(d_out), static_cast<void*>(d_acc), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SCATTER-REDUCE
// ============================================================================
//
//  #  | Strategy                     | Atomics            | Deterministic | Best collision regime | Use when
//  ---+------------------------------+--------------------+---------------+-----------------------+-----------------------
//  1  | global float atomics         | N global           | no            | low (large M)         | DEFAULT for rare collisions
//  2  | shared privatization         | shared + M/block   | no            | very high (M <= 8K)   | few destinations
//  3  | warp aggregation + shuffles  | <= N global        | no            | high                  | skewed / clustered idx
//  4  | sort + reduce-by-key         | none               | yes           | any (cost = sort)     | one-off, reproducible
//  5  | fixed-point int64 atomics    | N global (64-bit)  | YES           | low-medium            | reproducible + fast
//  6  | push -> pull (CSR reused)    | none               | yes           | any                   | same indices every step
//
//  THE LESSONS:
//    1. Scatter-reduce = histogram with values: the collision rate picks the strategy.
//    2. Atomics are fast but not reproducible for floats; integers (fixed point) are.
//    3. Push -> pull: when the index structure is reused, invert it once and gather.
// ============================================================================
