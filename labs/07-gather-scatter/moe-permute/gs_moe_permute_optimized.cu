// ============================================================================
//  MoE TOKEN PERMUTATION (DISPATCH + COMBINE) — GATHER / SCATTER STRATEGIES
// ============================================================================
//  Mixture-of-Experts layers route each token to its top-k experts (k = 2,
//  E = 64 experts). Expert GEMMs want their tokens CONTIGUOUS, so:
//    DISPATCH (permute)  : X [T x Dm] -> Xp [T*k x Dm], rows grouped by expert
//    (expert GEMMs run on Xp, producing Yp [T*k x Dm])
//    COMBINE (unpermute) : out[t] = sum_k w[t,k] * Yp[pos[t,k]]
//  T = 16,384 tokens, Dm = 4,096 fp16. Each direction moves ~256 MB.
//
//  The same data movement can be written from either side:
//    source-driven  = SCATTER (each token pushes its row to k places)
//    destination-driven = GATHER (each permuted row pulls its token)
//  and the slot of a row inside its expert group comes from a histogram +
//  scan (counting sort) -- with atomics (fast, any order) or a stable sort
//  (deterministic).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo gs_moe_permute_optimized.cu -o gs_moe_permute
//  Run:     ./gs_moe_permute
//
//  Strategy list:
//   INDEX BUILD (position of every (token, k) in the permuted buffer)
//     1. Atomic slots: expert histogram -> exclusive scan -> atomicAdd cursor (order inside an expert varies)
//     2. Stable sort: CUB SortPairs(expert id, expanded index) -> token order kept (deterministic)
//   DISPATCH
//     3. Scatter: warp per (token, k): read X[t], write Xp[pos]   (each X row read k times)
//     4. Gather : warp per permuted row p: read X[src[p]], write Xp[p] (writes in order)
//     5. Fan-out: warp per token: read X[t] ONCE into registers, write it to its k slots
//   COMBINE
//     6. Scatter-add: warp per permuted row: atomicAdd(out[t], w * Yp[p])   (needs a clear, not deterministic)
//     7. Gather: warp per token: out[t] = sum_k w[t,k] Yp[pos[t,k]] in fixed order (no atomics, deterministic)
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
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

constexpr int T = 16384, DM = 4096, E = 64, K = 2, TK = T * K;
constexpr int DM8 = DM / 8;                     // uint4 per row = 512
constexpr int PER_LANE = DM8 / 32;              // 16
constexpr int BLOCK = 256, WPB = BLOCK / 32;


// ============================================================
// 1. ATOMIC SLOTS (histogram + scan + atomic cursor)
// ============================================================
// Definition: count[e] = number of (t, k) routed to e (atomic histogram),
//   offset = exclusive scan of count, pos[t,k] = offset[e] + atomicAdd(
//   &cursor[e], 1). src[pos] = t records the inverse.
// Idea: a counting sort whose final step uses the atomic's return value as
//   the slot (see histogram/spatial-binning).
// Advantages: 2 tiny kernels + a 64-element scan. Disadvantages: the
//   order of tokens inside an expert differs run to run (the expert GEMM
//   result rows move, the final combine is still correct).

__global__ void __launch_bounds__(BLOCK)
i_count(const int* __restrict__ eid, int* __restrict__ count)
{
    __shared__ int s[E];
    if (threadIdx.x < E) s[threadIdx.x] = 0;
    __syncthreads();
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < TK; i += gridDim.x * BLOCK) atomicAdd(&s[eid[i]], 1);
    __syncthreads();
    if (threadIdx.x < E && s[threadIdx.x]) atomicAdd(&count[threadIdx.x], s[threadIdx.x]);
}

__global__ void i_scan(const int* __restrict__ count, int* __restrict__ offset, int* __restrict__ cursor)
{
    if (threadIdx.x == 0) {                                       // 64 experts: a serial scan is fine
        int run = 0;
        for (int e = 0; e < E; ++e) { offset[e] = run; cursor[e] = run; run += count[e]; }
        offset[E] = run;
    }
}

__global__ void __launch_bounds__(BLOCK)
i_assign(const int* __restrict__ eid, int* __restrict__ cursor, int* __restrict__ pos, int* __restrict__ src)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;               // i = t * K + k
    if (i >= TK) return;
    const int p = atomicAdd(&cursor[eid[i]], 1);
    pos[i] = p;
    src[p] = i / K;
}


// ============================================================
// 2. STABLE SORT
// ============================================================
// Definition: SortPairs(key = expert id, value = expanded index i) on 6
//   bits; then for sorted position p: pos[val[p]] = p, src[p] = val[p] / K.
// Idea: radix sort is stable -> tokens keep their original order inside
//   each expert: reproducible layout (debuggable, bitwise-stable GEMMs).
// Advantages: deterministic. Disadvantages: a full sort of 32K pairs
//   (small here; larger batches cost more than the atomic version).

__global__ void __launch_bounds__(BLOCK)
i_from_sorted(const int* __restrict__ sval, int* __restrict__ pos, int* __restrict__ src)
{
    const int p = blockIdx.x * BLOCK + threadIdx.x;
    if (p >= TK) return;
    const int i = sval[p];
    pos[i] = p;
    src[p] = i / K;
}


// ============================================================
// 3 / 4 / 5. DISPATCH
// ============================================================
// 3 SCATTER: warp per expanded index i = (t, k): copy X[t] -> Xp[pos[i]].
//   Source rows are read K times (by different warps, maybe from L2).
// 4 GATHER: warp per permuted row p: copy X[src[p]] -> Xp[p]. Writes are
//   sequential in p; reads irregular at row granularity.
// 5 FAN-OUT: warp per token: load the row once into registers (16 uint4
//   per lane), store it to all K destinations. Reads X exactly once:
//   (1 + K) row transfers per token instead of 2K.
// All three copy whole 8 KB rows with 16-byte accesses, so irregularity
// costs little; the difference is the number of row READS.

__global__ void __launch_bounds__(BLOCK)
d_scatter(const __half* __restrict__ X, const int* __restrict__ pos, __half* __restrict__ Xp)
{
    const int i = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= TK) return;
    const uint4* s = reinterpret_cast<const uint4*>(X + static_cast<size_t>(i / K) * DM);
    uint4* d = reinterpret_cast<uint4*>(Xp + static_cast<size_t>(__ldg(&pos[i])) * DM);
    #pragma unroll 4
    for (int j = 0; j < PER_LANE; ++j) d[lane + 32 * j] = __ldg(&s[lane + 32 * j]);
}

__global__ void __launch_bounds__(BLOCK)
d_gather(const __half* __restrict__ X, const int* __restrict__ src, __half* __restrict__ Xp)
{
    const int p = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (p >= TK) return;
    const uint4* s = reinterpret_cast<const uint4*>(X + static_cast<size_t>(__ldg(&src[p])) * DM);
    uint4* d = reinterpret_cast<uint4*>(Xp + static_cast<size_t>(p) * DM);
    #pragma unroll 4
    for (int j = 0; j < PER_LANE; ++j) d[lane + 32 * j] = __ldg(&s[lane + 32 * j]);
}

__global__ void __launch_bounds__(BLOCK)
d_fanout(const __half* __restrict__ X, const int* __restrict__ pos, __half* __restrict__ Xp)
{
    const int t = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    const uint4* s = reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * DM);
    uint4 r[PER_LANE];
    #pragma unroll
    for (int j = 0; j < PER_LANE; ++j) r[j] = __ldg(&s[lane + 32 * j]);
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        uint4* d = reinterpret_cast<uint4*>(Xp + static_cast<size_t>(__ldg(&pos[t * K + k])) * DM);
        #pragma unroll
        for (int j = 0; j < PER_LANE; ++j) d[lane + 32 * j] = r[j];
    }
}


// ============================================================
// 6 / 7. COMBINE
// ============================================================
// 6 SCATTER-ADD: warp per permuted row p (expert-output driven):
//   atomicAdd(out[t][:], w * Yp[p][:]) — K atomics per output element, a
//   cleared output, rounding order varies with scheduling.
// 7 GATHER: warp per token t: acc = fma(w[t,0], Yp[pos[t,0]], 0);
//   acc = fma(w[t,1], Yp[pos[t,1]], acc); store once.
//   No atomics, no clear, fixed order -> bitwise reproducible. Also the
//   natural place to fuse the residual add / output cast.

__device__ __forceinline__ void h8_to_f(const uint4& u, float* f)
{
    const __half* h = reinterpret_cast<const __half*>(&u);
    #pragma unroll
    for (int q = 0; q < 8; ++q) f[q] = __half2float(h[q]);
}

__global__ void __launch_bounds__(BLOCK)
c_scatter_add(const __half* __restrict__ Yp, const int* __restrict__ src, const int* __restrict__ pos,
              const float* __restrict__ w, float* __restrict__ out)
{
    const int p = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (p >= TK) return;
    const int t = __ldg(&src[p]);
    // which of the token's K routes is this row? (needed for its weight)
    const int k = __ldg(&pos[t * K]) == p ? 0 : 1;
    const float wk = __ldg(&w[t * K + k]);
    const uint4* y = reinterpret_cast<const uint4*>(Yp + static_cast<size_t>(p) * DM);
    float* o = out + static_cast<size_t>(t) * DM;
    for (int j = 0; j < PER_LANE; ++j) {
        float f[8];
        h8_to_f(__ldg(&y[lane + 32 * j]), f);
        const int base = 8 * (lane + 32 * j);
        #pragma unroll
        for (int q = 0; q < 8; ++q) atomicAdd(&o[base + q], wk * f[q]);
    }
}

__global__ void __launch_bounds__(BLOCK)
c_gather(const __half* __restrict__ Yp, const int* __restrict__ pos, const float* __restrict__ w, float* __restrict__ out)
{
    const int t = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    const uint4* y0 = reinterpret_cast<const uint4*>(Yp + static_cast<size_t>(__ldg(&pos[t * K])) * DM);
    const uint4* y1 = reinterpret_cast<const uint4*>(Yp + static_cast<size_t>(__ldg(&pos[t * K + 1])) * DM);
    const float w0 = __ldg(&w[t * K]), w1 = __ldg(&w[t * K + 1]);
    float4* o = reinterpret_cast<float4*>(out + static_cast<size_t>(t) * DM);
    for (int j = 0; j < PER_LANE; ++j) {
        float a[8], b[8];
        h8_to_f(__ldg(&y0[lane + 32 * j]), a);
        h8_to_f(__ldg(&y1[lane + 32 * j]), b);
        float r[8];
        #pragma unroll
        for (int q = 0; q < 8; ++q) r[q] = __fmaf_rn(w1, b[q], __fmaf_rn(w0, a[q], 0.0f));
        o[2 * (lane + 32 * j)] = make_float4(r[0], r[1], r[2], r[3]);
        o[2 * (lane + 32 * j) + 1] = make_float4(r[4], r[5], r[6], r[7]);
    }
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
    const int iterations = one_ms > 100.0f ? 2 : (one_ms > 5.0f ? 10 : 50);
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
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s. T = %d tokens, Dm = %d fp16, E = %d experts, top-%d -> %d permuted rows.\n\n", prop.name, T, DM, E, K, TK);

    // ---- routing: skewed expert popularity, k distinct experts per token, softmax-like weights ----
    uint32_t s = 21u;
    auto u01 = [&]() { s = s * 1664525u + 1013904223u; return ((s >> 8) + 0.5) / 16777216.0; };
    std::vector<int> eid(TK);
    std::vector<float> w(TK);
    for (int t = 0; t < T; ++t) {
        const int e0 = std::min(E - 1, static_cast<int>(E * u01() * u01()));
        int e1;
        do { e1 = static_cast<int>(E * u01()) % E; } while (e1 == e0);
        eid[t * K] = e0; eid[t * K + 1] = e1;
        const float a = static_cast<float>(0.5 + 0.5 * u01());
        w[t * K] = a; w[t * K + 1] = 1.0f - a;
    }
    std::vector<__half> X(static_cast<size_t>(T) * DM), Yp(static_cast<size_t>(TK) * DM);
    for (auto& x : X) x = __float2half(static_cast<float>(u01() - 0.5));
    for (auto& x : Yp) x = __float2half(static_cast<float>(u01() - 0.5));

    __half *d_X, *d_Xp, *d_Yp;
    float *d_w, *d_out;
    int *d_eid, *d_count, *d_offset, *d_cursor, *d_pos, *d_src, *d_iota, *d_skey, *d_sval;
    CUDA_CHECK(cudaMalloc(&d_X, X.size() * 2)); CUDA_CHECK(cudaMalloc(&d_Xp, static_cast<size_t>(TK) * DM * 2));
    CUDA_CHECK(cudaMalloc(&d_Yp, Yp.size() * 2)); CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(T) * DM * 4));
    CUDA_CHECK(cudaMalloc(&d_w, TK * 4));
    for (int** p : {&d_eid, &d_pos, &d_src, &d_iota, &d_skey, &d_sval}) CUDA_CHECK(cudaMalloc(p, TK * 4));
    CUDA_CHECK(cudaMalloc(&d_count, E * 4)); CUDA_CHECK(cudaMalloc(&d_offset, (E + 1) * 4)); CUDA_CHECK(cudaMalloc(&d_cursor, E * 4));
    CUDA_CHECK(cudaMemcpy(d_X, X.data(), X.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Yp, Yp.data(), Yp.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, w.data(), TK * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_eid, eid.data(), TK * 4, cudaMemcpyHostToDevice));
    std::vector<int> iota(TK);
    std::iota(iota.begin(), iota.end(), 0);
    CUDA_CHECK(cudaMemcpy(d_iota, iota.data(), TK * 4, cudaMemcpyHostToDevice));
    size_t sort_bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_eid, d_skey, d_iota, d_sval, TK, 0, 6));
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, sort_bytes));

    std::vector<int> count(E, 0), offset(E + 1, 0);
    for (int e : eid) count[e]++;
    for (int e = 0; e < E; ++e) offset[e + 1] = offset[e] + count[e];
    std::printf("Expert load: max %d rows, min %d rows (mean %d)\n\n", *std::max_element(count.begin(), count.end()),
                *std::min_element(count.begin(), count.end()), TK / E);

    const unsigned gI = (TK + BLOCK - 1) / BLOCK;
    auto build_atomic = [&]() {
        CUDA_CHECK(cudaMemsetAsync(d_count, 0, E * 4));
        i_count<<<64, BLOCK>>>(d_eid, d_count);
        i_scan<<<1, 32>>>(d_count, d_offset, d_cursor);
        i_assign<<<gI, BLOCK>>>(d_eid, d_cursor, d_pos, d_src);
    };
    auto build_sort = [&]() {
        size_t b = sort_bytes;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, b, d_eid, d_skey, d_iota, d_sval, TK, 0, 6));
        i_from_sorted<<<gI, BLOCK>>>(d_sval, d_pos, d_src);
    };
    bool all_ok = true;
    std::vector<int> pos(TK), src(TK);
    auto check_index = [&](bool stable) {
        CUDA_CHECK(cudaMemcpy(pos.data(), d_pos, TK * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(src.data(), d_src, TK * 4, cudaMemcpyDeviceToHost));
        std::vector<char> used(TK, 0);
        for (int i = 0; i < TK; ++i) {
            const int p = pos[i], e = eid[i];
            if (p < offset[e] || p >= offset[e + 1] || used[p] || src[p] != i / K) return false;   // inside its expert group, unique
            used[p] = 1;
        }
        if (stable) {                                                                             // token order kept inside each expert
            std::vector<int> last(E, -1);
            for (int i = 0; i < TK; ++i) { if (pos[i] <= last[eid[i]]) return false; last[eid[i]] = pos[i]; }
        }
        return true;
    };
    std::printf("  %-48s %10s %10s %8s\n", "Strategy", "ms", "GB/s", "valid");
    std::printf("  %s\n", std::string(80, '-').c_str());
    auto row = [&](const char* n, float ms, double bytes, bool ok) {
        all_ok = all_ok && ok;
        std::printf("  %-48s %10.3f %10.1f %8s\n", n, ms, bytes / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
    };
    build_atomic(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
    row("1. Index: atomic slots (hist + scan + cursor)", benchmark(build_atomic), 12.0 * TK, check_index(false));
    build_sort(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
    row("2. Index: stable sort (deterministic order)", benchmark(build_sort), 12.0 * TK, check_index(true));

    // ---- dispatch (index from strategy 2 is current) ----
    const double row_bytes = static_cast<double>(DM) * 2;
    std::vector<__half> xp(static_cast<size_t>(TK) * DM);
    auto check_dispatch = [&]() {
        CUDA_CHECK(cudaMemcpy(xp.data(), d_Xp, xp.size() * 2, cudaMemcpyDeviceToHost));
        for (int p = 0; p < TK; ++p)
            if (std::memcmp(&xp[static_cast<size_t>(p) * DM], &X[static_cast<size_t>(src[p]) * DM], DM * 2) != 0) return false;
        return true;
    };
    const unsigned gRows = TK / WPB, gTok = T / WPB;
    const std::vector<std::tuple<const char*, double, std::function<void()>>> disp = {
        {"3. Dispatch: scatter, warp per (token, k)", 2.0 * TK * row_bytes, [&]() { d_scatter<<<gRows, BLOCK>>>(d_X, d_pos, d_Xp); }},
        {"4. Dispatch: gather, warp per permuted row", 2.0 * TK * row_bytes, [&]() { d_gather<<<gRows, BLOCK>>>(d_X, d_src, d_Xp); }},
        {"5. Dispatch: fan-out, X row read once", (T + TK) * row_bytes, [&]() { d_fanout<<<gTok, BLOCK>>>(d_X, d_pos, d_Xp); }},
    };
    for (const auto& [name, bytes, run] : disp) {
        CUDA_CHECK(cudaMemset(d_Xp, 0, xp.size() * 2));
        run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        row(name, benchmark(run), bytes, check_dispatch());
    }

    // ---- combine ----
    std::vector<float> ref(static_cast<size_t>(T) * DM), got(ref.size()), got2(ref.size());
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < DM; ++d) {
            const float a = __half2float(Yp[static_cast<size_t>(pos[t * K]) * DM + d]);
            const float b = __half2float(Yp[static_cast<size_t>(pos[t * K + 1]) * DM + d]);
            ref[static_cast<size_t>(t) * DM + d] = std::fma(w[t * K + 1], b, std::fma(w[t * K], a, 0.0f));
        }
    const size_t out_bytes = static_cast<size_t>(T) * DM * 4;
    auto cs = [&]() { CUDA_CHECK(cudaMemsetAsync(d_out, 0, out_bytes)); c_scatter_add<<<gRows, BLOCK>>>(d_Yp, d_src, d_pos, d_w, d_out); };
    auto cg = [&]() { c_gather<<<gTok, BLOCK>>>(d_Yp, d_pos, d_w, d_out); };
    for (int k = 0; k < 2; ++k) {
        const std::function<void()> run = k == 0 ? std::function<void()>(cs) : std::function<void()>(cg);
        run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
        run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got2.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
        double err = 0;
        for (size_t q = 0; q < ref.size(); ++q) err = std::max(err, static_cast<double>(std::fabs(got[q] - ref[q])));
        const bool repeat = std::memcmp(got.data(), got2.data(), out_bytes) == 0;
        const bool ok = k == 0 ? err < 1e-6 : (err == 0.0 && repeat);   // gather: bitwise equal to the CPU fma chain
        char name[96];
        std::snprintf(name, sizeof(name), "%s (repeat %s)", k == 0 ? "6. Combine: scatter-add atomics" : "7. Combine: gather, fixed order", repeat ? "same" : "differs");
        row(name, benchmark(run), TK * row_bytes + out_bytes, ok);
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_X), static_cast<void*>(d_Xp), static_cast<void*>(d_Yp), static_cast<void*>(d_out), static_cast<void*>(d_w),
                    static_cast<void*>(d_eid), static_cast<void*>(d_pos), static_cast<void*>(d_src), static_cast<void*>(d_iota),
                    static_cast<void*>(d_skey), static_cast<void*>(d_sval), static_cast<void*>(d_count), static_cast<void*>(d_offset),
                    static_cast<void*>(d_cursor), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — MoE PERMUTE / UNPERMUTE
// ============================================================================
//
//  #  | Strategy                     | Row reads | Row writes | Atomics        | Deterministic | Use when
//  ---+------------------------------+-----------+------------+----------------+---------------+---------------------
//  1  | index: atomic slots          | —         | —          | per (t,k)      | no (order)    | fastest index build
//  2  | index: stable sort           | —         | —          | none           | yes           | reproducible layout
//  3  | dispatch: scatter            | T*k       | T*k        | none           | yes           | —
//  4  | dispatch: gather             | T*k       | T*k        | none           | yes           | writes must be in order
//  5  | dispatch: fan-out            | T         | T*k        | none           | yes           | DEFAULT dispatch
//  6  | combine: scatter-add         | T*k       | T*k*(RMW)  | per element    | no            | never
//  7  | combine: gather              | T*k       | T          | none           | YES           | DEFAULT combine
//
//  THE LESSONS:
//    1. Data movement can be written as gather or scatter: pick the side that reads each row once
//       (fan-out for dispatch) and writes each output once (gather for combine).
//    2. Slot assignment = counting sort; atomics for speed, stable sort for reproducibility.
//    3. Never combine with float atomics when a gather can do it deterministically.
// ============================================================================
