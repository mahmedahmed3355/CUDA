// ============================================================================
//  DEVICE-WIDE BITONIC SORT — OPTIMIZATION STRATEGIES
// ============================================================================
//  Bitonic sort is a sorting NETWORK: a fixed sequence of
//  log2(N)(log2(N)+1)/2 stages, each doing N/2 independent compare-exchanges
//  of elements i and i ^ j (ascending if bit k of i is 0). No data-dependent
//  control flow, no scans, no atomics, in place. Its cost is
//  O(N log^2 N) work (vs O(N) per pass for radix): it is the right tool
//  for small/medium N, for sorting inside other kernels, for fixed-latency
//  hardware-like pipelines, and as the in-block stage of larger sorts.
//  N = 16M uint32 keys = 300 stages.
//
//  The optimization story: stages with SMALL strides j only touch elements
//  inside a tile, so all of them can run in ONE kernel from shared memory
//  (and registers / shuffles); only large strides need global passes, and
//  those can be fused two at a time.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo srt_bitonic_sort_optimized.cu -o srt_bitonic
//  Run:     ./srt_bitonic
//
//  Strategy list:
//   BASIC
//     1. One kernel launch per stage, global memory (300 launches, 300 full passes)
//   ADVANCED
//     2. Hybrid: tiles of 2,048 sorted in shared memory, then for every k: global launches for
//        strides >= 2,048, ONE shared-memory launch for all strides < 2,048
//     3. Hybrid with the tail in registers + warp shuffles + shared memory
//     4. Like 3, and the global stages fused in pairs (each thread loads 4 elements and applies
//        strides j and j/2): half the global passes
//     5. CUB DeviceRadixSort (the O(N) alternative)
//   COMBINED
//     6. Non-power-of-two size (10M keys): pad to 2^24 with UINT_MAX, sort, take the prefix
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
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

constexpr int LOGN = 24, N = 1 << LOGN;
constexpr int BLOCK = 256, ITEMS = 8, TILE = BLOCK * ITEMS;   // 2,048
constexpr unsigned FULL_MASK = 0xffffffffu;

__device__ __forceinline__ void cmp_swap(unsigned& a, unsigned& b, bool asc)
{
    if ((a > b) == asc) { const unsigned t = a; a = b; b = t; }
}
__device__ __forceinline__ unsigned keep(unsigned mine, unsigned other, unsigned e, int j, int k)
{
    return (((e & j) == 0) == ((e & k) == 0)) ? min(mine, other) : max(mine, other);
}


// ============================================================
// 1. ONE GLOBAL LAUNCH PER STAGE
// ============================================================
// Definition: thread p handles the pair (i, i + j) with
//   i = 2j * (p / j) + p % j; ascending if (i & k) == 0.
// Disadvantages: 300 launches, each reading and writing all 64 MB.

__global__ void __launch_bounds__(BLOCK)
b_global_stage(unsigned* __restrict__ d, int j, int k)
{
    const unsigned p = blockIdx.x * BLOCK + threadIdx.x;
    if (p >= N / 2) return;
    const unsigned i = 2u * j * (p / j) + p % j;
    cmp_swap(d[i], d[i + j], (i & k) == 0);
}


// ============================================================
// 4. TWO GLOBAL STAGES PER LAUNCH (strides j and j/2)
// ============================================================
// Definition: the 4 elements e0, e0+h, e0+j, e0+j+h (h = j/2) only interact
//   with each other in stages j and h -> one thread loads them, applies
//   stage j then stage h in registers, stores them.
// Idea: halve the number of global passes (radix-4 style).

__global__ void __launch_bounds__(BLOCK)
b_global_stage2(unsigned* __restrict__ d, int j, int k, int logh)
{
    const unsigned p = blockIdx.x * BLOCK + threadIdx.x;
    if (p >= N / 4) return;
    const unsigned h = 1u << logh;
    const unsigned e0 = ((p >> logh) << (logh + 2)) | (p & (h - 1));   // insert two zero bits at logh, logh+1
    const bool asc = (e0 & k) == 0;                               // k > j: same for the 4 elements
    unsigned a = d[e0], b = d[e0 + h], c = d[e0 + j], e = d[e0 + j + h];
    cmp_swap(a, c, asc); cmp_swap(b, e, asc);                     // stage j
    cmp_swap(a, b, asc); cmp_swap(c, e, asc);                     // stage h
    d[e0] = a; d[e0 + h] = b; d[e0 + j] = c; d[e0 + j + h] = e;
}


// ============================================================
// 2. SHARED-MEMORY TAIL (all strides < TILE in one launch)
// ============================================================
// Definition: block = one tile of 2,048 consecutive elements; for every k
//   in [k_lo, k_hi] and every j < min(k, TILE): compare-exchange in shared
//   memory, one barrier per stage. Direction uses the GLOBAL index bit k.
//   Called once with k = 2 .. TILE (sorts all tiles, alternating
//   directions) and once per larger k with only the small strides.

__global__ void __launch_bounds__(BLOCK)
b_smem_tail(unsigned* __restrict__ d, int k_lo, int k_hi)
{
    __shared__ unsigned s[TILE];
    const unsigned base = blockIdx.x * TILE;
    for (int t = threadIdx.x; t < TILE; t += BLOCK) s[t] = d[base + t];
    __syncthreads();
    for (int k = k_lo; k <= k_hi; k <<= 1)
        for (int j = min(k, TILE) >> 1; j > 0; j >>= 1) {
            for (int p = threadIdx.x; p < TILE / 2; p += BLOCK) {
                const int i = 2 * j * (p / j) + p % j;
                const bool asc = ((base + i) & k) == 0;
                unsigned x = s[i], y = s[i + j];
                if ((x > y) == asc) { s[i] = y; s[i + j] = x; }
            }
            __syncthreads();
        }
    for (int t = threadIdx.x; t < TILE; t += BLOCK) d[base + t] = s[t];
}


// ============================================================
// 3. REGISTER / SHUFFLE / SHARED TAIL
// ============================================================
// Thread t holds 8 consecutive elements of the tile. Strides >= 256 go
// through shared memory (2 barriers), strides 8..128 through
// __shfl_xor_sync, strides 1..4 inside the thread's registers.

__global__ void __launch_bounds__(BLOCK)
b_reg_tail(unsigned* __restrict__ d, int k_lo, int k_hi)
{
    __shared__ unsigned s[TILE];
    const unsigned base = blockIdx.x * TILE;
    const int t = threadIdx.x;
    unsigned r[ITEMS];
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) r[q] = d[base + t * ITEMS + q];
    for (int k = k_lo; k <= k_hi; k <<= 1) {
        for (int j = min(k, TILE) >> 1; j >= ITEMS; j >>= 1) {
            if (j >= 32 * ITEMS) {
                #pragma unroll
                for (int q = 0; q < ITEMS; ++q) s[t * ITEMS + q] = r[q];
                __syncthreads();
                unsigned o[ITEMS];
                #pragma unroll
                for (int q = 0; q < ITEMS; ++q) o[q] = s[(t * ITEMS + q) ^ j];
                __syncthreads();
                #pragma unroll
                for (int q = 0; q < ITEMS; ++q) r[q] = keep(r[q], o[q], base + t * ITEMS + q, j, k);
            } else {
                #pragma unroll
                for (int q = 0; q < ITEMS; ++q) r[q] = keep(r[q], __shfl_xor_sync(FULL_MASK, r[q], j / ITEMS), base + t * ITEMS + q, j, k);
            }
        }
        #pragma unroll
        for (int jj = ITEMS / 2; jj > 0; jj >>= 1)
            if (jj < k) {
                unsigned nr[ITEMS];
                #pragma unroll
                for (int q = 0; q < ITEMS; ++q) nr[q] = keep(r[q], r[q ^ jj], base + t * ITEMS + q, jj, k);
                #pragma unroll
                for (int q = 0; q < ITEMS; ++q) r[q] = nr[q];
            }
    }
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) d[base + t * ITEMS + q] = r[q];
}


// ============================================================
// HOST
// ============================================================

static float time_with_reset(const std::function<void()>& run, const std::function<void()>& reset)
{
    cudaEvent_t a{}, b{};
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    auto t = [&](const std::function<void()>& f, int it) {
        f(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(a));
        for (int i = 0; i < it; ++i) f();
        CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b)); CUDA_CHECK(cudaGetLastError());
        float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b)); return ms / it;
    };
    const float both = t([&]() { reset(); run(); }, 5), r = t(reset, 5);
    CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
    return std::max(0.0f, both - r);
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s. N = 2^%d uint32 keys (%d stages). Times exclude restoring the input.\n\n", prop.name, LOGN, LOGN * (LOGN + 1) / 2);

    std::vector<unsigned> h(N);
    uint32_t s = 6u;
    for (auto& x : h) { s = s * 1664525u + 1013904223u; x = s; }
    std::vector<unsigned> ref(h);
    std::sort(ref.begin(), ref.end());
    unsigned *d_orig, *d_a, *d_b;
    CUDA_CHECK(cudaMalloc(&d_orig, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_a, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_b, N * 4ull));
    CUDA_CHECK(cudaMemcpy(d_orig, h.data(), N * 4ull, cudaMemcpyHostToDevice));
    size_t tmp_bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, tmp_bytes, d_a, d_b, N));
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
    auto reset = [&]() { CUDA_CHECK(cudaMemcpyAsync(d_a, d_orig, N * 4ull, cudaMemcpyDeviceToDevice)); };

    const unsigned g2 = N / 2 / BLOCK, g4 = N / 4 / BLOCK, gt = N / TILE;
    auto all_global = [&]() {
        for (int k = 2; k <= N; k <<= 1) for (int j = k >> 1; j > 0; j >>= 1) b_global_stage<<<g2, BLOCK>>>(d_a, j, k);
    };
    // hybrid driver: tail kind 0 = smem, 1 = registers; fuse = pairs of global stages
    auto hybrid = [&](int tail, bool fuse) {
        auto run_tail = [&](int klo, int khi) { if (tail == 0) b_smem_tail<<<gt, BLOCK>>>(d_a, klo, khi); else b_reg_tail<<<gt, BLOCK>>>(d_a, klo, khi); };
        run_tail(2, TILE);
        for (int k = 2 * TILE; k <= N; k <<= 1) {
            int j = k >> 1;
            while (j >= TILE) {
                if (fuse && j / 2 >= TILE) {
                    int logh = 0;
                    while ((1 << logh) < j / 2) ++logh;
                    b_global_stage2<<<g4, BLOCK>>>(d_a, j, k, logh);
                    j >>= 2;
                } else { b_global_stage<<<g2, BLOCK>>>(d_a, j, k); j >>= 1; }
            }
            run_tail(k, k);
        }
    };
    unsigned* result = d_a;
    const std::vector<std::pair<const char*, std::function<void()>>> st = {
        {"1. One global launch per stage (300)",        [&]() { all_global(); result = d_a; }},
        {"2. Hybrid: global big strides + smem tail",   [&]() { hybrid(0, false); result = d_a; }},
        {"3. Hybrid: register/shuffle/smem tail",       [&]() { hybrid(1, false); result = d_a; }},
        {"4. Hybrid (3) + two global stages per launch", [&]() { hybrid(1, true); result = d_a; }},
        {"5. CUB DeviceRadixSort",                      [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, d_a, d_b, N)); result = d_b; }},
    };
    bool all_ok = true;
    std::vector<unsigned> got(N);
    std::printf("  %-48s %10s %12s %8s\n", "Strategy", "ms", "Mkeys/s", "sorted");
    std::printf("  %s\n", std::string(82, '-').c_str());
    for (const auto& [name, run] : st) {
        reset(); run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), result, N * 4ull, cudaMemcpyDeviceToHost));
        const bool ok = got == ref;
        all_ok = all_ok && ok;
        const float ms = time_with_reset(run, reset);
        std::printf("  %-48s %10.3f %12.0f %8s\n", name, ms, N / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
    }

    // ---------------- 6. non-power-of-two: pad ----------------
    {
        const int M = 10000000;
        std::vector<unsigned> refm(h.begin(), h.begin() + M);
        std::sort(refm.begin(), refm.end());
        auto reset_pad = [&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_a, d_orig, M * 4ull, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemsetAsync(d_a + M, 0xff, (N - M) * 4ull));   // UINT_MAX padding sorts last
        };
        auto run_pad = [&]() { hybrid(1, true); };
        auto run_cub = [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, d_a, d_b, M)); };
        reset_pad(); run_pad(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<unsigned> gm(M);
        CUDA_CHECK(cudaMemcpy(gm.data(), d_a, M * 4ull, cudaMemcpyDeviceToHost));
        const bool ok = gm == refm;
        all_ok = all_ok && ok;
        const float mp = time_with_reset(run_pad, reset_pad);
        auto reset_m = [&]() { CUDA_CHECK(cudaMemcpyAsync(d_a, d_orig, M * 4ull, cudaMemcpyDeviceToDevice)); };
        const float mc = time_with_reset(run_cub, reset_m);
        std::printf("\n  6. %d keys: bitonic padded to 2^%d %.3f ms (%s), CUB radix on %d keys %.3f ms\n", M, LOGN, mp, ok ? "sorted" : "NOT SORTED", M, mc);
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_orig), static_cast<void*>(d_a), static_cast<void*>(d_b), d_tmp}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — BITONIC SORT
// ============================================================================
//
//  #  | Strategy                         | Launches | Global passes      | Use when
//  ---+----------------------------------+----------+--------------------+----------------------------------
//  1  | launch per stage                 | 300      | 300                | never
//  2  | hybrid, smem tail                | ~92      | 1 + 78 + 13 tails  | simple, much better
//  3  | hybrid, register/shuffle tail    | ~92      | same, cheaper tails| better
//  4  | (3) + fused global stage pairs   | ~53      | ~40 + tails        | DEFAULT bitonic
//  5  | CUB radix                        | —        | 4 digit passes     | large N integer keys
//  6  | padding to 2^k                   | —        | up to 2x work      | bitonic on arbitrary N
//
//  THE LESSONS:
//    1. A network's small-stride stages are local: run them all on chip in one launch.
//    2. Fuse consecutive global stages: each element loaded once for two compare-exchanges.
//    3. O(N log^2 N) loses to radix for large N; bitonic wins inside blocks and for small N.
// ============================================================================
