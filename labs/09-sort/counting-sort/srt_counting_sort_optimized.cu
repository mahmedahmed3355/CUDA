// ============================================================================
//  COUNTING SORT FOR SMALL KEY RANGES — OPTIMIZATION STRATEGIES
// ============================================================================
//  When keys take only R distinct values (8-bit class ids, 16-bit bucket
//  ids, expert ids, voxel ids, labels), sorting needs no comparisons and
//  at most one or two radix passes:
//      histogram of the R values -> exclusive scan (start of each value)
//      -> place every element at start[key] + (its rank among equal keys)
//  64M (key, index) pairs, R = 256 and R = 65,536.
//  Keys only (no payload)? Then nothing has to be scattered at all: the
//  sorted output is R runs of identical values, written from the counts.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo srt_counting_sort_optimized.cu -o srt_counting
//  Run:     ./srt_counting
//
//  Strategy list (pairs: key + 4-byte index):
//   BASIC
//     1. CUB DeviceRadixSort::SortPairs with end_bit = log2(R) (1 pass for R = 256, 2 for 65,536)
//     2. Counting sort with one global atomic per element for its slot (cursor[key]++): unstable
//   ADVANCED
//     3. Same with warp aggregation: __match_any_sync groups equal keys, one atomic per group
//     4. Stable tile counting sort (R = 256): tile histograms (key-major) -> scan -> tile-local stable
//        sort by key -> coalesced scatter (exactly one LSD radix pass)
//   KEYS ONLY
//     5. Histogram -> scan -> run fill: out[start[v] .. start[v+1]) = v (no scatter at all)
//   COMBINED
//     6. Range sweep R = 256 / 65,536
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

constexpr int N = 1 << 26;
constexpr int BLOCK = 256, ITEMS = 8, TILE = BLOCK * ITEMS;
constexpr int TILES = N / TILE;
constexpr unsigned FULL_MASK = 0xffffffffu;


// ============================================================
// HISTOGRAM (shared by 2, 3, 5): privatized in shared memory
// ============================================================

__global__ void __launch_bounds__(BLOCK)
c_hist(const unsigned* __restrict__ key, int R, int* __restrict__ count)
{
    extern __shared__ int h[];
    for (int v = threadIdx.x; v < R; v += BLOCK) h[v] = 0;
    __syncthreads();
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < N; i += gridDim.x * BLOCK) atomicAdd(&h[key[i]], 1);
    __syncthreads();
    for (int v = threadIdx.x; v < R; v += BLOCK) if (h[v]) atomicAdd(&count[v], h[v]);
}


// ============================================================
// 2 / 3. ATOMIC SLOT SCATTER (unstable)
// ============================================================
// 2: slot = atomicAdd(&cursor[key], 1) per element; with R = 256 every key
//    value is shared by 262K elements -> heavy contention on 256 counters.
// 3: __match_any_sync finds lanes with the same key; the leader reserves
//    popc(peers) slots with one atomic; each lane takes base + its rank
//    among peers. Up to 32x fewer atomics.
// Disadvantages (both): order of equal keys is arbitrary (unstable);
//   scattered 8-byte writes.

__global__ void __launch_bounds__(BLOCK)
c_scatter_atomic(const unsigned* __restrict__ key, int* __restrict__ cursor, unsigned* __restrict__ ok, int* __restrict__ oi)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= N) return;
    const unsigned k = key[i];
    const int p = atomicAdd(&cursor[k], 1);
    ok[p] = k; oi[p] = i;
}

__global__ void __launch_bounds__(BLOCK)
c_scatter_warp(const unsigned* __restrict__ key, int* __restrict__ cursor, unsigned* __restrict__ ok, int* __restrict__ oi)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x, lane = threadIdx.x & 31;   // N multiple of 32: full warps
    const unsigned k = key[i];
    const unsigned peers = __match_any_sync(FULL_MASK, k);
    const int leader = __ffs(static_cast<int>(peers)) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(&cursor[k], __popc(peers));
    base = __shfl_sync(peers, base, leader);
    const int p = base + __popc(peers & ((1u << lane) - 1u));
    ok[p] = k; oi[p] = i;
}


// ============================================================
// 4. STABLE TILE COUNTING SORT (R = 256)
// ============================================================
// Exactly one pass of the LSD radix sort of ../radix-sort: tile histograms
// stored key-major, one scan gives every (key, tile) its global start,
// each tile is stably sorted by key on chip (cub::BlockRadixSort over 8
// bits, pairs, striped output) and written as contiguous runs.

__global__ void __launch_bounds__(BLOCK)
c_tile_hist(const unsigned* __restrict__ key, int* __restrict__ counts)
{
    __shared__ int h[256];
    h[threadIdx.x] = 0;
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) atomicAdd(&h[key[static_cast<size_t>(blockIdx.x) * TILE + q * BLOCK + threadIdx.x]], 1);
    __syncthreads();
    counts[threadIdx.x * TILES + blockIdx.x] = h[threadIdx.x];
}

__global__ void __launch_bounds__(BLOCK)
c_tile_scatter(const unsigned* __restrict__ key, const int* __restrict__ offsets, unsigned* __restrict__ ok, int* __restrict__ oi)
{
    using Sort = cub::BlockRadixSort<unsigned, BLOCK, ITEMS, int>;
    __shared__ typename Sort::TempStorage tmp;
    __shared__ int h[256], start[256];
    h[threadIdx.x] = 0;
    const size_t base = static_cast<size_t>(blockIdx.x) * TILE;
    unsigned k[ITEMS];
    int v[ITEMS];
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) { const size_t i = base + threadIdx.x * ITEMS + q; k[q] = key[i]; v[q] = static_cast<int>(i); }
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) atomicAdd(&h[k[q]], 1);
    __syncthreads();
    if (threadIdx.x == 0) { int run = 0; for (int d = 0; d < 256; ++d) { start[d] = run; run += h[d]; } }
    Sort(tmp).SortBlockedToStriped(k, v, 0, 8);
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) {
        const int pos = q * BLOCK + threadIdx.x;
        const int p = offsets[k[q] * TILES + blockIdx.x] + pos - start[k[q]];
        ok[p] = k[q]; oi[p] = v[q];
    }
}


// ============================================================
// 5. KEYS ONLY: RUN FILL
// ============================================================
// Definition: after histogram + scan, thread per OUTPUT position writes
//   the key value whose run contains it (binary search over the R starts,
//   cached in shared memory for R = 256; global for larger R).
// Idea: without a payload the sorted array is fully described by the
//   counts: no scatter, perfectly coalesced writes.

__global__ void __launch_bounds__(BLOCK)
c_run_fill(const int* __restrict__ start, int R, unsigned* __restrict__ out)
{
    for (int p = blockIdx.x * BLOCK + threadIdx.x; p < N; p += gridDim.x * BLOCK) {
        int lo = 0, hi = R;                                       // largest v with start[v] <= p
        while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (__ldg(&start[mid]) <= p) lo = mid; else hi = mid; }
        out[p] = static_cast<unsigned>(lo);
    }
}


// ============================================================
// HOST
// ============================================================

template <typename Launcher>
static float benchmark(Launcher launch)
{
    cudaEvent_t a{}, b{};
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    launch(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(a));
    for (int i = 0; i < 10; ++i) launch();
    CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b)); CUDA_CHECK(cudaGetLastError());
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
    return ms / 10;
}

int main()
{
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s. N = %d (key, index) pairs. The input is never modified, so no reset is needed.\n\n", prop.name, N);

    unsigned *d_key, *d_ok, *d_ok2;
    int *d_iota, *d_oi, *d_count, *d_start, *d_counts, *d_offsets;
    const int RMAX = 1 << 16;
    CUDA_CHECK(cudaMalloc(&d_key, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_ok, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_ok2, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_iota, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_oi, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_count, (RMAX + 1) * 4)); CUDA_CHECK(cudaMalloc(&d_start, (RMAX + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_counts, 256ull * TILES * 4)); CUDA_CHECK(cudaMalloc(&d_offsets, 256ull * TILES * 4));
    std::vector<int> iota(N);
    std::iota(iota.begin(), iota.end(), 0);
    CUDA_CHECK(cudaMemcpy(d_iota, iota.data(), N * 4ull, cudaMemcpyHostToDevice));
    size_t t1 = 0, t2 = 0, t3 = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, t1, d_key, d_ok, d_iota, d_oi, N, 0, 16));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, t2, d_count, d_start, RMAX + 1));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, t3, d_counts, d_offsets, 256 * TILES));
    const size_t tmp_bytes = std::max({t1, t2, t3});
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    bool all_ok = true;
    std::vector<unsigned> hk(N), gk(N);
    std::vector<int> gi(N);
    for (int bits : {8, 16}) {
        const int R = 1 << bits;
        uint32_t s = 5u + bits;
        for (auto& x : hk) { s = s * 1664525u + 1013904223u; x = (s >> 8) & (R - 1); }
        CUDA_CHECK(cudaMemcpy(d_key, hk.data(), N * 4ull, cudaMemcpyHostToDevice));
        std::vector<int> ref_perm(N);
        std::iota(ref_perm.begin(), ref_perm.end(), 0);
        std::stable_sort(ref_perm.begin(), ref_perm.end(), [&](int a, int b) { return hk[a] < hk[b]; });
        std::vector<unsigned> ref_keys(N);
        for (int i = 0; i < N; ++i) ref_keys[i] = hk[ref_perm[i]];

        const size_t hsmem = static_cast<size_t>(R) * 4;
        const bool hist_smem_ok = hsmem <= 48 * 1024;
        auto histogram_scan = [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_count, 0, (R + 1) * 4));
            if (hist_smem_ok) c_hist<<<numSMs * 4, BLOCK, hsmem>>>(d_key, R, d_count);
            else {                                                // 64K counters: let CUB histogram it
                size_t b = tmp_bytes;
                CUDA_CHECK(cub::DeviceHistogram::HistogramEven(d_tmp, b, d_key, d_count, R + 1, 0u, static_cast<unsigned>(R), N));
            }
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_count, d_start, R + 1));
        };
        enum Check { STABLE, UNSTABLE, KEYS };
        struct S { const char* name; Check check; bool enabled; std::function<void()> run; };
        const std::vector<S> st = {
            {"1. CUB radix SortPairs, end_bit = log2(R)", STABLE, true, [&]() {
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, b, d_key, d_ok, d_iota, d_oi, N, 0, bits)); }},
            {"2. Counting sort, atomic slot per element", UNSTABLE, true, [&]() {
                histogram_scan(); c_scatter_atomic<<<N / BLOCK, BLOCK>>>(d_key, d_start, d_ok, d_oi); }},
            {"3. Counting sort, warp-aggregated slots", UNSTABLE, true, [&]() {
                histogram_scan(); c_scatter_warp<<<N / BLOCK, BLOCK>>>(d_key, d_start, d_ok, d_oi); }},
            {"4. Stable tile counting sort (one radix pass)", STABLE, R == 256, [&]() {
                c_tile_hist<<<TILES, BLOCK>>>(d_key, d_counts);
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_counts, d_offsets, 256 * TILES));
                c_tile_scatter<<<TILES, BLOCK>>>(d_key, d_offsets, d_ok, d_oi); }},
            {"5. Keys only: histogram + scan + run fill", KEYS, true, [&]() {
                histogram_scan(); c_run_fill<<<numSMs * 8, BLOCK>>>(d_start, R, d_ok2); }},
        };
        std::printf("R = %d distinct keys\n", R);
        std::printf("  %-48s %10s %12s %8s\n", "Strategy", "ms", "Mpairs/s", "valid");
        std::printf("  %s\n", std::string(82, '-').c_str());
        for (const S& x : st) {
            if (!x.enabled) { std::printf("  %-48s %10s\n", x.name, "skipped (R > 256)"); continue; }
            x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            bool ok;
            if (x.check == KEYS) {
                CUDA_CHECK(cudaMemcpy(gk.data(), d_ok2, N * 4ull, cudaMemcpyDeviceToHost));
                ok = gk == ref_keys;
            } else {
                CUDA_CHECK(cudaMemcpy(gk.data(), d_ok, N * 4ull, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(gi.data(), d_oi, N * 4ull, cudaMemcpyDeviceToHost));
                ok = gk == ref_keys;
                if (ok && x.check == STABLE) ok = gi == ref_perm;
                if (ok && x.check == UNSTABLE) {                  // a permutation whose keys match
                    std::vector<char> seen(N, 0);
                    for (int i = 0; i < N && ok; ++i) { const int j = gi[i]; ok = j >= 0 && j < N && !seen[j] && hk[j] == gk[i]; if (ok) seen[j] = 1; }
                }
            }
            all_ok = all_ok && ok;
            const float ms = benchmark(x.run);
            std::printf("  %-48s %10.3f %12.0f %8s\n", x.name, ms, N / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
        }
        std::printf("\n");
    }
    std::printf("6. Range sweep = the two tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_key), static_cast<void*>(d_ok), static_cast<void*>(d_ok2), static_cast<void*>(d_iota), static_cast<void*>(d_oi),
                    static_cast<void*>(d_count), static_cast<void*>(d_start), static_cast<void*>(d_counts), static_cast<void*>(d_offsets), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — COUNTING SORT
// ============================================================================
//
//  #  | Strategy                         | Passes over data        | Stable | Use when
//  ---+----------------------------------+-------------------------+--------+--------------------------------
//  1  | CUB radix, end_bit = log2(R)     | 1-2 digit passes        | yes    | DEFAULT with payload
//  2  | counting sort, atomic per element| hist + scatter          | no     | never (contention on R counters)
//  3  | counting sort, warp-aggregated   | hist + scatter          | no     | unstable is fine, small R
//  4  | stable tile counting sort        | tile hist + scatter     | yes    | hand-written stable, R <= 256
//  5  | keys only: run fill              | hist + coalesced fill   | —      | DEFAULT keys without payload
//
//  THE LESSONS:
//    1. Small key ranges need no comparisons: histogram + scan + placement.
//    2. Without a payload, sorting is just a histogram: write the runs.
//    3. Stability needs ranks among equal keys: tile-local stable sorting gives them.
// ============================================================================
