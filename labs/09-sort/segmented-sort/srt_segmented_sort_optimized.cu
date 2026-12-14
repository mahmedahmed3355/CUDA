// ============================================================================
//  SEGMENTED SORT (SORT EVERY SEGMENT INDEPENDENTLY) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Sort each segment of a ragged array: neighbours of every vertex (CSR
//  column indices), candidates of every query in retrieval, tokens of every
//  sequence, per-key groups. 65,536 segments with very uneven lengths:
//  ~70% have 1-32 keys, ~28% have 33-2,048, ~0.2% have 10K-70K
//  (~25M keys in total).
//
//  The difficulty is the LENGTH DISTRIBUTION: a block per segment wastes
//  the block on 3-key segments; a warp per segment cannot handle 70K keys.
//  Options: turn it into ONE global sort (make the segment id part of the
//  key), or pick a different method per size class (binning = compaction
//  of segment ids by length).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo srt_segmented_sort_optimized.cu -o srt_segmented
//  Run:     ./srt_segmented
//
//  Strategy list:
//   BASIC
//     1. One global sort of 64-bit keys (segment_id << 32 | key), 49 significant bits
//     2. Two stable sorts (LSD idea): sort by key, then stable sort by segment id
//   ADVANCED
//     3. CUB DeviceSegmentedRadixSort (block per segment)
//     4. CUB DeviceSegmentedSort (size-aware: warp / block / multi-block per segment)
//     5. Hand-made size binning: segment ids partitioned by length (3 CUB selects), then
//        warp-per-segment shuffle bitonic (<= 32), block-per-segment BlockRadixSort (<= 2,048),
//        device radix sort per large segment
//   COMBINED
//     6. Distribution sweep: the mixed distribution above vs uniform 384-key segments
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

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

constexpr int NSEG = 1 << 16, SEG_BITS = 17;
constexpr int BLOCK = 256, ITEMS = 8, TILE = BLOCK * ITEMS;
constexpr unsigned FULL_MASK = 0xffffffffu;

struct LenAtMost { const int* off; int lo, hi; __host__ __device__ bool operator()(const int& s) const { const int L = off[s + 1] - off[s]; return L > lo && L <= hi; } };


// ============================================================
// 1 / 2. SEGMENT ID AS PART OF THE KEY
// ============================================================
// 1: key64 = segment_id << 32 | key; one radix sort on bits [0, 49) puts
//    segments in order and sorts inside each; take the low 32 bits.
// 2: LSD trick: stable sort by the 32-bit key carrying the segment id as
//    value, then stable sort by segment id (17 bits) carrying the key.
// Advantages: one generic library call, insensitive to the length
//   distribution. Disadvantages: sorts the whole array globally (more
//   passes and 8-byte keys) although segments are independent.

__global__ void __launch_bounds__(BLOCK)
s_tag(const int* __restrict__ off, const unsigned* __restrict__ keys, unsigned long long* __restrict__ k64, unsigned* __restrict__ segid)
{
    const int seg = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (seg >= NSEG) return;
    for (int i = off[seg] + lane; i < off[seg + 1]; i += 32) {
        if (k64) k64[i] = (static_cast<unsigned long long>(seg) << 32) | keys[i];
        if (segid) segid[i] = static_cast<unsigned>(seg);
    }
}

__global__ void __launch_bounds__(BLOCK)
s_low32(const unsigned long long* __restrict__ k64, unsigned* __restrict__ out, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) out[i] = static_cast<unsigned>(k64[i]);
}


// ============================================================
// 5. SIZE-BINNED KERNELS
// ============================================================
// Small (<= 32): warp per segment, one key per lane (padding = UINT_MAX),
//   15-stage bitonic network entirely in __shfl_xor_sync.
// Medium (<= 2,048): block per segment, 8 keys per thread, padded,
//   cub::BlockRadixSort, blocked store of the valid prefix.
// Large: cub::DeviceRadixSort on each segment from the host (few calls).

__global__ void __launch_bounds__(BLOCK)
s_warp_small(const int* __restrict__ list, const int* __restrict__ count, const int* __restrict__ off,
             const unsigned* __restrict__ in, unsigned* __restrict__ out)
{
    const int w = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= *count) return;
    const int seg = list[w], b = off[seg], n = off[seg + 1] - b;
    unsigned v = lane < n ? in[b + lane] : UINT_MAX;
    for (int k = 2; k <= 32; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            const unsigned o = __shfl_xor_sync(FULL_MASK, v, j);
            v = (((lane & j) == 0) == ((lane & k) == 0)) ? min(v, o) : max(v, o);
        }
    if (lane < n) out[b + lane] = v;
}

__global__ void __launch_bounds__(BLOCK)
s_block_medium(const int* __restrict__ list, const int* __restrict__ count, const int* __restrict__ off,
               const unsigned* __restrict__ in, unsigned* __restrict__ out)
{
    using Sort = cub::BlockRadixSort<unsigned, BLOCK, ITEMS>;
    __shared__ typename Sort::TempStorage tmp;
    if (static_cast<int>(blockIdx.x) >= *count) return;           // block-uniform
    const int seg = list[blockIdx.x], b = off[seg], n = off[seg + 1] - b;
    unsigned r[ITEMS];
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) { const int i = threadIdx.x * ITEMS + q; r[q] = i < n ? in[b + i] : UINT_MAX; }
    Sort(tmp).Sort(r);
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) { const int i = threadIdx.x * ITEMS + q; if (i < n) out[b + i] = r[q]; }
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
    const float both = t([&]() { reset(); run(); }, 3), r = t(reset, 3);
    CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
    return std::max(0.0f, both - r);
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    bool all_ok = true;
    uint32_t s = 15u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };

    for (int dist = 0; dist < 2; ++dist) {
        std::vector<int> off(NSEG + 1, 0);
        for (int g = 0; g < NSEG; ++g) {
            int L;
            if (dist == 1) L = 384;
            else {
                const unsigned r = rnd() % 10000;
                L = r < 7000 ? 1 + static_cast<int>(rnd() % 32) : (r < 9980 ? 33 + static_cast<int>(rnd() % 2016) : 10000 + static_cast<int>(rnd() % 60000));
            }
            off[g + 1] = off[g] + L;
        }
        const int NT = off[NSEG];
        std::vector<unsigned> h(NT);
        for (auto& x : h) x = rnd();
        std::vector<unsigned> ref(h);
        for (int g = 0; g < NSEG; ++g) std::sort(ref.begin() + off[g], ref.begin() + off[g + 1]);
        std::vector<int> large;
        for (int g = 0; g < NSEG; ++g) if (off[g + 1] - off[g] > TILE) large.push_back(g);

        unsigned *d_orig, *d_in, *d_out, *d_seg, *d_seg2, *d_k2;
        unsigned long long *d_k64, *d_k64b;
        int *d_off, *d_lists, *d_counts;
        CUDA_CHECK(cudaMalloc(&d_orig, NT * 4ull)); CUDA_CHECK(cudaMalloc(&d_in, NT * 4ull)); CUDA_CHECK(cudaMalloc(&d_out, NT * 4ull));
        CUDA_CHECK(cudaMalloc(&d_seg, NT * 4ull)); CUDA_CHECK(cudaMalloc(&d_seg2, NT * 4ull)); CUDA_CHECK(cudaMalloc(&d_k2, NT * 4ull));
        CUDA_CHECK(cudaMalloc(&d_k64, NT * 8ull)); CUDA_CHECK(cudaMalloc(&d_k64b, NT * 8ull));
        CUDA_CHECK(cudaMalloc(&d_off, (NSEG + 1) * 4)); CUDA_CHECK(cudaMalloc(&d_lists, 3 * NSEG * 4)); CUDA_CHECK(cudaMalloc(&d_counts, 16));
        CUDA_CHECK(cudaMemcpy(d_orig, h.data(), NT * 4ull, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_off, off.data(), (NSEG + 1) * 4, cudaMemcpyHostToDevice));
        thrust::counting_iterator<int> ids(0);
        size_t t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0, t6 = 0;
        CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, t1, d_k64, d_k64b, NT, 0, 32 + SEG_BITS));
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, t2, d_in, d_k2, d_seg, d_seg2, NT));
        CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortKeys(nullptr, t3, d_in, d_out, NT, NSEG, d_off, d_off + 1));
        CUDA_CHECK(cub::DeviceSegmentedSort::SortKeys(nullptr, t4, d_in, d_out, NT, NSEG, d_off, d_off + 1));
        CUDA_CHECK(cub::DeviceSelect::If(nullptr, t5, ids, d_lists, d_counts, NSEG, LenAtMost{d_off, 0, 32}));
        CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, t6, d_in, d_out, 70000));
        const size_t tmp_bytes = std::max({t1, t2, t3, t4, t5, t6});
        void* d_tmp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
        auto reset = [&]() { CUDA_CHECK(cudaMemcpyAsync(d_in, d_orig, NT * 4ull, cudaMemcpyDeviceToDevice)); };
        const unsigned gS = NSEG / (BLOCK / 32), gN = (NT + BLOCK - 1) / BLOCK;

        unsigned* result = nullptr;
        const std::vector<std::pair<const char*, std::function<void()>>> st = {
            {"1. One global sort of (segment << 32 | key)", [&]() {
                s_tag<<<gS, BLOCK>>>(d_off, d_in, d_k64, nullptr);
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, d_k64, d_k64b, NT, 0, 32 + SEG_BITS));
                s_low32<<<gN, BLOCK>>>(d_k64b, d_out, NT); result = d_out; }},
            {"2. Two stable sorts (key, then segment id)", [&]() {
                s_tag<<<gS, BLOCK>>>(d_off, d_in, nullptr, d_seg);
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, b, d_in, d_k2, d_seg, d_seg2, NT));
                b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, b, d_seg2, d_seg, d_k2, d_out, NT, 0, SEG_BITS));
                result = d_out; }},
            {"3. CUB DeviceSegmentedRadixSort", [&]() {
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortKeys(d_tmp, b, d_in, d_out, NT, NSEG, d_off, d_off + 1)); result = d_out; }},
            {"4. CUB DeviceSegmentedSort (size-aware)", [&]() {
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSegmentedSort::SortKeys(d_tmp, b, d_in, d_out, NT, NSEG, d_off, d_off + 1)); result = d_out; }},
            {"5. Size bins: warp / block / device per segment", [&]() {
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::If(d_tmp, b, ids, d_lists, d_counts, NSEG, LenAtMost{d_off, 0, 32}));
                b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::If(d_tmp, b, ids, d_lists + NSEG, d_counts + 1, NSEG, LenAtMost{d_off, 32, TILE}));
                s_warp_small<<<gS, BLOCK>>>(d_lists, d_counts, d_off, d_in, d_out);
                s_block_medium<<<NSEG, BLOCK>>>(d_lists + NSEG, d_counts + 1, d_off, d_in, d_out);
                for (int g : large) {                             // few large segments: device-wide sorts
                    const int L = off[g + 1] - off[g];
                    size_t bb = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, bb, d_in + off[g], d_out + off[g], L));
                }
                result = d_out; }},
        };
        if (dist == 0) std::printf("GPU: %s.\n\n", prop.name);
        std::printf("%s: %d segments, %d keys, %zu segments longer than %d\n", dist == 0 ? "MIXED lengths (1..70K)" : "UNIFORM 384-key segments",
                    NSEG, NT, large.size(), TILE);
        std::printf("  %-50s %10s %12s %8s\n", "Strategy", "ms", "Mkeys/s", "sorted");
        std::printf("  %s\n", std::string(84, '-').c_str());
        std::vector<unsigned> got(NT);
        for (const auto& [name, run] : st) {
            reset(); CUDA_CHECK(cudaMemset(d_out, 0, NT * 4ull));
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), result, NT * 4ull, cudaMemcpyDeviceToHost));
            const bool ok = got == ref;
            all_ok = all_ok && ok;
            const float ms = time_with_reset(run, reset);
            std::printf("  %-50s %10.3f %12.0f %8s\n", name, ms, NT / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
        }
        std::printf("\n");
        for (void* p : {static_cast<void*>(d_orig), static_cast<void*>(d_in), static_cast<void*>(d_out), static_cast<void*>(d_seg),
                        static_cast<void*>(d_seg2), static_cast<void*>(d_k2), static_cast<void*>(d_k64), static_cast<void*>(d_k64b),
                        static_cast<void*>(d_off), static_cast<void*>(d_lists), static_cast<void*>(d_counts), d_tmp})
            CUDA_CHECK(cudaFree(p));
    }
    std::printf("6. Distribution sweep = the two tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SEGMENTED SORT
// ============================================================================
//
//  #  | Strategy                          | Work                     | Sensitive to lengths | Use when
//  ---+-----------------------------------+--------------------------+----------------------+-------------------------
//  1  | global sort of (seg << 32 | key)  | 7 passes of 8-byte keys  | no                   | simple, any distribution
//  2  | two stable sorts                  | 4 + 3 passes, pairs      | no                   | 32-bit keys only
//  3  | CUB segmented radix (block/seg)   | per segment              | yes (tiny segs waste)| uniform medium segments
//  4  | CUB DeviceSegmentedSort           | size-aware               | handled              | DEFAULT
//  5  | hand-made size bins               | warp / block / device    | handled              | custom keys / fused work
//
//  THE LESSONS:
//    1. Folding the segment id into the key turns a ragged problem into one regular sort.
//    2. Match the worker size to the segment size: warp, block, or whole device.
//    3. Binning segments by size is a compaction (select by length) feeding specialized kernels.
// ============================================================================
