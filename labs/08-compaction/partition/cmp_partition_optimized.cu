// ============================================================================
//  PARTITION (TWO-WAY AND THREE-WAY, STABLE) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Partition = compaction that keeps BOTH sides: selected elements first,
//  rejected elements after (std::stable_partition). Three-way partition
//  splits into < lo | middle | >= hi (quicksort / quickselect pivots, top-k
//  thresholds, bucketing into 3 classes). N = 32M int keys.
//
//  Every element's position = (number of same-class elements before it)
//  + (start of its class region). One scan can count SEVERAL classes at
//  once by PACKING the per-class counts into one integer (16 bits each,
//  tile counts <= 2,048 never overflow).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_partition_optimized.cu -o cmp_partition
//  Run:     ./cmp_partition
//
//  Strategy list (two-way: key < pivot, ~30% selected):
//   BASIC
//     1. Two compactions (select true, then select false): 2 full passes, stable
//     2. Single pass, two atomic counters (front grows up, back grows down): unordered
//   ADVANCED
//     3. Tile count -> scan -> tile scatter: one scan gives BOTH offsets
//        (false offset = elements before tile - trues before tile), stable on both sides
//     4. CUB DevicePartition::If (single pass; the rejected side comes out in REVERSE order)
//   THREE-WAY (< lo 20% | middle | >= hi 30%)
//     5a. Tile scatter with a packed two-counter block scan (one BlockScan for 2 classes)
//     5b. CUB DevicePartition::If three-way overload
//   PAYLOAD
//     6a. Partition 16-byte records directly (move records through the tile scatter)
//     6b. Partition 4-byte indices, then gather the records in partitioned order
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

constexpr int BLOCK = 256, ITEMS = 8, TILE = BLOCK * ITEMS;
constexpr unsigned FULL_MASK = 0xffffffffu;

struct Rec { int key; float a, b, c; };          // 16-byte record

__host__ __device__ __forceinline__ int key_of(int k) { return k; }
__host__ __device__ __forceinline__ int key_of(const Rec& r) { return r.key; }

// class 0: key < lo; class 1: (2-way) everything else / (3-way) lo <= key < hi; class 2: key >= hi
template <int WAYS>
__host__ __device__ __forceinline__ int classify(int k, int lo, int hi)
{
    if (k < lo) return 0;
    return (WAYS == 2 || k < hi) ? 1 : 2;
}

struct Less { int p; __host__ __device__ bool operator()(const int& k) const { return k < p; } };
struct GreaterEq { int p; __host__ __device__ bool operator()(const int& k) const { return k >= p; } };


// ============================================================
// 2. TWO ATOMIC COUNTERS
// ============================================================
// Definition: selected: out[atomicAdd(&front, 1)]; rejected:
//   out[n - 1 - atomicAdd(&back, 1)]. Warp-aggregated (ballot) per side.
// Idea: one pass, no scan, both regions filled from the two ends.
// Advantages: simplest single pass. Disadvantages: unordered on both
//   sides; scattered writes.

__global__ void __launch_bounds__(BLOCK)
p_atomic2(const int* __restrict__ in, int* __restrict__ out, int* __restrict__ counters, int n, int pivot)
{
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i - lane < n; i += gridDim.x * BLOCK) {
        const bool valid = i < n;
        const int k = valid ? in[i] : 0;
        const bool sel = valid && k < pivot, rej = valid && !(k < pivot);
        const unsigned ms = __ballot_sync(FULL_MASK, sel), mr = __ballot_sync(FULL_MASK, rej);
        int bs = 0, br = 0;
        if (lane == 0) { if (ms) bs = atomicAdd(&counters[0], __popc(ms)); if (mr) br = atomicAdd(&counters[1], __popc(mr)); }
        bs = __shfl_sync(FULL_MASK, bs, 0); br = __shfl_sync(FULL_MASK, br, 0);
        const unsigned lt = (1u << lane) - 1u;
        if (sel) out[bs + __popc(ms & lt)] = k;
        if (rej) out[n - 1 - (br + __popc(mr & lt))] = k;
    }
}


// ============================================================
// 3 / 5a / 6. TILE COUNT -> SCAN -> TILE SCATTER (stable, any WAYS)
// ============================================================
// Pass 1: per tile, count class 0 and class 1 (class 2 = rest).
// Device scans turn the counts into "class-c elements before this tile".
// Pass 2: per thread, pack its counts as c0 | c1 << 16 and run ONE block
//   exclusive scan: the low half gives the class-0 rank, the high half the
//   class-1 rank (2,048 elements per tile -> no carry between halves).
//   Class-2 rank = elements before the thread - class-0 rank - class-1 rank.
//   Region starts: class 0 at 0, class 1 at total0, class 2 at
//   total0 + total1 (totals = last scan entry + last count).
// The EMIT_INDEX variant writes the element INDEX instead of the element.
// Advantages: stable on every side, one scan per class, coalesced loads.
// Disadvantages: reads the input twice.

using BlockScanI = cub::BlockScan<int, BLOCK>;

template <int WAYS, typename T>
__global__ void __launch_bounds__(BLOCK)
p_tile_count(const T* __restrict__ in, int* __restrict__ c0, int* __restrict__ c1, int n, int lo, int hi)
{
    __shared__ typename cub::BlockReduce<int, BLOCK>::TempStorage red;
    const size_t first = static_cast<size_t>(blockIdx.x) * TILE + static_cast<size_t>(threadIdx.x) * ITEMS;
    int packed = 0;
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k)
        if (first + k < static_cast<size_t>(n)) {
            const int c = classify<WAYS>(key_of(in[first + k]), lo, hi);
            packed += c == 0 ? 1 : (c == 1 ? (1 << 16) : 0);
        }
    const int total = cub::BlockReduce<int, BLOCK>(red).Sum(packed);
    if (threadIdx.x == 0) { c0[blockIdx.x] = total & 0xffff; c1[blockIdx.x] = total >> 16; }
}

template <int WAYS, bool EMIT_INDEX, typename T, typename O>
__global__ void __launch_bounds__(BLOCK)
p_tile_scatter(const T* __restrict__ in, O* __restrict__ out, const int* __restrict__ s0, const int* __restrict__ s1,
               const int* __restrict__ c0, const int* __restrict__ c1, int tiles, int n, int lo, int hi)
{
    __shared__ typename BlockScanI::TempStorage scan;
    const size_t tile_base = static_cast<size_t>(blockIdx.x) * TILE;
    const size_t first = tile_base + static_cast<size_t>(threadIdx.x) * ITEMS;
    T v[ITEMS];
    int cls[ITEMS], packed = 0;
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const bool ok = first + k < static_cast<size_t>(n);
        if (ok) v[k] = in[first + k];
        cls[k] = ok ? classify<WAYS>(key_of(v[k]), lo, hi) : -1;
        packed += cls[k] == 0 ? 1 : (cls[k] == 1 ? (1 << 16) : 0);
    }
    int rank = 0;
    BlockScanI(scan).ExclusiveSum(packed, rank);
    const int total0 = s0[tiles - 1] + c0[tiles - 1];
    const int total1 = s1[tiles - 1] + c1[tiles - 1];
    const int b0 = s0[blockIdx.x], b1 = s1[blockIdx.x];
    int r0 = rank & 0xffff, r1 = rank >> 16;
    int r2 = threadIdx.x * ITEMS - r0 - r1;                       // elements before me in the tile of class 2
    const int b2 = static_cast<int>(tile_base) - b0 - b1;
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        if (cls[k] < 0) continue;
        int pos;
        if (cls[k] == 0) pos = b0 + r0++;
        else if (cls[k] == 1) pos = total0 + b1 + r1++;
        else pos = total0 + total1 + b2 + r2++;
        if constexpr (EMIT_INDEX) out[pos] = static_cast<O>(first + k);
        else out[pos] = v[k];
    }
}

__global__ void __launch_bounds__(BLOCK)
p_gather_records(const Rec* __restrict__ rec, const int* __restrict__ idx, Rec* __restrict__ out, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) out[i] = rec[__ldg(&idx[i])];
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

static uint64_t fp_range(const int* p, size_t n)
{
    uint64_t h = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t z = static_cast<uint32_t>(p[i]) + 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        h += z ^ (z >> 31);
    }
    return h;
}

int main()
{
    const int N = 1 << 25;
    const int tiles = (N + TILE - 1) / TILE;
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s. N = %d int keys. GB/s = (read + write) / time.\n\n", prop.name, N);

    const int RANGE = 1 << 30, PIVOT = static_cast<int>(0.3 * RANGE), LO = static_cast<int>(0.2 * RANGE), HI = static_cast<int>(0.7 * RANGE);
    std::vector<int> h(N);
    uint32_t s = 5u;
    for (auto& x : h) { s = s * 1664525u + 1013904223u; x = static_cast<int>(s >> 2); }

    int *d_in, *d_out, *d_cnt, *d_c0, *d_c1, *d_s0, *d_s1, *d_idx;
    CUDA_CHECK(cudaMalloc(&d_in, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_out, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_idx, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_cnt, 16));
    for (int** p : {&d_c0, &d_c1, &d_s0, &d_s1}) CUDA_CHECK(cudaMalloc(p, tiles * 4ull));
    CUDA_CHECK(cudaMemcpy(d_in, h.data(), N * 4ull, cudaMemcpyHostToDevice));
    size_t b1 = 0, b2 = 0, b3 = 0, b4 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b1, d_c0, d_s0, tiles));
    CUDA_CHECK(cub::DeviceSelect::If(nullptr, b2, d_in, d_out, d_cnt, N, Less{PIVOT}));
    CUDA_CHECK(cub::DevicePartition::If(nullptr, b3, d_in, d_out, d_cnt, N, Less{PIVOT}));
    CUDA_CHECK(cub::DevicePartition::If(nullptr, b4, d_in, d_out, d_out + N / 2, d_idx, d_cnt, N, Less{LO}, GreaterEq{HI}));
    const size_t tmp_bytes = std::max(std::max(b1, b2), std::max(b3, b4));
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    auto scans = [&]() {
        size_t b = tmp_bytes;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_c0, d_s0, tiles));
        b = tmp_bytes;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_c1, d_s1, tiles));
    };
    bool all_ok = true;
    std::vector<int> got(N);
    auto row = [&](const char* name, float ms, double bytes, bool ok) {
        all_ok = all_ok && ok;
        std::printf("  %-52s %10.3f %10.1f %8s\n", name, ms, bytes / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
    };
    auto fetch = [&]() { CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaMemcpy(got.data(), d_out, N * 4ull, cudaMemcpyDeviceToHost)); };

    // ---------------- two-way ----------------
    std::vector<int> ref2;
    ref2.reserve(N);
    for (int k : h) if (k < PIVOT) ref2.push_back(k);
    const size_t nsel = ref2.size();
    for (int k : h) if (!(k < PIVOT)) ref2.push_back(k);
    std::printf("Two-way partition (%zu selected = %.1f%%)\n", nsel, 100.0 * nsel / N);
    std::printf("  %-52s %10s %10s %8s\n", "Strategy", "ms", "GB/s", "valid");
    std::printf("  %s\n", std::string(84, '-').c_str());
    {
        auto run = [&]() {
            size_t b = tmp_bytes;
            CUDA_CHECK(cub::DeviceSelect::If(d_tmp, b, d_in, d_out, d_cnt, N, Less{PIVOT}));
            b = tmp_bytes;
            CUDA_CHECK(cub::DeviceSelect::If(d_tmp, b, d_in, d_out + nsel, d_cnt + 1, N, GreaterEq{PIVOT}));
        };
        run(); CUDA_KERNEL_CHECK(); fetch();
        row("1. Two compactions (2 passes, stable)", benchmark(run), 2 * 4.0 * N + 4.0 * N, got == ref2);
    }
    {
        auto run = [&]() { CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, 8)); p_atomic2<<<numSMs * 8, BLOCK>>>(d_in, d_out, d_cnt, N, PIVOT); };
        run(); CUDA_KERNEL_CHECK(); fetch();
        const bool ok = fp_range(got.data(), nsel) == fp_range(ref2.data(), nsel) &&
                        fp_range(got.data() + nsel, N - nsel) == fp_range(ref2.data() + nsel, N - nsel);
        row("2. Two atomic counters, warp-aggregated (unordered)", benchmark(run), 8.0 * N, ok);
    }
    {
        auto run = [&]() {
            p_tile_count<2, int><<<tiles, BLOCK>>>(d_in, d_c0, d_c1, N, PIVOT, 0);
            scans();
            p_tile_scatter<2, false, int, int><<<tiles, BLOCK>>>(d_in, d_out, d_s0, d_s1, d_c0, d_c1, tiles, N, PIVOT, 0);
        };
        run(); CUDA_KERNEL_CHECK(); fetch();
        row("3. Tile count -> scan -> scatter (stable)", benchmark(run), 12.0 * N, got == ref2);
    }
    {
        auto run = [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DevicePartition::If(d_tmp, b, d_in, d_out, d_cnt, N, Less{PIVOT})); };
        run(); CUDA_KERNEL_CHECK(); fetch();
        std::reverse(got.begin() + nsel, got.end());              // CUB writes the rejected side back to front
        row("4. CUB DevicePartition::If (rejected reversed)", benchmark(run), 8.0 * N, got == ref2);
    }

    // ---------------- three-way ----------------
    std::vector<int> ref3;
    ref3.reserve(N);
    size_t n0 = 0, n2 = 0;
    for (int k : h) if (k < LO) { ref3.push_back(k); ++n0; }
    for (int k : h) if (k >= LO && k < HI) ref3.push_back(k);
    for (int k : h) if (k >= HI) { ref3.push_back(k); ++n2; }
    std::printf("\nThree-way partition (< lo %.1f%% | middle | >= hi %.1f%%)\n", 100.0 * n0 / N, 100.0 * n2 / N);
    {
        auto run = [&]() {
            p_tile_count<3, int><<<tiles, BLOCK>>>(d_in, d_c0, d_c1, N, LO, HI);
            scans();
            p_tile_scatter<3, false, int, int><<<tiles, BLOCK>>>(d_in, d_out, d_s0, d_s1, d_c0, d_c1, tiles, N, LO, HI);
        };
        run(); CUDA_KERNEL_CHECK(); fetch();
        row("5a. Tile scatter, packed two-counter scan", benchmark(run), 12.0 * N, got == ref3);
    }
    {
        // CUB three-way: first part (< lo), second part (>= hi), unselected (middle) to separate buffers
        int *d_first = d_out, *d_second = d_idx;
        int* d_mid = nullptr;
        CUDA_CHECK(cudaMalloc(&d_mid, N * 4ull));
        auto run = [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DevicePartition::If(d_tmp, b, d_in, d_first, d_second, d_mid, d_cnt, N, Less{LO}, GreaterEq{HI})); };
        run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        int cnts[2];
        CUDA_CHECK(cudaMemcpy(cnts, d_cnt, 8, cudaMemcpyDeviceToHost));
        bool ok = cnts[0] == static_cast<int>(n0) && cnts[1] == static_cast<int>(n2);
        if (ok) {
            std::vector<int> a(n0), b(n2), m(N - n0 - n2);
            CUDA_CHECK(cudaMemcpy(a.data(), d_first, n0 * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), d_second, n2 * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(m.data(), d_mid, m.size() * 4, cudaMemcpyDeviceToHost));
            const bool mid_fwd = std::equal(m.begin(), m.end(), ref3.begin() + n0);
            const bool mid_rev = std::equal(m.rbegin(), m.rend(), ref3.begin() + n0);   // accept either documented order
            ok = std::equal(a.begin(), a.end(), ref3.begin()) && (mid_fwd || mid_rev) &&
                 std::equal(b.begin(), b.end(), ref3.begin() + (N - n2));
        }
        row("5b. CUB DevicePartition::If three-way", benchmark(run), 8.0 * N, ok);
        CUDA_CHECK(cudaFree(d_mid));
    }

    // ---------------- payload: 16-byte records ----------------
    {
        std::vector<Rec> rec(N);
        for (int i = 0; i < N; ++i) rec[i] = {h[i], static_cast<float>(i), 1.0f, 2.0f};
        std::vector<Rec> rref;
        rref.reserve(N);
        for (const Rec& r : rec) if (r.key < PIVOT) rref.push_back(r);
        for (const Rec& r : rec) if (!(r.key < PIVOT)) rref.push_back(r);
        Rec *d_rec, *d_rout;
        CUDA_CHECK(cudaMalloc(&d_rec, N * 16ull)); CUDA_CHECK(cudaMalloc(&d_rout, N * 16ull));
        CUDA_CHECK(cudaMemcpy(d_rec, rec.data(), N * 16ull, cudaMemcpyHostToDevice));
        std::vector<Rec> rgot(N);
        auto check = [&]() {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(rgot.data(), d_rout, N * 16ull, cudaMemcpyDeviceToHost));
            return std::memcmp(rgot.data(), rref.data(), N * 16ull) == 0;
        };
        std::printf("\nPayload: 16-byte records, two-way on the key\n");
        auto r6a = [&]() {
            p_tile_count<2, Rec><<<tiles, BLOCK>>>(d_rec, d_c0, d_c1, N, PIVOT, 0);
            scans();
            p_tile_scatter<2, false, Rec, Rec><<<tiles, BLOCK>>>(d_rec, d_rout, d_s0, d_s1, d_c0, d_c1, tiles, N, PIVOT, 0);
        };
        r6a(); CUDA_KERNEL_CHECK();
        row("6a. Move records through the tile scatter", benchmark(r6a), 48.0 * N, check());
        auto r6b = [&]() {
            p_tile_count<2, int><<<tiles, BLOCK>>>(d_in, d_c0, d_c1, N, PIVOT, 0);   // keys as a separate (SoA) array
            scans();
            p_tile_scatter<2, true, int, int><<<tiles, BLOCK>>>(d_in, d_idx, d_s0, d_s1, d_c0, d_c1, tiles, N, PIVOT, 0);
            p_gather_records<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(d_rec, d_idx, d_rout, N);
        };
        r6b(); CUDA_KERNEL_CHECK();
        row("6b. Partition indices (keys only), gather records", benchmark(r6b), 12.0 * N + 40.0 * N, check());
        CUDA_CHECK(cudaFree(d_rec)); CUDA_CHECK(cudaFree(d_rout));
    }

    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_in), static_cast<void*>(d_out), static_cast<void*>(d_idx), static_cast<void*>(d_cnt),
                    static_cast<void*>(d_c0), static_cast<void*>(d_c1), static_cast<void*>(d_s0), static_cast<void*>(d_s1), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — PARTITION
// ============================================================================
//
//  #   | Strategy                          | Passes | Stable            | Atomics      | Use when
//  ----+-----------------------------------+--------+-------------------+--------------+---------------------------
//  1   | two compactions                   | 2      | yes               | none         | simplest stable
//  2   | two atomic counters               | 1      | no                | per warp     | order irrelevant
//  3   | tile count/scan/scatter           | 2 reads| yes, both sides   | none         | DEFAULT stable 2-way
//  4   | CUB DevicePartition::If           | 1      | selected only     | none         | production (reverse 2nd side)
//  5a  | tile scatter, packed counters     | 2 reads| yes, all 3        | none         | 3-way, one block scan
//  5b  | CUB three-way partition           | 1      | yes               | none         | production 3-way
//  6a  | move 16-byte records              | 2 reads| yes               | none         | payload needed contiguous
//  6b  | partition indices + gather        | —      | yes               | none         | keys SoA, payload used later
//
//  THE LESSONS:
//    1. One scan gives every class's offset: pack several small counters in one integer.
//    2. Stability costs a second read (or a look-back scan); unordered partitions are single-pass.
//    3. Partition the smallest thing that identifies an element (keys / indices), move payload once.
// ============================================================================
