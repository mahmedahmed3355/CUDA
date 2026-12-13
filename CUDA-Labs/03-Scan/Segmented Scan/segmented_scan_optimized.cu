// ============================================================================
//  SEGMENTED SCAN — OPTIMIZATION STRATEGIES (Scan pattern)
// ============================================================================
//  The array is split into SEGMENTS; the scan RESTARTS at every segment start:
//      values   = [1 2 3 | 4 5 | 6 7 8 9]
//      segments =  ^       ^     ^            (offsets [0, 3, 5, 9] or head flags 1 0 0 1 0 1 0 0 0)
//      inclusive= [1 3 6 | 4 9 | 6 13 21 30]
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo segmented_scan_optimized.cu -o segscan
//  Run:     ./segscan
//
//  Where it is used: ragged / variable-length batches (one scan per sequence
//  in a packed batch, no padding), per-row cumsum, sparse algorithms (one
//  segment per CSR row), segmented sort and segmented reduce, graph
//  algorithms (one segment per vertex's edge list), quicksort partitions.
//
//  What is NEW compared with the flat scans:
//
//    1. TWO WAYS TO DESCRIBE SEGMENTS:
//         offsets (CSR)  : start of every segment -> natural for "team per segment"
//         head flags     : 1 at every segment start -> natural for a flat scan
//         keys           : a segment id per element -> what CUB's ByKey uses
//
//    2. TEAM PER SEGMENT has the same problem as Row Sum: the right team size
//       depends on the segment length, and SKEWED lengths cause imbalance.
//
//    3. THE SEGMENTED OPERATOR turns a segmented scan into ONE flat scan:
//         (f1, v1) (+) (f2, v2) = (f1 | f2,  f2 ? v2 : v1 + v2)
//       "if the right side starts a segment, forget the left side". It is
//       associative, so every flat strategy (decoupled look-back included)
//       works unchanged — and every thread gets the same amount of work, no
//       matter how the segment lengths are distributed.
//
//    4. MORE STATE FOR FREE: adding a third field (number of heads so far)
//       gives each element its segment id, so the same single pass can also
//       write every segment's TOTAL (a segmented reduce for free).
//
//  Three segment layouts, same 16.7M int values (0..3):
//      SHORT  : lengths 1..63      (~32: one per token / small rows)
//      LONG   : lengths 32K..96K   (~64K: few long sequences)
//      SKEWED : 99% length 1..16, 1% length ~50K
//
//  Strategy list:
//   BASIC (team per segment, offsets)
//     1. One thread, sequential                           (reference)
//     2. One thread per segment
//     3. One warp per segment (warp scan + carry)
//     4. One block per segment (block scan + carry)
//   ADVANCED (flat scans)
//     5. Head flags + segmented operator + decoupled look-back (single pass)
//     6. CUB DeviceScan::InclusiveSumByKey (keys = segment ids)
//   COMBINED
//     7. Layout sweep: every strategy on SHORT / LONG / SKEWED
//     8. Full combined: segmented scan + segment ids + segment TOTALS in one pass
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
#include <string>
#include <vector>

// ============================================================
// CUDA ERROR CHECKING
// ============================================================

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
constexpr int WARPS = BLOCK / 32;
constexpr int ITEMS = 8;
constexpr int TILE  = BLOCK * ITEMS;                   // 2048 elements per tile
constexpr unsigned FULL_MASK = 0xffffffffu;

// int indices; segments are non-empty here (empty segments simply have no
// head flag and no elements in the flag-based versions).


// ============================================================
// SHARED HELPERS (int scans)
// ============================================================

__device__ __forceinline__ int warp_incl_scan(int v)
{
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int t = __shfl_up_sync(FULL_MASK, v, d);
        if (lane >= d) v += t;
    }
    return v;
}

__device__ __forceinline__ int block_excl_scan(int v, int& total)
{
    __shared__ int ws[WARPS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int incl = warp_incl_scan(v);
    if (lane == 31) ws[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        const int w  = (lane < WARPS) ? ws[lane] : 0;
        const int wi = warp_incl_scan(w);
        if (lane < WARPS) ws[lane] = wi;
    }
    __syncthreads();
    const int before = (warp > 0) ? ws[warp - 1] : 0;
    total = ws[WARPS - 1];
    __syncthreads();
    return before + incl - v;
}


// ============================================================
// 1. ONE THREAD, SEQUENTIAL
// ============================================================
// How it works: <<<1,1>>>: for each segment, a running sum that restarts.
// Advantages: the definition of the result.  Disadvantages: one thread.

__global__ void segscan_sequential(const int* __restrict__ x, const int* __restrict__ offsets,
                                   int* __restrict__ out, int num_segments)
{
    for (int s = 0; s < num_segments; ++s) {
        int run = 0;
        for (int i = offsets[s]; i < offsets[s + 1]; ++i) { run += x[i]; out[i] = run; }
    }
}


// ============================================================
// 2. ONE THREAD PER SEGMENT
// ============================================================
// How it works: thread s scans segment s sequentially.
// Memory: lanes of a warp read DIFFERENT segments: addresses far apart ->
//   uncoalesced (unless segments are 1-2 elements long).
// Advantages:
//   - Trivial; fine for many very short segments.
// Disadvantages:
//   - Uncoalesced; a warp waits for its LONGEST segment (SKEWED: one lane
//     scans 50K elements while 31 idle); LONG: only ~256 threads for the GPU.

__global__ void __launch_bounds__(BLOCK)
segscan_thread(const int* __restrict__ x, const int* __restrict__ offsets, int* __restrict__ out, int num_segments)
{
    const int s = blockIdx.x * BLOCK + threadIdx.x;
    if (s >= num_segments) return;
    int run = 0;
    for (int i = offsets[s]; i < offsets[s + 1]; ++i) { run += x[i]; out[i] = run; }
}


// ============================================================
// 3. ONE WARP PER SEGMENT (warp scan + carry)
// ============================================================
// How it works: a warp walks its segment in chunks of 32: each chunk is a
//   warp inclusive scan (5 shuffles) plus the CARRY (the total of the earlier
//   chunks), then the carry becomes lane 31's value.
// Memory: coalesced (a chunk is 32 consecutive ints).
// Advantages:
//   - No barriers, no shared memory; the sweet spot for ~32 .. ~2000 elements.
// Disadvantages:
//   - SHORT segments (~32): fine. Very short ones waste lanes.
//   - LONG segments: one warp loops 2000+ times per segment and there are too
//     few segments (warps) to fill the GPU. SKEWED: imbalance between warps.

__global__ void __launch_bounds__(BLOCK)
segscan_warp(const int* __restrict__ x, const int* __restrict__ offsets, int* __restrict__ out, int num_segments)
{
    const int lane = threadIdx.x & 31;
    const int s    = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (s >= num_segments) return;                        // whole warp leaves
    const int start = offsets[s], end = offsets[s + 1];
    int carry = 0;
    for (int base = start; base < end; base += 32) {
        const int i = base + lane;
        const int v = (i < end) ? x[i] : 0;
        const int incl = warp_incl_scan(v) + carry;
        if (i < end) out[i] = incl;
        carry = __shfl_sync(FULL_MASK, incl, 31);
    }
}


// ============================================================
// 4. ONE BLOCK PER SEGMENT (block scan + carry)
// ============================================================
// How it works: 256 threads walk the segment in chunks of 256; each chunk is
//   a block scan (block_excl_scan) plus the carry.
// Memory: coalesced; 8 warps of loads in flight per segment.
// Advantages:
//   - The right team for long segments (thousands of elements).
// Disadvantages:
//   - SHORT segments: 256 threads for ~32 elements (88% idle) + barriers.
//   - LONG: only as many blocks as segments (~256): may underfill a big GPU
//     (split each segment across blocks = the flat approach of 5).

__global__ void __launch_bounds__(BLOCK)
segscan_block(const int* __restrict__ x, const int* __restrict__ offsets, int* __restrict__ out, int num_segments)
{
    const int s = blockIdx.x;
    const int start = offsets[s], end = offsets[s + 1];
    int carry = 0;
    for (int base = start; base < end; base += BLOCK) {
        const int i = base + threadIdx.x;
        const int v = (i < end) ? x[i] : 0;
        int chunk_total;
        const int ex = block_excl_scan(v, chunk_total);
        if (i < end) out[i] = carry + ex + v;
        carry += chunk_total;
    }
    (void)num_segments;
}


// ============================================================
// 5 / 8. HEAD FLAGS + SEGMENTED OPERATOR + DECOUPLED LOOK-BACK
// ============================================================
// How it works: every element becomes a state
//     FV  = (f, v)         f = head flag (1 at a segment start), v = value
//     FVS = (f, v, s)      s = number of heads so far (strategy 8)
//   combined with the SEGMENTED operator (earlier on the left):
//     (f1, v1, s1) (+) (f2, v2, s2) = (f1 | f2,  f2 ? v2 : v1 + v2,  s1 + s2)
//   Associative -> the generic single-pass engine of the "Scan with Other
//   Operators" file runs it unchanged: striped load -> shared transpose ->
//   blocked registers -> sequential scan -> shuffle block scan -> look-back
//   (flags and values in separate arrays, __threadfence ordering).
//   The flags are read as BYTES (uint8): 1 B per element instead of 4.
//   Strategy 8 also writes, for the LAST element of every segment
//   (next element is a head, or the end), totals[s - 1] = v: the segment
//   reduce comes out of the same pass.
// Memory: read 4 B value + 1 B flag, write 4 B per element (+ totals).
// Advantages:
//   - Segment lengths do not matter at all: every thread scans exactly 8
//     elements, every tile 2048. SHORT, LONG and SKEWED run at the same speed.
//   - One kernel, ordered, deterministic.
// Disadvantages:
//   - Needs the head-flag array (1 B/element) — if you only have offsets, it
//     must be built first (a scatter of 1s at the starts).
//   - The state is 8-12 bytes instead of 4: more shuffles and shared memory.

struct FV  { int f; int v; };
struct FVS { int f; int v; int s; };

struct SegOp {                                       // strategy 5
    typedef FV T;
    __device__ static T identity() { T r; r.f = 0; r.v = 0; return r; }
    __device__ T operator()(T a, T b) const { T r; r.f = a.f | b.f; r.v = b.f ? b.v : a.v + b.v; return r; }
    __device__ static T make(int flag, int x) { T r; r.f = flag; r.v = x; return r; }
};

struct SegIdOp {                                     // strategy 8
    typedef FVS T;
    __device__ static T identity() { T r; r.f = 0; r.v = 0; r.s = 0; return r; }
    __device__ T operator()(T a, T b) const {
        T r; r.f = a.f | b.f; r.v = b.f ? b.v : a.v + b.v; r.s = a.s + b.s; return r;
    }
    __device__ static T make(int flag, int x) { T r; r.f = flag; r.v = x; r.s = flag; return r; }
};

template <class T>
__device__ __forceinline__ T shfl_up_T(T v, int d)
{
    T r;
    const unsigned* a = reinterpret_cast<const unsigned*>(&v);
    unsigned*       o = reinterpret_cast<unsigned*>(&r);
    #pragma unroll
    for (int k = 0; k < (int)(sizeof(T) / 4); ++k) o[k] = __shfl_up_sync(FULL_MASK, a[k], d);
    return r;
}

template <class T>
__device__ __forceinline__ T load_volatile(const T* p)
{
    T r;
    const volatile unsigned* a = reinterpret_cast<const volatile unsigned*>(p);
    unsigned* o = reinterpret_cast<unsigned*>(&r);
    #pragma unroll
    for (int k = 0; k < (int)(sizeof(T) / 4); ++k) o[k] = a[k];
    return r;
}

template <class Op>
__device__ __forceinline__ typename Op::T warp_incl_scan_op(typename Op::T v)
{
    const Op op;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const typename Op::T t = shfl_up_T(v, d);
        if (lane >= d) v = op(t, v);
    }
    return v;
}

template <class Op>
__device__ __forceinline__ typename Op::T block_excl_scan_op(typename Op::T v, typename Op::T& total)
{
    typedef typename Op::T T;
    const Op op;
    __shared__ T ws[WARPS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const T incl = warp_incl_scan_op<Op>(v);
    if (lane == 31) ws[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        T w = (lane < WARPS) ? ws[lane] : Op::identity();
        w = warp_incl_scan_op<Op>(w);
        if (lane < WARPS) ws[lane] = w;
    }
    __syncthreads();
    const T before = (warp > 0) ? ws[warp - 1] : Op::identity();
    T ex = shfl_up_T(incl, 1);
    if (lane == 0) ex = Op::identity();
    total = ws[WARPS - 1];
    __syncthreads();
    return op(before, ex);
}

__device__ __forceinline__ int pad(int i) { return i + (i >> 5); }

constexpr int FLAG_AGG = 1, FLAG_PREFIX = 2;
__device__ unsigned int g_tile_counter = 0;

template <class Op, bool TOTALS>
__global__ void __launch_bounds__(BLOCK)
segscan_flags_lookback(const int* __restrict__ x, const uint8_t* __restrict__ heads, int* __restrict__ out,
                       int* __restrict__ totals, int* __restrict__ tflags,
                       typename Op::T* __restrict__ agg, typename Op::T* __restrict__ incl, int n)
{
    typedef typename Op::T T;
    const Op op;
    __shared__ T sh[TILE + TILE / 32];
    __shared__ int shv[TILE + TILE / 32];
    __shared__ int s_tile;
    __shared__ T s_prefix;
    if (threadIdx.x == 0) s_tile = static_cast<int>(atomicAdd(&g_tile_counter, 1u));
    __syncthreads();
    const int tile = s_tile, base = tile * TILE;

    // striped (coalesced) load -> shared -> blocked registers
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const int idx = k * BLOCK + threadIdx.x, g = base + idx;
        sh[pad(idx)] = (g < n) ? Op::make(heads[g], x[g]) : Op::identity();
    }
    __syncthreads();
    T t[ITEMS];
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) t[k] = sh[pad(threadIdx.x * ITEMS + k)];
    __syncthreads();

    // tile scan: sequential in registers, then the block scan of thread states
    T run = Op::identity();
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) { run = op(run, t[k]); t[k] = run; }
    T tile_total;
    const T tprefix = block_excl_scan_op<Op>(run, tile_total);
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) t[k] = op(tprefix, t[k]);

    // decoupled look-back on the tile states
    if (threadIdx.x == 0) {
        T prefix = Op::identity();
        if (tile > 0) {
            agg[tile] = tile_total;
            __threadfence();
            atomicExch(&tflags[tile], FLAG_AGG);
            const volatile int* vf = tflags;
            int j = tile - 1;
            while (true) {
                int f;
                do { f = vf[j]; } while (f == 0);
                __threadfence();
                if (f == FLAG_PREFIX) { prefix = op(load_volatile(&incl[j]), prefix); break; }
                prefix = op(load_volatile(&agg[j]), prefix);
                --j;
            }
        }
        incl[tile] = op(prefix, tile_total);
        __threadfence();
        atomicExch(&tflags[tile], FLAG_PREFIX);
        s_prefix = prefix;
    }
    __syncthreads();
    const T prefix = s_prefix;

    // final values; strategy 8: segment totals at the last element of each segment
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const T r = op(prefix, t[k]);
        shv[pad(threadIdx.x * ITEMS + k)] = r.v;
        if constexpr (TOTALS) {
            const int g = base + threadIdx.x * ITEMS + k;
            if (g < n && (g == n - 1 || heads[g + 1])) totals[r.s - 1] = r.v;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {                     // blocked -> striped (coalesced) store
        const int idx = k * BLOCK + threadIdx.x, g = base + idx;
        if (g < n) out[g] = shv[pad(idx)];
    }
}


// ============================================================
// 6. CUB DeviceScan::InclusiveSumByKey
// ============================================================
// How it works: a key (segment id) per element; consecutive equal keys form a
//   segment. CUB runs a single-pass segmented scan internally (the same
//   flag-style operator, keys compared instead of flags read).
// Advantages:
//   - Library, tuned, any length distribution.
// Disadvantages:
//   - Needs a 4-byte key per element (more traffic than 1-byte flags);
//     available in CUB 1.15+ (CUDA 11.6+).


// ============================================================
// HOST HELPERS
// ============================================================

enum Layout { SHORT_SEGS, LONG_SEGS, SKEWED_SEGS };

static void make_offsets(std::vector<int>& off, int n, Layout layout, uint32_t seed)
{
    off.clear();
    off.push_back(0);
    uint32_t s = seed;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s >> 8; };
    int pos = 0;
    while (pos < n) {
        int len;
        if (layout == SHORT_SEGS)      len = 1 + static_cast<int>(rnd() % 63u);
        else if (layout == LONG_SEGS)  len = 32768 + static_cast<int>(rnd() % 65536u);
        else                           len = (rnd() % 100u == 0u) ? 40000 + static_cast<int>(rnd() % 20000u)
                                                                   : 1 + static_cast<int>(rnd() % 16u);
        len = std::min(len, n - pos);
        pos += len;
        off.push_back(pos);
    }
}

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
    const int iterations = one_ms > 20.0f ? 2 : (one_ms > 2.0f ? 10 : 100);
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

struct LayoutData {
    const char*          name;
    std::vector<int>     off;          // num_segments + 1
    std::vector<uint8_t> heads;        // 1 at every segment start
    std::vector<int>     keys;         // segment id per element
    std::vector<int>     ref;          // CPU segmented inclusive scan
    std::vector<int>     ref_totals;   // per-segment sums
    int*     d_off = nullptr;
    uint8_t* d_heads = nullptr;
    int*     d_keys = nullptr;
    int      segs = 0;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int N = 1 << 24;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    // ---------------- Values ----------------
    std::vector<int> h_x(N);
    { uint32_t s = 12345u; for (int& v : h_x) { s = s * 1664525u + 1013904223u; v = static_cast<int>((s >> 8) & 3u); } }

    // ---------------- Layouts ----------------
    LayoutData L[3];
    L[0].name = "SHORT (1..63)"; L[1].name = "LONG (32K..96K)"; L[2].name = "SKEWED (99% <=16, 1% ~50K)";
    for (int k = 0; k < 3; ++k) {
        LayoutData& d = L[k];
        make_offsets(d.off, N, static_cast<Layout>(k), 777u + k);
        d.segs = static_cast<int>(d.off.size()) - 1;
        d.heads.assign(N, 0); d.keys.assign(N, 0); d.ref.assign(N, 0); d.ref_totals.assign(d.segs, 0);
        for (int s = 0; s < d.segs; ++s) {
            d.heads[d.off[s]] = 1;
            int run = 0;
            for (int i = d.off[s]; i < d.off[s + 1]; ++i) { run += h_x[i]; d.ref[i] = run; d.keys[i] = s; }
            d.ref_totals[s] = run;
        }
        CUDA_CHECK(cudaMalloc(&d.d_off,   (d.segs + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d.d_heads, N * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d.d_keys,  N * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d.d_off,   d.off.data(),   (d.segs + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d.d_heads, d.heads.data(), N * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d.d_keys,  d.keys.data(),  N * sizeof(int), cudaMemcpyHostToDevice));
    }

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d int values; segments: SHORT %d, LONG %d, SKEWED %d\n\n", N, L[0].segs, L[1].segs, L[2].segs);

    int *d_x = nullptr, *d_out = nullptr, *d_totals = nullptr, *d_tflags = nullptr;
    void *d_agg = nullptr, *d_incl = nullptr;
    const int tiles = (N + TILE - 1) / TILE;
    int max_segs = 0; for (auto& d : L) max_segs = std::max(max_segs, d.segs);
    CUDA_CHECK(cudaMalloc(&d_x,   N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_totals, max_segs * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tflags, tiles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_agg,  tiles * sizeof(FVS)));
    CUDA_CHECK(cudaMalloc(&d_incl, tiles * sizeof(FVS)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    unsigned* d_counter = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_counter), g_tile_counter));

    size_t cub_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::InclusiveSumByKey(nullptr, cub_bytes, L[0].d_keys, d_x, d_out, N));
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    auto reset_lookback = [&]() {
        CUDA_CHECK(cudaMemsetAsync(d_tflags, 0, tiles * sizeof(int)));
        CUDA_CHECK(cudaMemsetAsync(d_counter, 0, sizeof(unsigned)));
    };

    struct Strategy {
        const char* name;
        bool        totals;                 // also checks segment totals
        double      bytes_per_elem;
        std::function<void(LayoutData&)> run;
    };
    std::vector<Strategy> strategies = {
        {"1. One thread, sequential", false, 8, [&](LayoutData& d) {
            segscan_sequential<<<1, 1>>>(d_x, d.d_off, d_out, d.segs); }},
        {"2. One thread per segment", false, 8, [&](LayoutData& d) {
            segscan_thread<<<(d.segs + BLOCK - 1) / BLOCK, BLOCK>>>(d_x, d.d_off, d_out, d.segs); }},
        {"3. One warp per segment", false, 8, [&](LayoutData& d) {
            segscan_warp<<<(d.segs + WARPS - 1) / WARPS, BLOCK>>>(d_x, d.d_off, d_out, d.segs); }},
        {"4. One block per segment", false, 8, [&](LayoutData& d) {
            segscan_block<<<d.segs, BLOCK>>>(d_x, d.d_off, d_out, d.segs); }},
        {"5. Head flags + seg. operator, 1 pass", false, 9, [&](LayoutData& d) {
            reset_lookback();
            segscan_flags_lookback<SegOp, false><<<tiles, BLOCK>>>(d_x, d.d_heads, d_out, d_totals, d_tflags,
                static_cast<FV*>(d_agg), static_cast<FV*>(d_incl), N); }},
        {"6. CUB InclusiveSumByKey", false, 12, [&](LayoutData& d) {
            size_t b = cub_bytes;
            CUDA_CHECK(cub::DeviceScan::InclusiveSumByKey(d_cub, b, d.d_keys, d_x, d_out, N)); }},
        {"8. Full combined: scan + seg ids + totals", true, 9, [&](LayoutData& d) {
            reset_lookback();
            segscan_flags_lookback<SegIdOp, true><<<tiles, BLOCK>>>(d_x, d.d_heads, d_out, d_totals, d_tflags,
                static_cast<FVS*>(d_agg), static_cast<FVS*>(d_incl), N); }},
    };

    // ---------------- Run: every strategy on every layout (= strategy 7, the sweep) ----------------
    std::vector<int> h_out(N), h_tot(max_segs);
    struct Cell { float ms; bool ok; };
    std::vector<std::vector<Cell>> table(strategies.size(), std::vector<Cell>(3));
    bool all_ok = true;
    for (size_t si = 0; si < strategies.size(); ++si) {
        for (int k = 0; k < 3; ++k) {
            LayoutData& d = L[k];
            CUDA_CHECK(cudaMemset(d_out, 0xFF, N * sizeof(int)));
            CUDA_CHECK(cudaMemset(d_totals, 0xFF, max_segs * sizeof(int)));
            strategies[si].run(d);
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(int), cudaMemcpyDeviceToHost));
            bool ok = std::memcmp(h_out.data(), d.ref.data(), N * sizeof(int)) == 0;
            if (strategies[si].totals) {
                CUDA_CHECK(cudaMemcpy(h_tot.data(), d_totals, d.segs * sizeof(int), cudaMemcpyDeviceToHost));
                ok = ok && std::memcmp(h_tot.data(), d.ref_totals.data(), d.segs * sizeof(int)) == 0;
            }
            all_ok = all_ok && ok;
            table[si][k] = {benchmark([&]() { strategies[si].run(d); }), ok};
        }
    }

    // ---------------- Results table ----------------
    std::printf("%-42s", "Strategy");
    for (auto& d : L) std::printf(" | %-26s", d.name);
    std::printf("\n%-42s", "");
    for (int k = 0; k < 3; ++k) std::printf(" | %9s %9s %6s", "ms", "GB/s", "check");
    std::printf("\n%s\n", std::string(42 + 3 * 29, '-').c_str());
    for (size_t si = 0; si < strategies.size(); ++si) {
        std::printf("%-42s", strategies[si].name);
        for (int k = 0; k < 3; ++k) {
            const Cell& c = table[si][k];
            const double gbs = strategies[si].bytes_per_elem * N / (c.ms * 1e-3) / 1e9;
            std::printf(" | %9.4f %9.1f %6s", c.ms, gbs, c.ok ? "OK" : "FAIL");
        }
        std::printf("\n");
    }
    std::printf("\nGB/s = minimum bytes per element of the method (value in + out, + flag or key) / time.\n");
    std::printf("Read each COLUMN: team-per-segment winners change with the layout; 5, 6, 8 stay flat.\n");
    std::printf("%s\n", all_ok ? "All strategies correct on all layouts." : "SOME STRATEGIES FAILED.");

    for (auto& d : L) { CUDA_CHECK(cudaFree(d.d_off)); CUDA_CHECK(cudaFree(d.d_heads)); CUDA_CHECK(cudaFree(d.d_keys)); }
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_totals));
    CUDA_CHECK(cudaFree(d_tflags)); CUDA_CHECK(cudaFree(d_agg)); CUDA_CHECK(cudaFree(d_incl)); CUDA_CHECK(cudaFree(d_cub));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SEGMENTED SCAN
// ============================================================================
//
//  #  | Strategy                 | Segment description | Work per thread        | SHORT | LONG  | SKEWED | Use when
//  ---+--------------------------+---------------------+------------------------+-------+-------+--------+-------------------------------
//  1  | sequential               | offsets             | everything             | —     | —     | —      | reference
//  2  | thread per segment       | offsets             | one segment            | ok    | BAD   | BAD    | many tiny segments only
//  3  | warp per segment         | offsets             | one segment / 32 lanes | GOOD  | slow  | uneven | lengths ~32..2000
//  4  | block per segment        | offsets             | one segment / 256      | waste | GOOD  | uneven | lengths in the thousands
//  5  | head flags + operator    | flags (1 B/elem)    | exactly 8 elements     | flat  | flat  | flat   | unknown / skewed lengths
//  6  | CUB InclusiveSumByKey    | keys (4 B/elem)     | tuned                  | flat  | flat  | flat   | real code
//  7  | layout sweep             | —                   | —                      | —     | —     | —      | choosing a team size
//  8  | scan + ids + totals      | flags               | exactly 8 elements     | flat  | flat  | flat   | scan AND segmented reduce at once
//
//  THE LESSONS (what segments add to Scan):
//    1. Team per segment works when lengths are uniform and match the team.
//    2. The segmented operator (f1 | f2, f2 ? v2 : v1 + v2) is associative:
//       it turns ANY segmented scan into ONE flat scan, so all the flat-scan
//       machinery (look-back, coarsening, transposes) applies unchanged and
//       the length distribution stops mattering.
//    3. Choose the representation: offsets for team-per-segment, flags
//       (1 byte) for flat scans, keys when the library needs them.
//    4. Extra fields in the state give extra results in the same pass:
//       segment ids (sum of flags) and segment totals (segmented reduce).
// ============================================================================
