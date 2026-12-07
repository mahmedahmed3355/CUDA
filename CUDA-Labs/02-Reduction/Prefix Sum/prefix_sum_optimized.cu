// ============================================================================
//  PREFIX SUM (SCAN) — OPTIMIZATION STRATEGIES (Scan pattern)
// ============================================================================
//  Exclusive scan:  out[i] = in[0] + in[1] + ... + in[i-1]      (out[0] = 0)
//  Inclusive scan:  out[i] = in[0] + ... + in[i]                 (= exclusive + in[i])
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo prefix_sum_optimized.cu -o scan
//  Run:     ./scan
//
//  Where it is used: "where does each thread write?" — stream compaction,
//  radix sort, CSR row pointers, histogram -> CDF, allocation of variable-size
//  outputs, top-p sampling (cumsum of probabilities), and with other operators:
//  linear recurrences (Mamba / SSM selective scan), segmented operations.
//
//  What is NEW compared with Reduction:
//
//    1. N OUTPUTS, NOT 1. Every element needs the sum of ALL elements before
//       it. Minimum traffic = read 4 B + write 4 B per element (like a copy):
//       the goal is a scan as fast as cudaMemcpy.
//
//    2. WORK EFFICIENCY. Sequential scan does N-1 adds. Hillis-Steele does
//       N log N (fast steps, wasteful work). Blelloch does ~2N (up-sweep +
//       down-sweep). On a GPU with limited ALU per byte, work matters less
//       than barriers and memory passes — the table shows it.
//
//    3. THREE LEVELS, like Reduction:  thread (sequential, registers) ->
//       warp (__shfl_up_sync) -> block (scan of warp totals) -> grid.
//       The GRID level is the hard part: tile i needs the totals of ALL
//       tiles before it. Four answers:
//         scan-then-propagate   : 3 kernels, 16 B/elem (output written twice)
//         reduce-then-scan      : 3 kernels, 12 B/elem (input read twice)
//         chained scan          : 1 kernel, 8 B/elem, tiles wait in a chain
//         decoupled look-back   : 1 kernel, 8 B/elem, CUB's single-pass scan
//
//    4. INTEGERS FOR EXACTNESS. Offsets and counts are integers; this file
//       scans int32 (validation exact). Float scans add the rounding issues
//       of the Sum file, and order differs per strategy.
//
//  Strategy list (all produce an EXCLUSIVE scan of int32):
//     0. Bandwidth reference (cudaMemcpy D2D)            -> the 8 B/elem ceiling
//     1. One thread, sequential                          -> correct, hopeless
//   BLOCK-LEVEL ALGORITHMS (grid level = scan-then-propagate for all):
//     2. Hillis-Steele in shared memory (1 elem/thread, double buffer)
//     3. Blelloch work-efficient (2 elem/thread), with bank conflicts
//     4. Blelloch + conflict-free padding
//     5. Warp-shuffle block scan (__shfl_up_sync, 1 elem/thread)
//     6. Thread coarsening: 8 elements/thread in registers + shuffle block scan
//   GRID-LEVEL STRATEGIES (block algorithm = 6):
//     7. Reduce-then-scan (3 kernels, read twice, write once)
//     8. Chained scan, single pass (each tile waits for its predecessor)
//     9. Decoupled look-back, single pass (Merrill & Garland)
//    10. CUB DeviceScan::ExclusiveSum                     -> the library reference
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
constexpr int ITEMS = 8;                       // strategy 6+: elements per thread
constexpr int TILE_COARSE = BLOCK * ITEMS;     // 2048 elements per tile
constexpr unsigned FULL_MASK = 0xffffffffu;

// int indices: valid for N well below 2^31.


// ============================================================
// SHARED HELPERS: warp and block scans with shuffles
// ============================================================

// Inclusive warp scan: lane k gets v[0] + ... + v[k].  log2(32) = 5 steps.
//   __shfl_up_sync(mask, v, d) returns lane (k - d)'s value; lanes k < d get
//   their own value back, so they must not add it (the 'if').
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

// Exclusive block scan of one value per thread. Returns this thread's
// exclusive prefix; 'total' gets the block total (all threads).
//   step 1: every warp scans itself                         (shuffles)
//   step 2: lane 31 of each warp publishes its warp total   (shared)
//   step 3: warp 0 scans the 8 warp totals                  (shuffles)
//   step 4: each thread adds the total of the warps before it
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
    __syncthreads();                                   // ws may be reused by the caller
    return before + incl - v;
}

// ---- thread coarsening helpers: ITEMS consecutive ints per thread ----
// Thread t of the tile owns elements [base + t*ITEMS, base + t*ITEMS + ITEMS).
__device__ __forceinline__ void load_items(const int* __restrict__ in, int base, int n, int (&x)[ITEMS])
{
    const int first = base + threadIdx.x * ITEMS;
    if (first + ITEMS <= n) {                          // full: two 16-byte loads
        const int4 a = *reinterpret_cast<const int4*>(in + first);
        const int4 b = *reinterpret_cast<const int4*>(in + first + 4);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    } else {
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) x[k] = (first + k < n) ? in[first + k] : 0;
    }
}

__device__ __forceinline__ void store_items(int* __restrict__ out, int base, int n, const int (&x)[ITEMS])
{
    const int first = base + threadIdx.x * ITEMS;
    if (first + ITEMS <= n) {
        *reinterpret_cast<int4*>(out + first)     = make_int4(x[0], x[1], x[2], x[3]);
        *reinterpret_cast<int4*>(out + first + 4) = make_int4(x[4], x[5], x[6], x[7]);
    } else {
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) if (first + k < n) out[first + k] = x[k];
    }
}

// Exclusive scan of a whole coarsened tile in registers: x becomes the
// exclusive prefixes INSIDE the tile; returns the tile total.
__device__ __forceinline__ int tile_excl_scan(int (&x)[ITEMS])
{
    int run = 0;                                        // 1) sequential, in registers
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) { const int v = x[k]; x[k] = run; run += v; }
    int total;
    const int offset = block_excl_scan(run, total);    // 2) scan of the thread totals
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) x[k] += offset;     // 3) add the thread's offset
    return total;
}


// ============================================================
// 0. BANDWIDTH REFERENCE
// ============================================================
// A scan reads 4 B and writes 4 B per element: exactly a copy. The best scans
// run at ~ memcpy speed.


// ============================================================
// 1. ONE THREAD, SEQUENTIAL
// ============================================================
// How it works: <<<1, 1>>>: run += in[i] in a loop. N-1 adds, the CPU way.
// Advantages:
//   - Obviously correct; the work-optimal algorithm (N-1 adds).
// Disadvantages:
//   - One thread of one SM: uses ~0.01% of the GPU. Shows why a parallel
//     scan must do MORE work (or the same) to use thousands of threads.

__global__ void scan_sequential(const int* __restrict__ in, int* __restrict__ out, int n)
{
    int run = 0;
    for (int i = 0; i < n; ++i) { const int v = in[i]; out[i] = run; run += v; }
}


// ============================================================
// GRID LEVEL FOR STRATEGIES 2-6: SCAN-THEN-PROPAGATE
// ============================================================
// Every block kernel below: scans its tile (exclusive, local), writes it, and
// writes its tile total to sums[blockIdx.x]. Then the host:
//   - scans the 'sums' array (recursively, with the same block kernel),
//   - launches add_offsets: out[i] += scanned_sums[tile of i].
// Traffic: read 4 + write 4 (tile scan) + read 4 + write 4 (add) = 16 B/elem.

__global__ void __launch_bounds__(BLOCK)
add_offsets(int* __restrict__ out, const int* __restrict__ offsets, int n, int tile)
{
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += BLOCK * gridDim.x)
        out[i] += offsets[i / tile];
}


// ============================================================
// 2. HILLIS-STEELE IN SHARED MEMORY (1 element/thread)
// ============================================================
// How it works: log2(256) = 8 steps; at step d every thread adds the value
//   d positions to its left. A second buffer avoids reading a value another
//   thread is overwriting in the same step (double buffering).
//       step 1: x[i] += x[i-1]   step 2: x[i] += x[i-2]   step 3: x[i] += x[i-4] ...
// Memory optimization: one global read and write per element (tile level);
//   all steps in shared memory.
// Advantages:
//   - Simplest parallel scan; only log2(B) steps (short critical path).
// Disadvantages:
//   - Work-INEFFICIENT: B log B adds per tile (8x more than needed).
//   - A __syncthreads per step; 1 element per thread -> tiny tiles ->
//     65536 tile totals -> deep recursion at the grid level.

__global__ void __launch_bounds__(BLOCK)
tile_hillis_steele(const int* __restrict__ in, int* __restrict__ out, int* __restrict__ sums, int n)
{
    __shared__ int buf[2][BLOCK];
    const int tid = threadIdx.x;
    const int i   = blockIdx.x * BLOCK + tid;
    const int v   = (i < n) ? in[i] : 0;
    int p = 0;
    buf[0][tid] = v;
    __syncthreads();
    for (int d = 1; d < BLOCK; d <<= 1) {
        int t = buf[p][tid];
        if (tid >= d) t += buf[p][tid - d];
        buf[1 - p][tid] = t;
        p = 1 - p;
        __syncthreads();
    }
    const int incl = buf[p][tid];
    if (i < n) out[i] = incl - v;                       // exclusive = inclusive - own value
    if (tid == BLOCK - 1) sums[blockIdx.x] = incl;
}


// ============================================================
// 3 / 4. BLELLOCH WORK-EFFICIENT SCAN (2 elements/thread)
// ============================================================
// How it works (tile = 2 * BLOCK = 512):
//   UP-SWEEP (a reduction tree, in place): pairs at distance 1, 2, 4, ...
//     s[b] += s[a]; afterwards the last element holds the tile total.
//   Set the last element to 0 (the identity).
//   DOWN-SWEEP (walk the tree back): at each node
//     t = s[a]; s[a] = s[b]; s[b] += t;
//   Result: the exclusive scan in place. ~2N adds total (work-efficient).
// Memory optimization (strategy 4 = PAD): at deep levels threads access
//   s[offset*(2*tid+1)-1] with offset = 16, 32, ... -> many threads hit the
//   same bank. Padding inserts one empty word every 32 (index + index/32), so
//   those addresses spread over different banks (GPU Gems 3, ch. 39).
// Advantages:
//   - O(N) work; 2 elements per thread (half the tiles of 2).
// Disadvantages:
//   - 2 x log2(512) = 18 barriers per tile; active threads halve at every
//     level (idle warps); bank conflicts unless padded.

template <bool PAD>
__device__ __forceinline__ int pad(int i) { return PAD ? i + (i >> 5) : i; }

template <bool PAD>
__global__ void __launch_bounds__(BLOCK)
tile_blelloch(const int* __restrict__ in, int* __restrict__ out, int* __restrict__ sums, int n)
{
    constexpr int T = 2 * BLOCK;
    __shared__ int s[T + (PAD ? T / 32 : 0)];
    const int tid  = threadIdx.x;
    const int base = blockIdx.x * T;
    const int ai = tid, bi = tid + BLOCK;                    // coalesced loads: two halves
    s[pad<PAD>(ai)] = (base + ai < n) ? in[base + ai] : 0;
    s[pad<PAD>(bi)] = (base + bi < n) ? in[base + bi] : 0;

    int offset = 1;
    for (int d = T >> 1; d > 0; d >>= 1) {                   // up-sweep
        __syncthreads();
        if (tid < d) {
            const int a = offset * (2 * tid + 1) - 1, b = offset * (2 * tid + 2) - 1;
            s[pad<PAD>(b)] += s[pad<PAD>(a)];
        }
        offset <<= 1;
    }
    if (tid == 0) {
        sums[blockIdx.x] = s[pad<PAD>(T - 1)];
        s[pad<PAD>(T - 1)] = 0;                               // identity at the root
    }
    for (int d = 1; d < T; d <<= 1) {                        // down-sweep
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            const int a = offset * (2 * tid + 1) - 1, b = offset * (2 * tid + 2) - 1;
            const int t = s[pad<PAD>(a)];
            s[pad<PAD>(a)] = s[pad<PAD>(b)];
            s[pad<PAD>(b)] += t;
        }
    }
    __syncthreads();
    if (base + ai < n) out[base + ai] = s[pad<PAD>(ai)];
    if (base + bi < n) out[base + bi] = s[pad<PAD>(bi)];
}


// ============================================================
// 5. WARP-SHUFFLE BLOCK SCAN (1 element/thread)
// ============================================================
// How it works: block_excl_scan(): each warp scans itself with 5
//   __shfl_up_sync steps, warp totals go through shared memory once, warp 0
//   scans them, everyone adds. 2-3 barriers per tile instead of 8-18.
// Memory optimization: almost no shared memory traffic; registers only.
// Advantages:
//   - Fewest barriers; no bank conflicts; short code.
// Disadvantages:
//   - Still 1 element per thread: tiny tiles, 65536 tile totals, the grid
//     level (recursion + add pass) dominates.

__global__ void __launch_bounds__(BLOCK)
tile_warp_shuffle(const int* __restrict__ in, int* __restrict__ out, int* __restrict__ sums, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    const int v = (i < n) ? in[i] : 0;
    int total;
    const int ex = block_excl_scan(v, total);
    if (i < n) out[i] = ex;
    if (threadIdx.x == 0) sums[blockIdx.x] = total;
}


// ============================================================
// 6. THREAD COARSENING: 8 ELEMENTS/THREAD IN REGISTERS
// ============================================================
// How it works: each thread loads 8 CONSECUTIVE elements (two int4 loads),
//   scans them sequentially in registers (7 adds, no communication), then the
//   block scans the 256 thread totals with shuffles (block_excl_scan), and
//   every thread adds its offset to its 8 values and stores two int4.
// Memory optimization: 16-byte loads/stores; tiles of 2048 -> 8x fewer tiles
//   than 5 -> a much smaller grid level.
//   (Note: lanes read 32-byte chunks 32 bytes apart, so each int4 load
//   instruction is half-efficient; the pair of loads covers full lines and L1
//   merges them. CUB goes further: it loads "striped" (perfectly coalesced)
//   and transposes to "blocked" through shared memory.)
// Advantages:
//   - The ALGORITHM CASCADING idea of Reduction again: sequential work in
//     registers (cheap) + parallel work only across threads (expensive).
//     Work-efficient AND barrier-light.
// Disadvantages:
//   - More registers per thread; tail handling.

__global__ void __launch_bounds__(BLOCK)
tile_coarsened(const int* __restrict__ in, int* __restrict__ out, int* __restrict__ sums, int n)
{
    const int base = blockIdx.x * TILE_COARSE;
    int x[ITEMS];
    load_items(in, base, n, x);
    const int total = tile_excl_scan(x);
    store_items(out, base, n, x);
    if (threadIdx.x == 0) sums[blockIdx.x] = total;
}


// ============================================================
// 7. REDUCE-THEN-SCAN (3 kernels, 12 B/elem)
// ============================================================
// How it works:
//   kernel A: each tile only SUMS its elements -> sums[t]          (read 4)
//   host    : exclusive scan of sums (small, recursive)
//   kernel C: each tile scans with its starting offset sums_scanned[t]
//             and writes the FINAL result directly                (read 4 + write 4)
// Memory optimization: the output is written ONCE (no add pass): 12 B/elem
//   instead of 16. Reading twice is cheaper than writing twice (and the
//   reduce pass is a pure read stream).
// Advantages:
//   - Deterministic, no inter-block communication, easy to reason about.
//   - The classic choice before single-pass scans (Thrust used it).
// Disadvantages:
//   - The input is read twice; 3+ launches.

__global__ void __launch_bounds__(BLOCK)
tile_reduce(const int* __restrict__ in, int* __restrict__ sums, int n)
{
    const int base = blockIdx.x * TILE_COARSE;
    int x[ITEMS];
    load_items(in, base, n, x);
    int s = 0;
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) s += x[k];
    int total;
    block_excl_scan(s, total);                          // (a reduction would do; reuse the helper)
    if (threadIdx.x == 0) sums[blockIdx.x] = total;
}

__global__ void __launch_bounds__(BLOCK)
tile_scan_with_offset(const int* __restrict__ in, int* __restrict__ out, const int* __restrict__ offsets, int n)
{
    const int base = blockIdx.x * TILE_COARSE;
    int x[ITEMS];
    load_items(in, base, n, x);
    tile_excl_scan(x);
    const int off = offsets[blockIdx.x];
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) x[k] += off;
    store_items(out, base, n, x);
}


// ============================================================
// 8 / 9. SINGLE-PASS SCANS: CHAINED and DECOUPLED LOOK-BACK
// ============================================================
// Both: ONE kernel, read 4 + write 4 per element. Each tile:
//   1. gets a DYNAMIC tile id from a global atomic counter (tiles are numbered
//      in the order they START, so a tile's predecessors are already running
//      or done -> no deadlock even if blocks are scheduled out of order),
//   2. scans its tile locally (strategy 6),
//   3. finds the sum of ALL previous tiles (its exclusive prefix),
//   4. adds it and writes the final values.
// Tile status = one 64-bit word {flag, value}, published with a single
// atomicExch so flag and value always become visible TOGETHER:
//   flag 0 = not ready, 1 = AGGREGATE (this tile's own total only),
//   flag 2 = PREFIX (inclusive prefix: all tiles up to and including this one).
//
// 8. CHAINED SCAN: tile t waits until tile t-1 has PREFIX, then publishes its
//    own PREFIX. A serial chain: tile t cannot finish before t-1, t-2, ...
//    The chain latency (~1 us per hop through L2) x 8193 tiles dominates.
//
// 9. DECOUPLED LOOK-BACK (Merrill & Garland, 2016 — CUB's DeviceScan):
//    tile t publishes its AGGREGATE immediately (it does not need anyone),
//    then walks backwards: adds AGGREGATEs of predecessors that are not done
//    yet, and stops at the first PREFIX it meets. Tiles no longer wait for
//    the whole chain, only for predecessors to have FINISHED THEIR LOCAL SCAN.
//    Then it publishes its own PREFIX.
//    (Here one thread looks back one tile at a time; CUB uses a whole warp
//    to inspect 32 predecessors per step.)
//
// Advantages:
//   - Minimum traffic (like a copy); one launch; deterministic (integer sums).
//   - 9: as fast as memcpy on modern GPUs.
// Disadvantages:
//   - Inter-block communication: needs atomics, a status array (8 B per tile)
//     and a counter reset per launch; spin-waiting threads.
//   - 8: serialized by the chain.

__device__ unsigned int g_tile_counter = 0;

constexpr unsigned long long FLAG_AGG = 1ull, FLAG_PREFIX = 2ull;

__device__ __forceinline__ void publish(unsigned long long* status, int tile, unsigned long long flag, int value)
{
    atomicExch(status + tile, (flag << 32) | static_cast<unsigned int>(value));
}

template <bool LOOKBACK>
__global__ void __launch_bounds__(BLOCK)
scan_single_pass(const int* __restrict__ in, int* __restrict__ out,
                 unsigned long long* __restrict__ status, int n)
{
    __shared__ int s_tile, s_prefix;
    if (threadIdx.x == 0) s_tile = static_cast<int>(atomicAdd(&g_tile_counter, 1u));
    __syncthreads();
    const int tile = s_tile;
    const int base = tile * TILE_COARSE;

    int x[ITEMS];
    load_items(in, base, n, x);
    const int total = tile_excl_scan(x);                 // local scan + tile aggregate

    if (threadIdx.x == 0) {
        int prefix = 0;
        if (tile > 0) {
            if (LOOKBACK) publish(status, tile, FLAG_AGG, total);     // early: no one waits for the chain
            const volatile unsigned long long* vs = status;
            int j = tile - 1;
            while (true) {
                unsigned long long w;
                do { w = vs[j]; } while ((w >> 32) == 0ull ||                 // not ready yet
                                         (!LOOKBACK && (w >> 32) != FLAG_PREFIX));
                prefix += static_cast<int>(static_cast<unsigned int>(w));
                if ((w >> 32) == FLAG_PREFIX) break;                          // everything before j is included
                --j;                                                          // only j's aggregate: keep looking
            }
        }
        publish(status, tile, FLAG_PREFIX, prefix + total);
        s_prefix = prefix;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) x[k] += s_prefix;
    store_items(out, base, n, x);
}


// ============================================================
// 10. CUB DeviceScan::ExclusiveSum
// ============================================================
// What: the library single-pass scan (decoupled look-back with warp-wide
//   look-back, striped loads + shared-memory transposes, tuned per GPU).
// Use when: always in real code, unless the scan must be fused into your own
//   kernel (then use cub::BlockScan / cub::WarpScan inside it).


// ============================================================
// HOST HELPERS
// ============================================================

static void initialize_data(std::vector<int>& x)
{
    uint32_t state = 12345u;
    for (int& v : x) { state = state * 1664525u + 1013904223u; v = static_cast<int>((state >> 8) & 3u); }   // 0..3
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

struct Result {
    std::string name;
    float       ms;
    double      bytes_per_elem;   // actual DRAM bytes per element of this method
    int         launches;
    bool        ok;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int N = (1 << 24) + 3;                         // not a multiple of any tile: tests tails

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d int32 values in 0..3, exclusive scan. GB/s counts the minimum 8 B/element.\n\n", N);

    // ---------------- Data + reference ----------------
    std::vector<int> h_in(N), h_ref(N), h_out(N);
    initialize_data(h_in);
    { long long run = 0; for (int i = 0; i < N; ++i) { h_ref[i] = static_cast<int>(run); run += h_in[i]; } }

    int *d_in = nullptr, *d_out = nullptr, *d_copy = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in,   N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out,  N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_copy, N * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), N * sizeof(int), cudaMemcpyHostToDevice));

    // Per-level buffers for the recursive grid level (tile >= 256 -> 4 levels are plenty).
    const int LEVELS = 6;
    std::vector<int*> lv_sums(LEVELS), lv_scan(LEVELS);
    const int lvl_size = (N + 255) / 256 + 1;
    for (int l = 0; l < LEVELS; ++l) {
        CUDA_CHECK(cudaMalloc(&lv_sums[l], lvl_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&lv_scan[l], lvl_size * sizeof(int)));
    }

    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, add_offsets, BLOCK, 0));
    const int G_ADD = std::max(1, numSMs * perSM);

    typedef void (*TileKernel)(const int*, int*, int*, int);
    int launches = 0;

    // Scan-then-propagate, recursive on the tile totals.
    std::function<void(TileKernel, int, const int*, int*, int, int)> stp =
        [&](TileKernel k, int tile, const int* in, int* out, int n, int level) {
            const int tiles = (n + tile - 1) / tile;
            k<<<tiles, BLOCK>>>(in, out, lv_sums[level], n);                    ++launches;
            if (tiles > 1) {
                stp(k, tile, lv_sums[level], lv_scan[level], tiles, level + 1);
                add_offsets<<<G_ADD, BLOCK>>>(out, lv_scan[level], n, tile);    ++launches;
            }
        };

    // Reduce-then-scan: tile sums -> (scan them with stp/coarsened) -> scan with offsets.
    auto rts = [&](const int* in, int* out, int n) {
        const int tiles = (n + TILE_COARSE - 1) / TILE_COARSE;
        tile_reduce<<<tiles, BLOCK>>>(in, lv_sums[0], n);                         ++launches;
        stp(tile_coarsened, TILE_COARSE, lv_sums[0], lv_scan[0], tiles, 1);
        tile_scan_with_offset<<<tiles, BLOCK>>>(in, out, lv_scan[0], n);          ++launches;
    };

    // Single pass: status array + tile counter reset every launch.
    const int tilesSP = (N + TILE_COARSE - 1) / TILE_COARSE;
    unsigned long long* d_status = nullptr;
    CUDA_CHECK(cudaMalloc(&d_status, tilesSP * sizeof(unsigned long long)));
    unsigned int* d_counter = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_counter), g_tile_counter));
    auto single_pass = [&](bool lookback) {
        CUDA_CHECK(cudaMemsetAsync(d_status, 0, tilesSP * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemsetAsync(d_counter, 0, sizeof(unsigned int)));
        if (lookback) scan_single_pass<true ><<<tilesSP, BLOCK>>>(d_in, d_out, d_status, N);
        else          scan_single_pass<false><<<tilesSP, BLOCK>>>(d_in, d_out, d_status, N);
        ++launches;
    };

    // CUB temp storage.
    void* d_cub = nullptr; size_t cub_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub, cub_bytes, d_in, d_out, N));
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    struct Strategy { const char* name; double bpe; std::function<void()> run; };
    std::vector<Strategy> strategies = {
        {"1. One thread, sequential",              8,  [&]() { scan_sequential<<<1, 1>>>(d_in, d_out, N); ++launches; }},
        {"2. Hillis-Steele (smem, 1/thread)",     16, [&]() { stp(tile_hillis_steele, BLOCK, d_in, d_out, N, 0); }},
        {"3. Blelloch (bank conflicts)",          16, [&]() { stp(tile_blelloch<false>, 2 * BLOCK, d_in, d_out, N, 0); }},
        {"4. Blelloch + conflict-free padding",   16, [&]() { stp(tile_blelloch<true>, 2 * BLOCK, d_in, d_out, N, 0); }},
        {"5. Warp-shuffle block scan (1/thread)", 16, [&]() { stp(tile_warp_shuffle, BLOCK, d_in, d_out, N, 0); }},
        {"6. Coarsened 8/thread + shuffles",      16, [&]() { stp(tile_coarsened, TILE_COARSE, d_in, d_out, N, 0); }},
        {"7. Reduce-then-scan",                   12, [&]() { rts(d_in, d_out, N); }},
        {"8. Single pass, chained",                8, [&]() { single_pass(false); }},
        {"9. Single pass, decoupled look-back",    8, [&]() { single_pass(true); }},
        {"10. CUB DeviceScan::ExclusiveSum",       8, [&]() { CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub, cub_bytes, d_in, d_out, N)); ++launches; }},
    };

    std::vector<Result> results;
    results.push_back({"0. Bandwidth reference (memcpy D2D)",
                       benchmark([&]() { CUDA_CHECK(cudaMemcpyAsync(d_copy, d_in, N * sizeof(int), cudaMemcpyDeviceToDevice)); }),
                       8, 1, true});

    for (const Strategy& st : strategies) {
        CUDA_CHECK(cudaMemset(d_out, 0xFF, N * sizeof(int)));       // poison: -1 everywhere
        launches = 0;
        st.run();
        CUDA_KERNEL_CHECK();
        const int nl = launches;
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(int), cudaMemcpyDeviceToHost));
        long long bad = 0; int first_bad = -1;
        for (int i = 0; i < N; ++i) if (h_out[i] != h_ref[i]) { if (first_bad < 0) first_bad = i; ++bad; }
        if (bad) std::printf("  %s: %lld wrong values, first at %d (got %d, expected %d)\n",
                             st.name, bad, first_bad, h_out[first_bad], h_ref[first_bad]);
        results.push_back({st.name, benchmark(st.run), st.bpe, nl, bad == 0});
    }

    // ---------------- Results table ----------------
    float copy_ms = results[0].ms;
    std::printf("%-40s %10s %9s %7s %9s %8s %9s  %s\n",
                "Strategy", "ms", "GB/s*", "%peak", "vs copy", "B/elem", "launches", "check");
    std::printf("%s\n", std::string(108, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = 8.0 * N / (r.ms * 1e-3) / 1e9;
        const double pct = peakGBs > 0.0 ? 100.0 * gbs / peakGBs : 0.0;
        std::printf("%-40s %10.4f %9.1f %6.1f%% %8.2fx %8.0f %9d  %s\n",
                    r.name.c_str(), r.ms, gbs, pct, copy_ms / r.ms, r.bytes_per_elem, r.launches, r.ok ? "OK" : "FAIL");
        all_ok = all_ok && r.ok;
    }
    std::printf("\n* GB/s = 8 B/element / time (the minimum traffic of a scan). 'vs copy' = memcpy time / scan time.\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_copy));
    CUDA_CHECK(cudaFree(d_status)); CUDA_CHECK(cudaFree(d_cub));
    for (int l = 0; l < LEVELS; ++l) { CUDA_CHECK(cudaFree(lv_sums[l])); CUDA_CHECK(cudaFree(lv_scan[l])); }
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — PREFIX SUM
// ============================================================================
//
//  #  | Strategy                 | Block algorithm            | Grid level              | Work      | Barriers/tile | B/elem | Launches
//  ---+--------------------------+----------------------------+-------------------------+-----------+---------------+--------+---------
//  1  | one thread               | sequential                 | —                       | N         | 0             | 8      | 1
//  2  | Hillis-Steele            | log B steps, double buffer | scan-then-propagate     | N log B   | 8             | 16     | ~7
//  3  | Blelloch                 | up-sweep + down-sweep      | scan-then-propagate     | ~2N       | 18            | 16     | ~5
//  4  | Blelloch + padding       | same, no bank conflicts    | scan-then-propagate     | ~2N       | 18            | 16     | ~5
//  5  | warp shuffle             | shfl_up + warp totals      | scan-then-propagate     | N log 32  | 3             | 16     | ~7
//  6  | coarsened 8/thread       | registers + shuffle scan   | scan-then-propagate     | ~N        | 3             | 16     | ~5
//  7  | reduce-then-scan         | as 6                       | sums first, write once  | ~2N       | 3             | 12     | ~5
//  8  | chained single pass      | as 6                       | wait for tile t-1       | ~N        | 3             | 8      | 1
//  9  | decoupled look-back      | as 6                       | look back over aggregates | ~N      | 3             | 8      | 1
//  10 | CUB                      | tuned (striped + transpose)| decoupled look-back     | ~N        | —             | 8      | 1-2
//
//  THE LESSONS (what Scan adds):
//    1. A scan is a COPY with a carried sum: the target is memcpy speed.
//    2. Inside a block: sequential in registers (coarsening) + warp shuffles.
//       Work efficiency matters less than barriers and tile size.
//    3. Across blocks: the carry is the problem. Count the memory passes:
//       write-twice (16) > read-twice (12) > single pass (8).
//    4. Single-pass scans need inter-block communication: dynamic tile ids
//       (no deadlock), {flag, value} in ONE atomic word, and look-back so
//       tiles do not wait for the whole chain.
//    5. Integer scans are exact and deterministic in every strategy.
// ============================================================================
