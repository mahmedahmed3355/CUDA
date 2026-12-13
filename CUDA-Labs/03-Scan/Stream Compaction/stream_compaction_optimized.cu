// ============================================================================
//  STREAM COMPACTION — OPTIMIZATION STRATEGIES (Scan pattern)
// ============================================================================
//  Keep the elements that pass a predicate, packed, IN THEIR ORIGINAL ORDER:
//      in  = [0.9, 0.1, 0.8, 0.3, 0.95]     pred: x > 0.75
//      out = [0.9, 0.8, 0.95]              count = 3
//  The position of a kept element = number of kept elements BEFORE it
//  = exclusive prefix sum of the 0/1 flags.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo stream_compaction_optimized.cu -o compact
//  Run:     ./compact
//
//  Where it is used: filtering (database WHERE), torch.nonzero / masked_select,
//  removing dead particles / finished sequences, building work queues (BFS
//  frontiers), sparse construction, partitioning for quicksort / radix sort,
//  dropping padding tokens before a kernel.
//
//  What is NEW compared with Prefix Sum:
//
//    1. ORDER IS THE WHOLE POINT. Atomics compact fast but in RANDOM order
//       (Count/Any/All file, strategies 5a/5b). A scan gives each kept element
//       a slot that preserves the input order — deterministic output.
//
//    2. THE FLAGS NEVER NEED TO EXIST IN MEMORY. A naive pipeline writes a
//       flag array, scans it, then scatters (24 B/element of extra traffic).
//       The good versions compute the predicate in registers, count with
//       __ballot_sync + __popc, and only the per-tile COUNTS are scanned.
//
//    3. RANKING INSIDE A WARP WITH BITS:
//         mask = __ballot_sync(FULL, pred)          who is kept in this warp
//         rank = __popc(mask & ((1u << lane) - 1))  kept lanes BEFORE me
//       An exclusive scan of 32 booleans in 2 instructions.
//
//    4. SCATTERED WRITES. Kept elements land at irregular addresses. Staging
//       them in shared memory and writing the tile's output range in one
//       coalesced sweep fixes that (strategy 7).
//
//    5. SELECTIVITY MATTERS. Atomic methods get slower as MORE elements are
//       kept; scan methods cost about the same at 1% and 99% (strategy 10).
//
//  Strategy list:
//   BASIC
//     1. One thread, sequential                         (ordered)
//     2. atomicAdd per kept element                     (UNORDERED)
//     3. Warp-aggregated atomics                        (UNORDERED)
//     4. Three kernels: flags -> scan (CUB) -> scatter  (ordered, flags in memory)
//   ADVANCED
//     5. Reduce-then-scan: tile counts (ballot) -> scan counts -> ranked scatter
//     6. Single pass: decoupled look-back on tile counts + ballot ranking
//     7. Single pass + shared-memory staging (coalesced writes)
//     8. CUB DeviceSelect::If
//   COMBINED
//     9. Stable PARTITION: kept AND rejected, both ordered, from ONE scan
//    10. Selectivity sweep: 1%, 50%, 99% kept — atomics vs scan vs CUB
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
constexpr int ITEMS = 8;                          // elements per thread in tiled kernels
constexpr int TILE  = BLOCK * ITEMS;              // 2048 elements per tile
constexpr unsigned FULL_MASK = 0xffffffffu;

// int indices: valid for N well below 2^31.

// The predicate (also used by CUB).
struct Above {
    float t;
    __host__ __device__ bool operator()(const float& x) const { return x > t; }
};


// ============================================================
// SHARED HELPERS
// ============================================================

// Rank of this thread's element among the kept elements of ONE striped step
// of a tile (256 consecutive elements: element k*BLOCK + tid).
//   mask  : which lanes of my warp keep their element      (ballot)
//   before: kept elements in the warps before mine          (shared counts)
//   rank  : kept lanes before me in my warp                 (popc of lower bits)
// Returns the position of my element among the kept elements of the tile so
// far (valid whether or not MY element is kept: for partition), and adds the
// step's total to 'running'. Must be called by ALL threads of the block.
__device__ __forceinline__ int rank_step(bool keep, int& running, int* s_wc)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned mask = __ballot_sync(FULL_MASK, keep);
    if (lane == 0) s_wc[warp] = __popc(mask);
    __syncthreads();
    int before = 0, total = 0;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) { const int c = s_wc[w]; before += (w < warp) ? c : 0; total += c; }
    const int pos = running + before + __popc(mask & ((1u << lane) - 1u));
    running += total;
    __syncthreads();                                 // s_wc is rewritten by the next step
    return pos;
}

// Number of kept elements in this tile (block-wide), every thread gets it.
__device__ __forceinline__ int tile_count(const bool (&keep)[ITEMS], int* s_wc)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int c = 0;
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) c += __popc(__ballot_sync(FULL_MASK, keep[k]));   // per warp
    if (lane == 0) s_wc[warp] = c;
    __syncthreads();
    int total = 0;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) total += s_wc[w];
    __syncthreads();
    return total;
}

// Striped tile load: thread t holds elements base + k*BLOCK + t (coalesced).
__device__ __forceinline__ void load_striped(const float* __restrict__ in, int base, int n, float thr,
                                             float (&v)[ITEMS], bool (&keep)[ITEMS])
{
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const int g = base + k * BLOCK + threadIdx.x;
        v[k]    = (g < n) ? in[g] : 0.0f;
        keep[k] = (g < n) && (v[k] > thr);
    }
}


// ============================================================
// 1. ONE THREAD, SEQUENTIAL
// ============================================================
// How it works: <<<1,1>>>: if (pred) out[count++] = x.
// Advantages:
//   - The definition of the correct (ordered) result.
// Disadvantages:
//   - One thread. Only useful as a reference.

__global__ void compact_sequential(const float* __restrict__ in, float* __restrict__ out,
                                   int* __restrict__ count, int n, float thr)
{
    int c = 0;
    for (int i = 0; i < n; ++i) if (in[i] > thr) out[c++] = in[i];
    *count = c;
}


// ============================================================
// 2. atomicAdd PER KEPT ELEMENT (UNORDERED)
// ============================================================
// How it works: one thread per element; if kept: slot = atomicAdd(count, 1);
//   out[slot] = x.
// Advantages:
//   - Trivial; one kernel; one read of the input.
// Disadvantages:
//   - ORDER IS RANDOM (and different on every run).
//   - One atomic per kept element on ONE address: gets slower as selectivity
//     grows (unless nvcc aggregates it automatically).

__global__ void compact_atomic(const float* __restrict__ in, float* __restrict__ out,
                               int* __restrict__ count, int n, float thr)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = in[i];
        if (x > thr) out[atomicAdd(count, 1)] = x;
    }
}


// ============================================================
// 3. WARP-AGGREGATED ATOMICS (UNORDERED)
// ============================================================
// How it works: per warp step: mask = ballot(pred); the lowest kept lane does
//   ONE atomicAdd(count, popc(mask)) for the whole warp, broadcasts the base,
//   and every kept lane writes at base + popc(mask & lower_lanes).
// Advantages:
//   - Up to 32x fewer atomics; a warp's kept elements are contiguous and in
//     order INSIDE the warp (partly coalesced writes).
// Disadvantages:
//   - Warps still reserve their ranges in random order -> global order is
//     NOT preserved, output differs run to run.

__global__ void __launch_bounds__(BLOCK)
compact_warp_aggregated(const float* __restrict__ in, float* __restrict__ out,
                        int* __restrict__ count, int n, float thr)
{
    const int lane   = threadIdx.x & 31;
    const int warpId = (blockIdx.x * BLOCK + threadIdx.x) >> 5;
    const int warps  = (BLOCK * gridDim.x) >> 5;
    for (int base = warpId * 32; base < n; base += warps * 32) {      // warp-uniform loop
        const int   i    = base + lane;
        const float x    = (i < n) ? in[i] : 0.0f;
        const bool  keep = (i < n) && (x > thr);
        const unsigned mask = __ballot_sync(FULL_MASK, keep);
        if (mask == 0) continue;
        const int leader = __ffs(mask) - 1;
        int slot = 0;
        if (lane == leader) slot = atomicAdd(count, __popc(mask));
        slot = __shfl_sync(FULL_MASK, slot, leader);
        if (keep) out[slot + __popc(mask & ((1u << lane) - 1u))] = x;
    }
}


// ============================================================
// 4. THREE KERNELS: flags -> scan (CUB) -> scatter   (ordered)
// ============================================================
// How it works: kernel 1 writes flag[i] = pred(x[i]) as int; CUB exclusive
//   sum turns flags into offsets; kernel 3 writes out[offset[i]] = x[i] for
//   kept i, and the last thread writes the count = offset + flag.
// Memory: flags write 4, scan read 4 + write 4, scatter reads x + flag +
//   offset (12) -> ~24 B/element + the output, instead of 4 + output.
// Advantages:
//   - ORDERED; each step simple; exactly what you get by composing library
//     calls (compute mask, cumsum, scatter).
// Disadvantages:
//   - Two N-sized int temporaries and ~6x the minimum traffic; 3 launches.

__global__ void __launch_bounds__(BLOCK)
make_flags(const float* __restrict__ in, int* __restrict__ flags, int n, float thr)
{
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += BLOCK * gridDim.x)
        flags[i] = in[i] > thr ? 1 : 0;
}

__global__ void __launch_bounds__(BLOCK)
scatter_flags(const float* __restrict__ in, const int* __restrict__ flags, const int* __restrict__ offsets,
              float* __restrict__ out, int* __restrict__ count, int n)
{
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += BLOCK * gridDim.x) {
        if (flags[i]) out[offsets[i]] = in[i];
        if (i == n - 1) *count = offsets[i] + flags[i];
    }
}


// ============================================================
// 5. REDUCE-THEN-SCAN: tile counts -> scan counts -> ranked scatter
// ============================================================
// How it works:
//   (A) tile_counts: every tile counts its kept elements with ballot + popc
//       (no flag array) -> counts[tile].
//   (B) CUB inclusive sum of the (few thousand) tile counts.
//   (C) compact_tiles: every tile recomputes the predicate, ranks its kept
//       elements with rank_step() (ballot ranking per striped step) and writes
//       out[tile_offset + rank]. The last tile writes the total count.
// Memory: read x twice (8 B/element) + output; no N-sized temporaries.
// Advantages:
//   - Ordered; deterministic; no inter-block communication; flags only in
//     registers.
// Disadvantages:
//   - The input is read twice; writes are scattered (each kept element is a
//     separate 4-byte store, only partly coalesced).

__global__ void __launch_bounds__(BLOCK)
tile_counts_kernel(const float* __restrict__ in, int* __restrict__ counts, int n, float thr)
{
    __shared__ int s_wc[WARPS];
    float v[ITEMS]; bool keep[ITEMS];
    load_striped(in, blockIdx.x * TILE, n, thr, v, keep);
    const int c = tile_count(keep, s_wc);
    if (threadIdx.x == 0) counts[blockIdx.x] = c;
}

__global__ void __launch_bounds__(BLOCK)
compact_tiles(const float* __restrict__ in, const int* __restrict__ incl_counts, float* __restrict__ out,
              int* __restrict__ count, int n, float thr)
{
    __shared__ int s_wc[WARPS];
    const int tile   = blockIdx.x;
    const int offset = (tile > 0) ? incl_counts[tile - 1] : 0;
    float v[ITEMS]; bool keep[ITEMS];
    load_striped(in, tile * TILE, n, thr, v, keep);
    int running = 0;
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const int pos = rank_step(keep[k], running, s_wc);
        if (keep[k]) out[offset + pos] = v[k];
    }
    if (tile == static_cast<int>(gridDim.x) - 1 && threadIdx.x == 0) *count = incl_counts[tile];
}


// ============================================================
// 6 / 7 / 9. SINGLE PASS: DECOUPLED LOOK-BACK ON TILE COUNTS
// ============================================================
// How it works: dynamic tile id; load the tile into registers and evaluate
//   the predicate; count the kept elements (ballot + popc); look back over the
//   counts of earlier tiles exactly like the Prefix Sum file ({flag, count}
//   packed in ONE 64-bit word: counts fit in 32 bits); then rank and write.
//   Template flag MODE:
//     0 = direct writes          (strategy 6)
//     1 = shared-memory staging  (strategy 7): kept values are first placed
//         at their tile-local rank in shared memory, then the block writes
//         its contiguous output range [prefix, prefix + count) in one
//         coalesced sweep.
//     2 = stable partition       (strategy 9): kept -> out_kept[prefix + rank]
//         rejected -> out_rej[g - (prefix + rank)] — the number of REJECTED
//         elements before g is g minus the number of KEPT elements before g,
//         so ONE scan places both streams.
// Memory: one read (4 B/element) + output: the minimum.
// Advantages:
//   - Ordered, deterministic, single pass, no temporaries beyond 8 B per tile.
// Disadvantages:
//   - Inter-block communication (status array, counter reset per launch).
//   - Mode 0: scattered stores. Mode 1: 8 KB of shared memory + 1 barrier.

constexpr unsigned long long FLAG_AGG = 1ull, FLAG_PREFIX = 2ull;
__device__ unsigned int g_tile_counter = 0;

__device__ __forceinline__ void publish(unsigned long long* status, int tile, unsigned long long flag, int value)
{
    atomicExch(status + tile, (flag << 32) | static_cast<unsigned int>(value));
}

// Returns the number of kept elements in all tiles BEFORE 'tile' (thread 0
// does the look-back; the result is broadcast through shared memory).
__device__ __forceinline__ int lookback_prefix(unsigned long long* status, int tile, int total, int* s_prefix)
{
    if (threadIdx.x == 0) {
        int prefix = 0;
        if (tile > 0) {
            publish(status, tile, FLAG_AGG, total);
            const volatile unsigned long long* vs = status;
            int j = tile - 1;
            while (true) {
                unsigned long long w;
                do { w = vs[j]; } while ((w >> 32) == 0ull);
                prefix += static_cast<int>(static_cast<unsigned int>(w));
                if ((w >> 32) == FLAG_PREFIX) break;
                --j;
            }
        }
        publish(status, tile, FLAG_PREFIX, prefix + total);
        *s_prefix = prefix;
    }
    __syncthreads();
    return *s_prefix;
}

template <int MODE>
__global__ void __launch_bounds__(BLOCK)
compact_single_pass(const float* __restrict__ in, float* __restrict__ out, float* __restrict__ out_rej,
                    int* __restrict__ count, unsigned long long* __restrict__ status, int n, float thr)
{
    __shared__ int s_wc[WARPS];
    __shared__ int s_tile, s_prefix;
    __shared__ float stage[MODE == 1 ? TILE : 1];

    if (threadIdx.x == 0) s_tile = static_cast<int>(atomicAdd(&g_tile_counter, 1u));
    __syncthreads();
    const int tile = s_tile, base = tile * TILE;
    const int num_tiles = gridDim.x;

    float v[ITEMS]; bool keep[ITEMS];
    load_striped(in, base, n, thr, v, keep);
    const int total  = tile_count(keep, s_wc);
    const int prefix = lookback_prefix(status, tile, total, &s_prefix);

    int running = 0;
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const int pos = rank_step(keep[k], running, s_wc);
        if (MODE == 0) {
            if (keep[k]) out[prefix + pos] = v[k];
        } else if (MODE == 1) {
            if (keep[k]) stage[pos] = v[k];                        // tile-local position
        } else {
            const int g = base + k * BLOCK + threadIdx.x;
            if (keep[k])     out[prefix + pos] = v[k];
            else if (g < n)  out_rej[g - (prefix + pos)] = v[k];  // rejected before g = g - kept before g
        }
    }
    if (MODE == 1) {
        __syncthreads();
        for (int j = threadIdx.x; j < total; j += BLOCK) out[prefix + j] = stage[j];   // coalesced
    }
    if (tile == num_tiles - 1 && threadIdx.x == 0) *count = prefix + total;
}


// ============================================================
// 8. CUB DeviceSelect::If
// ============================================================
// How it works: cub::DeviceSelect::If(temp, bytes, in, out, d_num_selected,
//   n, predicate) — single pass, decoupled look-back, tuned.
// Advantages:
//   - One call, ordered, the reference. (DeviceSelect::Flagged takes a flag
//     array; DevicePartition::If does strategy 9.)
// Disadvantages:
//   - Cannot be fused with what produces the input or uses the output.


// ============================================================
// 10. SELECTIVITY SWEEP — see the host code
// ============================================================
// Strategies 3 (atomics), 7 (single pass, staged) and 8 (CUB) at 1%, 50% and
// 99% kept. Expect: atomics fastest at 1% (few atomics, few writes), slower at
// 99%; the scan methods nearly flat (their cost is the read + the write).


// ============================================================
// HOST HELPERS
// ============================================================

static void fill_uniform(std::vector<float>& x, uint32_t seed)
{
    uint32_t state = seed;
    for (float& v : x) { state = state * 1664525u + 1013904223u; v = (state >> 8) * (1.0f / 16777216.0f); }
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

template <typename Kernel>
static int occupancy_grid(Kernel kernel, int numSMs)
{
    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, kernel, BLOCK, 0));
    return std::max(1, numSMs * perSM);
}

struct Result {
    std::string name;
    float       ms;
    double      bytes;          // actual DRAM bytes of this method
    int         launches;
    std::string order;          // "ordered" / "random"
    bool        ok;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int   N   = (1 << 24) + 3;
    const float THR = 0.75f;                                    // ~25% kept

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    // ---------------- Data ----------------
    std::vector<float> h_x(N);
    fill_uniform(h_x, 12345u);

    auto cpu_ref = [&](float thr, std::vector<float>& kept, std::vector<float>& rej) {
        kept.clear(); rej.clear();
        for (int i = 0; i < N; ++i) (h_x[i] > thr ? kept : rej).push_back(h_x[i]);
    };
    std::vector<float> ref_kept, ref_rej;
    cpu_ref(THR, ref_kept, ref_rej);
    const int K = static_cast<int>(ref_kept.size());

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d floats in [0, 1), keep x > %.2f -> %d kept (%.1f%%)\n\n", N, THR, K, 100.0 * K / N);

    float *d_x = nullptr, *d_out = nullptr, *d_rej = nullptr;
    int *d_count = nullptr, *d_flags = nullptr, *d_offsets = nullptr, *d_tcounts = nullptr, *d_tincl = nullptr;
    unsigned long long* d_status = nullptr;
    const int tiles = (N + TILE - 1) / TILE;
    CUDA_CHECK(cudaMalloc(&d_x,   N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rej, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_flags,   N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_offsets, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tcounts, tiles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tincl,   tiles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_status,  tiles * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    unsigned* d_counter = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_counter), g_tile_counter));

    const int G_EW  = occupancy_grid(make_flags, numSMs);
    const int G_WA  = occupancy_grid(compact_warp_aggregated, numSMs);

    // CUB temp storage: one buffer big enough for every CUB call below.
    size_t b1 = 0, b2 = 0, b3 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b1, d_flags, d_offsets, N));
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, b2, d_tcounts, d_tincl, tiles));
    CUDA_CHECK(cub::DeviceSelect::If(nullptr, b3, d_x, d_out, d_count, N, Above{THR}));
    const size_t cub_bytes = std::max({b1, b2, b3});
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));
    int launches = 0;

    // ---------------- Launchers (threshold as a parameter) ----------------
    auto run_seq = [&](float thr) { compact_sequential<<<1, 1>>>(d_x, d_out, d_count, N, thr); ++launches; };
    auto run_atomic = [&](float thr) {
        CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(int)));
        compact_atomic<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(d_x, d_out, d_count, N, thr); ++launches; };
    auto run_warpagg = [&](float thr) {
        CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(int)));
        compact_warp_aggregated<<<G_WA, BLOCK>>>(d_x, d_out, d_count, N, thr); ++launches; };
    auto run_three = [&](float thr) {
        make_flags<<<G_EW, BLOCK>>>(d_x, d_flags, N, thr);                                   ++launches;
        size_t b = cub_bytes;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub, b, d_flags, d_offsets, N));          ++launches;
        scatter_flags<<<G_EW, BLOCK>>>(d_x, d_flags, d_offsets, d_out, d_count, N);         ++launches; };
    auto run_rts = [&](float thr) {
        tile_counts_kernel<<<tiles, BLOCK>>>(d_x, d_tcounts, N, thr);                          ++launches;
        size_t b = cub_bytes;
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(d_cub, b, d_tcounts, d_tincl, tiles));      ++launches;
        compact_tiles<<<tiles, BLOCK>>>(d_x, d_tincl, d_out, d_count, N, thr);                ++launches; };
    auto run_sp = [&](int mode, float thr) {
        CUDA_CHECK(cudaMemsetAsync(d_status, 0, tiles * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemsetAsync(d_counter, 0, sizeof(unsigned)));
        if (mode == 0) compact_single_pass<0><<<tiles, BLOCK>>>(d_x, d_out, d_rej, d_count, d_status, N, thr);
        if (mode == 1) compact_single_pass<1><<<tiles, BLOCK>>>(d_x, d_out, d_rej, d_count, d_status, N, thr);
        if (mode == 2) compact_single_pass<2><<<tiles, BLOCK>>>(d_x, d_out, d_rej, d_count, d_status, N, thr);
        ++launches; };
    auto run_cub = [&](float thr) {
        size_t b = cub_bytes;
        CUDA_CHECK(cub::DeviceSelect::If(d_cub, b, d_x, d_out, d_count, N, Above{thr})); ++launches; };

    // ---------------- Validation ----------------
    std::vector<float> h_out(N), h_rej(N);
    // ordered: exact sequence; unordered: same multiset (sorted).
    auto validate = [&](bool ordered, const std::vector<float>& kept) {
        int c = 0;
        CUDA_CHECK(cudaMemcpy(&c, d_count, sizeof(int), cudaMemcpyDeviceToHost));
        if (c != static_cast<int>(kept.size())) return false;
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, c * sizeof(float), cudaMemcpyDeviceToHost));
        if (ordered) return std::memcmp(h_out.data(), kept.data(), c * sizeof(float)) == 0;
        std::vector<float> a(h_out.begin(), h_out.begin() + c), b(kept);
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        return a == b;
    };
    auto is_ordered = [&](const std::vector<float>& kept) {
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, kept.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return std::memcmp(h_out.data(), kept.data(), kept.size() * sizeof(float)) == 0;
    };

    std::vector<Result> results;
    const double minBytes = 4.0 * N + 4.0 * K;                   // read x + write kept

    auto add = [&](const char* name, bool expect_ordered, double bytes, const std::function<void()>& run) {
        CUDA_CHECK(cudaMemset(d_out, 0xFF, N * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_count, 0xFF, sizeof(int)));
        launches = 0;
        run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        const int nl = launches;
        const bool ok = validate(expect_ordered, ref_kept);
        const std::string order = is_ordered(ref_kept) ? "ordered" : "random";
        results.push_back({name, benchmark(run), bytes, nl, order, ok});
    };

    add("1. One thread, sequential",              true,  minBytes,           [&]() { run_seq(THR); });
    add("2. atomicAdd per kept element",          false, minBytes,           [&]() { run_atomic(THR); });
    add("3. Warp-aggregated atomics",             false, minBytes,           [&]() { run_warpagg(THR); });
    add("4. Three kernels: flags|scan|scatter",   true,  28.0 * N + 4.0 * K, [&]() { run_three(THR); });
    add("5. Reduce-then-scan (ballot ranking)",   true,  8.0 * N + 4.0 * K,  [&]() { run_rts(THR); });
    add("6. Single pass, look-back",              true,  minBytes,           [&]() { run_sp(0, THR); });
    add("7. Single pass + smem staging",          true,  minBytes,           [&]() { run_sp(1, THR); });
    add("8. CUB DeviceSelect::If",                true,  minBytes,           [&]() { run_cub(THR); });

    // ---------------- 9. Stable partition (kept + rejected from one scan) ----------------
    {
        CUDA_CHECK(cudaMemset(d_out, 0xFF, N * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_rej, 0xFF, N * sizeof(float)));
        launches = 0;
        run_sp(2, THR);
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool okK = validate(true, ref_kept);
        CUDA_CHECK(cudaMemcpy(h_rej.data(), d_rej, ref_rej.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const bool okR = std::memcmp(h_rej.data(), ref_rej.data(), ref_rej.size() * sizeof(float)) == 0;
        results.push_back({"9. Stable partition (kept + rejected)", benchmark([&]() { run_sp(2, THR); }),
                           8.0 * N, 1, "ordered", okK && okR});
    }

    // ---------------- Results table ----------------
    std::printf("%-42s %10s %9s %7s %9s %10s  %s\n", "Strategy", "ms", "GB/s*", "%peak", "launches", "order", "check");
    std::printf("%s\n", std::string(102, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        const double pct = peakGBs > 0.0 ? 100.0 * gbs / peakGBs : 0.0;
        std::printf("%-42s %10.4f %9.1f %6.1f%% %9d %10s  %s\n",
                    r.name.c_str(), r.ms, gbs, pct, r.launches, r.order.c_str(), r.ok ? "OK" : "FAIL");
        all_ok = all_ok && r.ok;
    }
    std::printf("* GB/s = this method's real traffic / time (minimum = read N + write the kept ones).\n\n");

    // ---------------- 10. Selectivity sweep ----------------
    std::printf("10. Selectivity sweep (ms)\n");
    std::printf("%-10s %10s | %12s %12s %12s\n", "kept", "count", "3. atomics", "7. 1-pass", "8. CUB");
    std::printf("%s\n", std::string(64, '-').c_str());
    const float sweep_thr[3] = {0.99f, 0.50f, 0.01f};             // ~1%, ~50%, ~99% kept
    for (float thr : sweep_thr) {
        std::vector<float> kept, rej;
        cpu_ref(thr, kept, rej);
        run_warpagg(thr); CUDA_KERNEL_CHECK();
        bool ok = validate(false, kept);
        const float t3 = benchmark([&]() { run_warpagg(thr); });
        run_sp(1, thr); CUDA_KERNEL_CHECK();
        ok = ok && validate(true, kept);
        const float t7 = benchmark([&]() { run_sp(1, thr); });
        run_cub(thr); CUDA_KERNEL_CHECK();
        ok = ok && validate(true, kept);
        const float t8 = benchmark([&]() { run_cub(thr); });
        std::printf("%8.1f%% %10zu | %12.4f %12.4f %12.4f  %s\n",
                    100.0 * kept.size() / N, kept.size(), t3, t7, t8, ok ? "OK" : "FAIL");
        all_ok = all_ok && ok;
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_rej));
    CUDA_CHECK(cudaFree(d_count)); CUDA_CHECK(cudaFree(d_flags)); CUDA_CHECK(cudaFree(d_offsets));
    CUDA_CHECK(cudaFree(d_tcounts)); CUDA_CHECK(cudaFree(d_tincl)); CUDA_CHECK(cudaFree(d_status));
    CUDA_CHECK(cudaFree(d_cub));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — STREAM COMPACTION
// ============================================================================
//
//  #  | Strategy                  | How it works                                  | Order   | DRAM traffic        | Launch | Use when
//  ---+---------------------------+-----------------------------------------------+---------+---------------------+--------+-------------------------------
//  1  | sequential                | out[count++] = x                              | ordered | min                 | 1      | reference only
//  2  | atomic per element        | slot = atomicAdd(count, 1)                    | RANDOM  | min                 | 1      | order irrelevant, few kept
//  3  | warp-aggregated atomics   | ballot, 1 atomic per warp, popc rank          | RANDOM  | min                 | 1      | order irrelevant (queues)
//  4  | flags | scan | scatter    | flag array, CUB scan, scatter                 | ordered | ~28 B/elem + output | 3      | never in hot paths
//  5  | reduce-then-scan          | tile counts (ballot), scan, ranked scatter    | ordered | 8 B/elem + output   | 3      | no inter-block sync wanted
//  6  | single pass, look-back    | packed {flag,count}, ballot ranking           | ordered | min                 | 1      | ordered, minimum traffic
//  7  | 6 + smem staging          | kept values staged, coalesced tile write      | ordered | min (coalesced)     | 1      | DEFAULT hand-written
//  8  | CUB DeviceSelect::If      | library                                       | ordered | min                 | 1      | real code
//  9  | stable partition          | rejected slot = g - kept_before(g)            | ordered | 8 B/elem            | 1      | partition, quicksort, radix
//  10 | selectivity sweep         | 1% / 50% / 99% kept                           | —       | —                   | —      | choosing atomics vs scan
//
//  THE LESSONS (what compaction adds to Scan):
//    1. Position of a kept element = exclusive scan of the 0/1 flags: ORDER.
//    2. Never materialize the flags: predicate in registers, ballot + popc
//       count and rank them; only per-tile counts are scanned.
//    3. Inside a warp, a scan of booleans = __popc(mask & lower_lane_bits).
//    4. Scattered writes -> stage the tile's kept values in shared memory and
//       write one contiguous range.
//    5. One scan of "kept before me" also places the REJECTED elements
//       (g - kept_before): partition for free.
//    6. Atomics are fine (and fast at low selectivity) only when order does
//       not matter.
// ============================================================================
