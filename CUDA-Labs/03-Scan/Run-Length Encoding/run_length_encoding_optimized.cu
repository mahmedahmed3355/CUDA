// ============================================================================
//  RUN-LENGTH ENCODING (RLE) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Input : in[0..N)                       e.g. 5 5 5 2 2 7 7 7 7 5
//  Output: values[0..R)  = 5 2 7 5        (one value per run)
//          lengths[0..R) = 3 2 4 1        (run lengths)
//          num_runs      = R = 4
//
//  The scan view:
//    head[i]  = (i == 0) || in[i] != in[i-1]       (a run STARTS at i)
//    run(i)   = exclusive_scan(head)[i]            (index of the run that starts at i)
//    values[run(i)] = in[i]                        (compaction of the run starts)
//    lengths[r]     = start[r+1] - start[r]        (start[R] = N)
//  So RLE = STREAM COMPACTION of the head positions + a length computation.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo run_length_encoding_optimized.cu -o rle
//  Run:     ./rle
//
//  Where it is used: compression (images, bitmaps, columnar databases — Parquet /
//  Arrow RLE), GROUP BY on sorted keys (unique keys + counts = ReduceByKey
//  with +1), counting duplicates after a sort (histogram of a sorted array),
//  segment detection (the CSR file used the same "segment starts" idea),
//  run-based image processing (connected components on scanlines).
//
//  What is NEW:
//
//    1. THE NEIGHBOR DEPENDENCY. head[i] needs in[i-1]: the first element of a
//       tile needs the LAST element of the previous tile (one extra 4-byte
//       read per tile, a "halo").
//
//    2. THE LENGTH NEEDS THE NEXT START. lengths[r] = start[r+1] - start[r],
//       and start[r+1] may be in another tile. The classic fix is a second
//       kernel over the starts array. The fused fix: scan a PAIR
//         (count of heads, position of the LAST head)  with
//         (c1, p1) + (c2, p2) = (c1 + c2, max(p1, p2))     identity (0, -1)
//       Then every head at position g knows the start of the PREVIOUS run
//       (the exclusive "last head" before it) and writes
//         lengths[r - 1] = g - previous_head
//       directly. The final run is closed by the thread holding element N-1.
//       ONE pass, no starts array, no second kernel.
//
//    3. THE OUTPUT SIZE DEPENDS ON THE DATA: average run length 1 -> R = N
//       (output is 2x the input!), long runs -> R << N (output is tiny).
//
//    4. DECODING is the inverse: offsets = exclusive_scan(lengths), then every
//       output finds its run (Variable-Length Output file: output-centric
//       binary search, or scatter run ids + max-scan).
//
//  Strategy list:
//   BASIC
//     1. One thread, sequential
//     2. Head flags | CUB scan | scatter starts | lengths kernel (4 launches, 2 temp arrays)
//     3. Reduce-then-scan: tile (count, last head) | CUB scan of tiles | fused tile kernel
//   ADVANCED
//     4. Single-pass decoupled look-back, writes starts | lengths kernel (2 launches)
//     5. Single-pass look-back, FUSED (count, last head) operator: values + lengths (1 launch)
//     6. + thread coarsening: 7 items/thread (odd stride -> no bank conflicts) vs 8 (conflicts)
//     7. CUB DeviceRunLengthEncode::Encode
//   COMBINED
//     8. Encode + decode round trip: (a) binary-search decode, (b) scatter run ids + max-scan
//     9. Run-length sweep: average run 1 / 8 / 512 (output size from 2N to N/256)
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
constexpr unsigned FULL_MASK = 0xffffffffu;


// ============================================================
// THE PAIR OPERATOR: (count of heads, position of the last head)
// ============================================================
// Associative (sum and max are both associative) AND commutative here, which
// makes the warp-wide look-back simple (lanes can be combined in any order).

struct CP {
    int c;      // number of run heads
    int p;      // position of the last head (-1 = none)
};

struct CPOp {
    __host__ __device__ __forceinline__ CP operator()(const CP& a, const CP& b) const
    {
        return CP{a.c + b.c, a.p > b.p ? a.p : b.p};
    }
};

__host__ __device__ __forceinline__ CP cp_identity() { return CP{0, -1}; }

struct MaxInt {
    __host__ __device__ __forceinline__ int operator()(int a, int b) const { return a > b ? a : b; }
};


// ============================================================
// WARP / BLOCK SCAN OF CP PAIRS
// ============================================================

__device__ __forceinline__ CP warp_incl_cp(CP v)
{
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int c = __shfl_up_sync(FULL_MASK, v.c, d);
        const int p = __shfl_up_sync(FULL_MASK, v.p, d);
        if (lane >= d) { v.c += c; v.p = v.p > p ? v.p : p; }
    }
    return v;
}

// Exclusive block scan; 'total' = the whole tile's aggregate. max is NOT
// invertible, so the exclusive value is the inclusive value of lane-1
// (a shuffle), not "inclusive minus own".
__device__ __forceinline__ CP block_excl_cp(CP v, CP& total)
{
    __shared__ CP ws[WARPS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const CP incl = warp_incl_cp(v);
    if (lane == 31) ws[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        CP w = (lane < WARPS) ? ws[lane] : cp_identity();
        w = warp_incl_cp(w);
        if (lane < WARPS) ws[lane] = w;
    }
    __syncthreads();
    CP ex;
    ex.c = __shfl_up_sync(FULL_MASK, incl.c, 1);
    ex.p = __shfl_up_sync(FULL_MASK, incl.p, 1);
    if (lane == 0) ex = cp_identity();
    const CP wpre = (warp > 0) ? ws[warp - 1] : cp_identity();
    total = ws[WARPS - 1];
    __syncthreads();
    return CPOp()(wpre, ex);
}


// ============================================================
// TILE LOAD + HEAD DETECTION (shared by strategies 3, 4, 5, 6)
// ============================================================
// Coalesced STRIPED load into shared memory, then every thread reads its
// ITEMS CONSECUTIVE elements (blocked) and its left neighbor from shared
// memory. The tile's first element compares with in[tile_start - 1] (halo).
// Shared reads s_tile[tid * ITEMS + k]: stride ITEMS words. ITEMS = 7 (odd)
// hits 32 different banks; ITEMS = 8 is an 8-way bank conflict.

template <int ITEMS>
__device__ __forceinline__ CP thread_heads(const int* __restrict__ in, int n, int tile_start,
                                           int* s_tile, int (&key)[ITEMS], unsigned& head_mask)
{
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const int l = k * BLOCK + threadIdx.x;
        const int g = tile_start + l;
        s_tile[l] = (g < n) ? in[g] : 0;
    }
    const int halo = (tile_start > 0) ? in[tile_start - 1] : 0;      // same word for all threads: broadcast
    __syncthreads();

    CP agg = cp_identity();
    head_mask = 0;
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const int l = threadIdx.x * ITEMS + k;
        const int g = tile_start + l;
        key[k] = s_tile[l];
        const int prev = (l > 0) ? s_tile[l - 1] : halo;
        const bool head = (g < n) && (g == 0 || key[k] != prev);
        if (head) { head_mask |= 1u << k; agg.c += 1; agg.p = g; }
    }
    __syncthreads();
    return agg;
}


// ============================================================
// 1. ONE THREAD, SEQUENTIAL
// ============================================================

__global__ void rle_sequential(const int* __restrict__ in, int n,
                               int* __restrict__ values, int* __restrict__ lengths, int* __restrict__ num_runs)
{
    int r = 0, start = 0;
    for (int i = 1; i <= n; ++i) {
        if (i == n || in[i] != in[i - 1]) { values[r] = in[start]; lengths[r] = i - start; ++r; start = i; }
    }
    *num_runs = r;
}


// ============================================================
// 2. HEAD FLAGS | CUB EXCLUSIVE SUM | SCATTER STARTS | LENGTHS KERNEL
// ============================================================
// How it works: (A) flags[i] = head; (B) CUB ExclusiveSum -> offs[i] = run of i;
//   (C) heads write values[offs[i]] and starts[offs[i]] = i; the last element
//   writes num_runs and starts[R] = N; (D) lengths[r] = starts[r+1] - starts[r].
// Advantages: textbook, every step obvious.
// Disadvantages: flags (4N) and offsets (4N) arrays written and read back:
//   ~5 passes of traffic over N for a 1-pass problem; 4 launches.

__global__ void __launch_bounds__(BLOCK)
head_flags(const int* __restrict__ in, int* __restrict__ flags, int n)
{
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += BLOCK * gridDim.x)
        flags[i] = (i == 0 || in[i] != in[i - 1]) ? 1 : 0;
}

__global__ void __launch_bounds__(BLOCK)
scatter_runs(const int* __restrict__ in, const int* __restrict__ flags, const int* __restrict__ offs, int n,
             int* __restrict__ values, int* __restrict__ starts, int* __restrict__ num_runs)
{
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += BLOCK * gridDim.x) {
        if (flags[i]) { values[offs[i]] = in[i]; starts[offs[i]] = i; }
        if (i == n - 1) { const int R = offs[i] + flags[i]; *num_runs = R; starts[R] = n; }
    }
}

// Device-side size: R is read through a pointer (no host round trip).
__global__ void __launch_bounds__(BLOCK)
lengths_from_starts(const int* __restrict__ starts, const int* __restrict__ num_runs, int* __restrict__ lengths)
{
    const int R = *num_runs;
    for (int r = blockIdx.x * BLOCK + threadIdx.x; r < R; r += BLOCK * gridDim.x)
        lengths[r] = starts[r + 1] - starts[r];
}


// ============================================================
// DECOUPLED LOOK-BACK FOR CP PAIRS (warp-wide window of 32 tiles)
// ============================================================
// Status per tile: flags[t] = 0 (nothing), 1 (aggregate ready), 2 (inclusive
//   prefix ready); aggs[t] / incls[t] hold the CP values. Publish = write the
//   value, __threadfence(), then the flag. Read = spin on the flag, then read
//   the value with volatile loads (bypass L1).
// Warp 0: lane L looks at tile (base - L). The nearest lane with flag 2 ends
//   the walk; lanes nearer than it add their aggregates. Because CPOp is
//   commutative, a plain warp reduction combines them.

__device__ CP lookback_cp(int tile, CP agg, int* flags_, CP* aggs, CP* incls)
{
    volatile int* flags = flags_;
    const int lane = threadIdx.x & 31;
    if (tile == 0) {
        if (lane == 0) { incls[0] = agg; __threadfence(); flags[0] = 2; }
        return cp_identity();
    }
    if (lane == 0) { aggs[tile] = agg; __threadfence(); flags[tile] = 1; }

    CP excl = cp_identity();
    int base = tile - 1;
    while (true) {
        const int t = base - lane;
        int f = 2;                                                    // tiles < 0: identity, "inclusive"
        CP v = cp_identity();
        if (t >= 0) {
            do { f = flags[t]; } while (f == 0);
            __threadfence();
            const volatile int* src = reinterpret_cast<const volatile int*>(f == 2 ? &incls[t] : &aggs[t]);
            v.c = src[0];
            v.p = src[1];
        }
        const unsigned inc_mask = __ballot_sync(FULL_MASK, f == 2);
        const int stop = __ffs(static_cast<int>(inc_mask)) - 1;       // nearest tile with an inclusive prefix
        if (inc_mask && lane > stop) v = cp_identity();
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const int c = __shfl_down_sync(FULL_MASK, v.c, o);
            const int p = __shfl_down_sync(FULL_MASK, v.p, o);
            v.c += c; v.p = v.p > p ? v.p : p;
        }
        v.c = __shfl_sync(FULL_MASK, v.c, 0);
        v.p = __shfl_sync(FULL_MASK, v.p, 0);
        excl = CPOp()(excl, v);
        if (inc_mask) break;
        base -= 32;
    }
    if (lane == 0) { incls[tile] = CPOp()(excl, agg); __threadfence(); flags[tile] = 2; }
    return excl;
}


// ============================================================
// 3 / 4 / 5 / 6. THE TILE KERNEL
// ============================================================
//  LOOKBACK = false: the tile prefix comes from a precomputed array (strategy 3).
//  LOOKBACK = true : dynamic tile id (atomic counter) + decoupled look-back.
//  FUSED    = false: write starts[] (+ lengths kernel afterwards)   (strategy 4).
//  FUSED    = true : write lengths[] directly with the (count, last head) pair.
//
//  After the scan, each thread holds run = (heads before my first item,
//  position of the last head before my first item). Walking my items:
//    head at g, run index r = run.c:
//      values[r] = key;  FUSED: if r > 0, lengths[r-1] = g - run.p
//      run = (r + 1, g)
//    element N-1 closes the last run: lengths[R-1] = N - run.p, num_runs = R.

template <int ITEMS, bool FUSED, bool LOOKBACK>
__global__ void __launch_bounds__(BLOCK)
rle_tile(const int* __restrict__ in, int n, const CP* __restrict__ tile_prefix,
         int* flags, CP* aggs, CP* incls, int* __restrict__ tile_counter,
         int* __restrict__ values, int* __restrict__ lengths, int* __restrict__ starts, int* __restrict__ num_runs)
{
    constexpr int TILE = BLOCK * ITEMS;
    __shared__ int s_tile[TILE];
    __shared__ int s_tile_id;
    __shared__ CP s_prefix;

    int tile = blockIdx.x;
    if (LOOKBACK) {
        if (threadIdx.x == 0) s_tile_id = atomicAdd(tile_counter, 1);   // tiles start in launch order -> no deadlock
        __syncthreads();
        tile = s_tile_id;
    }
    const int tile_start = tile * TILE;

    int key[ITEMS];
    unsigned head_mask = 0;
    const CP mine = thread_heads<ITEMS>(in, n, tile_start, s_tile, key, head_mask);
    CP total;
    const CP ex = block_excl_cp(mine, total);

    if (LOOKBACK) {
        if (threadIdx.x < 32) {
            const CP pre = lookback_cp(tile, total, flags, aggs, incls);
            if (threadIdx.x == 0) s_prefix = pre;
        }
    } else {
        if (threadIdx.x == 0) s_prefix = tile_prefix[tile];
    }
    __syncthreads();

    CP run = CPOp()(s_prefix, ex);
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const int g = tile_start + threadIdx.x * ITEMS + k;
        if ((head_mask >> k) & 1u) {
            const int r = run.c;
            values[r] = key[k];
            if (FUSED) { if (r > 0) lengths[r - 1] = g - run.p; }
            else       { starts[r] = g; }
            run.c = r + 1;
            run.p = g;
        }
        if (g == n - 1) {
            *num_runs = run.c;
            if (FUSED) lengths[run.c - 1] = n - run.p;
            else       starts[run.c] = n;
        }
    }
}

// Strategy 3, pass 1: the (count, last head) aggregate of every tile.
template <int ITEMS>
__global__ void __launch_bounds__(BLOCK)
rle_tile_aggregates(const int* __restrict__ in, int n, CP* __restrict__ aggs)
{
    __shared__ int s_tile[BLOCK * ITEMS];
    int key[ITEMS];
    unsigned head_mask = 0;
    const CP mine = thread_heads<ITEMS>(in, n, blockIdx.x * BLOCK * ITEMS, s_tile, key, head_mask);
    CP total;
    block_excl_cp(mine, total);
    if (threadIdx.x == 0) aggs[blockIdx.x] = total;
}


// ============================================================
// 8. DECODE
// ============================================================
// (a) Output-centric binary search: offsets = exclusive_scan(lengths);
//     out[j] = values[last r with offsets[r] <= j]. O(N log R), no extra arrays.
// (b) Scatter + max-scan: ids[offsets[r]] = r (zeros elsewhere), inclusive
//     MAX scan -> run id of every output, then gather. O(N), 2 extra arrays.

__global__ void __launch_bounds__(BLOCK)
rle_decode_search(const int* __restrict__ values, const int* __restrict__ offsets, int R,
                  int* __restrict__ out, int n)
{
    for (int j = blockIdx.x * BLOCK + threadIdx.x; j < n; j += BLOCK * gridDim.x) {
        int lo = 0, hi = R;
        while (lo < hi) { const int mid = (lo + hi) >> 1; if (offsets[mid] <= j) lo = mid + 1; else hi = mid; }
        out[j] = values[lo - 1];
    }
}

__global__ void __launch_bounds__(BLOCK)
scatter_run_ids(const int* __restrict__ offsets, int R, int* __restrict__ ids)
{
    for (int r = blockIdx.x * BLOCK + threadIdx.x; r < R; r += BLOCK * gridDim.x) ids[offsets[r]] = r;
}

__global__ void __launch_bounds__(BLOCK)
gather_values(const int* __restrict__ values, const int* __restrict__ run_of, int* __restrict__ out, int n)
{
    for (int j = blockIdx.x * BLOCK + threadIdx.x; j < n; j += BLOCK * gridDim.x) out[j] = values[run_of[j]];
}


// ============================================================
// HOST HELPERS
// ============================================================

// Runs with lengths uniform in [1, 2L-1] (average L); consecutive runs differ.
static void make_runs(std::vector<int>& a, int avg_len, uint32_t seed)
{
    uint32_t s = seed;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s >> 8; };
    int v = 0;
    size_t i = 0;
    while (i < a.size()) {
        const int len = 1 + static_cast<int>(rnd() % static_cast<uint32_t>(2 * avg_len - 1));
        v += 1 + static_cast<int>(rnd() % 3u);
        for (int k = 0; k < len && i < a.size(); ++k) a[i++] = v;
    }
}

static int cpu_rle(const std::vector<int>& in, std::vector<int>& values, std::vector<int>& lengths)
{
    values.clear(); lengths.clear();
    const int n = static_cast<int>(in.size());
    int start = 0;
    for (int i = 1; i <= n; ++i)
        if (i == n || in[i] != in[i - 1]) { values.push_back(in[start]); lengths.push_back(i - start); start = i; }
    return static_cast<int>(values.size());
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
    const int iterations = one_ms > 50.0f ? 2 : (one_ms > 5.0f ? 10 : 50);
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


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int N = 1 << 25;                                         // 32M ints = 128 MB
    const int AVG[3] = {1, 8, 512};                                // strategy 9: run-length sweep

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;
    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d ints. GB/s uses the minimum traffic 4N (read) + 8R (values + lengths).\n\n", N);

    // ---------------- Device buffers ----------------
    const int TILE1 = BLOCK, TILE7 = BLOCK * 7, TILE8 = BLOCK * 8;
    const int tiles1 = (N + TILE1 - 1) / TILE1;
    const int tiles7 = (N + TILE7 - 1) / TILE7;
    const int tiles8 = (N + TILE8 - 1) / TILE8;
    int *d_in, *d_values, *d_lengths, *d_starts, *d_flags, *d_offs, *d_num, *d_dec, *d_status, *d_counter;
    CP *d_aggs, *d_incls, *d_prefix;
    CUDA_CHECK(cudaMalloc(&d_in,      N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_values,  N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_lengths, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_starts,  (N + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_flags,   N * sizeof(int)));          // also decode run ids
    CUDA_CHECK(cudaMalloc(&d_offs,    N * sizeof(int)));          // also decode offsets / max-scan
    CUDA_CHECK(cudaMalloc(&d_dec,     N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_num,     sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_status,  tiles1 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_counter, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_aggs,    tiles1 * sizeof(CP)));
    CUDA_CHECK(cudaMalloc(&d_incls,   tiles1 * sizeof(CP)));
    CUDA_CHECK(cudaMalloc(&d_prefix,  tiles1 * sizeof(CP)));

    size_t b1 = 0, b2 = 0, b3 = 0, b4 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b1, d_flags, d_offs, N));
    CUDA_CHECK(cub::DeviceScan::ExclusiveScan(nullptr, b2, d_aggs, d_prefix, CPOp(), cp_identity(), tiles1));
    CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(nullptr, b3, d_in, d_values, d_lengths, d_num, N));
    CUDA_CHECK(cub::DeviceScan::InclusiveScan(nullptr, b4, d_flags, d_offs, MaxInt(), N));
    const size_t cub_bytes = std::max(std::max(b1, b2), std::max(b3, b4));
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    const int G = numSMs * 8;                                      // grid-stride kernels

    // ---------------- Pipelines ----------------
    auto s1 = [&]() { rle_sequential<<<1, 1>>>(d_in, N, d_values, d_lengths, d_num); };
    auto s2 = [&]() {
        head_flags<<<G, BLOCK>>>(d_in, d_flags, N);
        size_t b = cub_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub, b, d_flags, d_offs, N));
        scatter_runs<<<G, BLOCK>>>(d_in, d_flags, d_offs, N, d_values, d_starts, d_num);
        lengths_from_starts<<<G, BLOCK>>>(d_starts, d_num, d_lengths);
    };
    auto s3 = [&]() {
        rle_tile_aggregates<1><<<tiles1, BLOCK>>>(d_in, N, d_aggs);
        size_t b = cub_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveScan(d_cub, b, d_aggs, d_prefix, CPOp(), cp_identity(), tiles1));
        rle_tile<1, true, false><<<tiles1, BLOCK>>>(d_in, N, d_prefix, nullptr, nullptr, nullptr, nullptr,
                                                    d_values, d_lengths, nullptr, d_num);
    };
    auto reset_lookback = [&](int tiles) {
        CUDA_CHECK(cudaMemsetAsync(d_status, 0, tiles * sizeof(int)));
        CUDA_CHECK(cudaMemsetAsync(d_counter, 0, sizeof(int)));
    };
    auto s4 = [&]() {
        reset_lookback(tiles1);
        rle_tile<1, false, true><<<tiles1, BLOCK>>>(d_in, N, nullptr, d_status, d_aggs, d_incls, d_counter,
                                                    d_values, nullptr, d_starts, d_num);
        lengths_from_starts<<<G, BLOCK>>>(d_starts, d_num, d_lengths);
    };
    auto s5 = [&]() {
        reset_lookback(tiles1);
        rle_tile<1, true, true><<<tiles1, BLOCK>>>(d_in, N, nullptr, d_status, d_aggs, d_incls, d_counter,
                                                   d_values, d_lengths, nullptr, d_num);
    };
    auto s6a = [&]() {
        reset_lookback(tiles7);
        rle_tile<7, true, true><<<tiles7, BLOCK>>>(d_in, N, nullptr, d_status, d_aggs, d_incls, d_counter,
                                                   d_values, d_lengths, nullptr, d_num);
    };
    auto s6b = [&]() {
        reset_lookback(tiles8);
        rle_tile<8, true, true><<<tiles8, BLOCK>>>(d_in, N, nullptr, d_status, d_aggs, d_incls, d_counter,
                                                   d_values, d_lengths, nullptr, d_num);
    };
    auto s7 = [&]() {
        size_t b = cub_bytes;
        CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(d_cub, b, d_in, d_values, d_lengths, d_num, N));
    };

    struct Strategy { const char* name; int launches; std::function<void()> run; };
    const std::vector<Strategy> strategies = {
        {"1. One thread, sequential",                    1, s1},
        {"2. flags | CUB scan | scatter | lengths",      4, s2},
        {"3. Reduce-then-scan, fused tile kernel",       3, s3},
        {"4. Look-back, starts | lengths kernel",        2, s4},
        {"5. Look-back FUSED (count, last head)",        1, s5},
        {"6a. + 7 items/thread (odd: no bank conflict)", 1, s6a},
        {"6b. + 8 items/thread (8-way bank conflict)",   1, s6b},
        {"7. CUB DeviceRunLengthEncode::Encode",         1, s7},
    };

    // ---------------- Data + references ----------------
    std::vector<int> h_in[3], ref_v[3], ref_l[3];
    int ref_R[3];
    for (int k = 0; k < 3; ++k) {
        h_in[k].resize(N);
        make_runs(h_in[k], AVG[k], 7u + k);
        ref_R[k] = cpu_rle(h_in[k], ref_v[k], ref_l[k]);
    }

    std::vector<int> h_v(N), h_l(N);
    auto check = [&](int k) {
        int R = 0;
        CUDA_CHECK(cudaMemcpy(&R, d_num, sizeof(int), cudaMemcpyDeviceToHost));
        if (R != ref_R[k]) return false;
        CUDA_CHECK(cudaMemcpy(h_v.data(), d_values,  R * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_l.data(), d_lengths, R * sizeof(int), cudaMemcpyDeviceToHost));
        return std::memcmp(h_v.data(), ref_v[k].data(), R * sizeof(int)) == 0 &&
               std::memcmp(h_l.data(), ref_l[k].data(), R * sizeof(int)) == 0;
    };

    bool all_ok = true;
    std::printf("%-46s %8s", "Strategy", "launches");
    for (int k = 0; k < 3; ++k) std::printf(" | avg run %-4d (R = %8d)", AVG[k], ref_R[k]);
    std::printf("\n%-46s %8s", "", "");
    for (int k = 0; k < 3; ++k) std::printf(" | %9s %8s %7s", "ms", "GB/s", "");
    std::printf("\n%s\n", std::string(145, '-').c_str());

    for (const Strategy& st : strategies) {
        std::printf("%-46s %8d", st.name, st.launches);
        for (int k = 0; k < 3; ++k) {
            CUDA_CHECK(cudaMemcpy(d_in, h_in[k].data(), N * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_values, 0xff, N * sizeof(int)));
            CUDA_CHECK(cudaMemset(d_lengths, 0xff, N * sizeof(int)));
            st.run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            const bool ok = check(k);
            all_ok = all_ok && ok;
            const float ms = benchmark(st.run);
            const double bytes = 4.0 * N + 8.0 * ref_R[k];
            std::printf(" | %9.3f %8.1f %7s", ms, bytes / (ms * 1e-3) / 1e9, ok ? "OK" : "!!");
        }
        std::printf("\n");
    }

    // ---------------- 8. Encode + decode round trip ----------------
    std::printf("\n8. Decode (offsets = CUB ExclusiveSum(lengths), then expand). Check: decode(encode(x)) == x\n");
    std::printf("%-40s", "");
    for (int k = 0; k < 3; ++k) std::printf(" | avg run %-4d       ", AVG[k]);
    std::printf("\n");
    std::vector<int> h_dec(N);
    for (int variant = 0; variant < 2; ++variant) {
        std::printf("%-40s", variant == 0 ? "8a. binary search per output" : "8b. scatter run ids + max-scan + gather");
        for (int k = 0; k < 3; ++k) {
            CUDA_CHECK(cudaMemcpy(d_in, h_in[k].data(), N * sizeof(int), cudaMemcpyHostToDevice));
            s5();                                                  // encode with the fused kernel
            CUDA_CHECK(cudaDeviceSynchronize());
            const int R = ref_R[k];
            int* d_off = d_starts;                                 // reuse: offsets of the runs
            auto decode = [&]() {
                size_t b = cub_bytes;
                CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub, b, d_lengths, d_off, R));
                if (variant == 0) {
                    rle_decode_search<<<G, BLOCK>>>(d_values, d_off, R, d_dec, N);
                } else {
                    CUDA_CHECK(cudaMemsetAsync(d_flags, 0, N * sizeof(int)));
                    scatter_run_ids<<<G, BLOCK>>>(d_off, R, d_flags);
                    size_t b2_ = cub_bytes;
                    CUDA_CHECK(cub::DeviceScan::InclusiveScan(d_cub, b2_, d_flags, d_offs, MaxInt(), N));
                    gather_values<<<G, BLOCK>>>(d_values, d_offs, d_dec, N);
                }
            };
            CUDA_CHECK(cudaMemset(d_dec, 0, N * sizeof(int)));
            decode();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_dec.data(), d_dec, N * sizeof(int), cudaMemcpyDeviceToHost));
            const bool ok = std::memcmp(h_dec.data(), h_in[k].data(), N * sizeof(int)) == 0;
            all_ok = all_ok && ok;
            const float ms = benchmark(decode);
            std::printf(" | %9.3f ms %4s ", ms, ok ? "OK" : "!!");
        }
        std::printf("\n");
    }

    std::printf("\nColumns = strategy 9 (run-length sweep): avg run 1 -> output 2x the input; avg run 512 -> output ~0.4%%.\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_values)); CUDA_CHECK(cudaFree(d_lengths));
    CUDA_CHECK(cudaFree(d_starts)); CUDA_CHECK(cudaFree(d_flags)); CUDA_CHECK(cudaFree(d_offs));
    CUDA_CHECK(cudaFree(d_dec)); CUDA_CHECK(cudaFree(d_num)); CUDA_CHECK(cudaFree(d_status));
    CUDA_CHECK(cudaFree(d_counter)); CUDA_CHECK(cudaFree(d_aggs)); CUDA_CHECK(cudaFree(d_incls));
    CUDA_CHECK(cudaFree(d_prefix)); CUDA_CHECK(cudaFree(d_cub));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — RUN-LENGTH ENCODING
// ============================================================================
//
//  #   | Strategy                      | Passes over input | Temp arrays        | Lengths computed by      | Launches | Use when
//  ----+-------------------------------+-------------------+--------------------+--------------------------+----------+------------------------
//  1   | sequential                    | 1 (one thread)    | none               | running counter          | 1        | reference
//  2   | flags | scan | scatter        | 3 + offs/flags    | flags, offs (8N B) | starts[r+1]-starts[r]    | 4        | teaching only
//  3   | reduce-then-scan, fused       | 2                 | tile pairs only    | (count, last head) pair  | 3        | no look-back allowed
//  4   | look-back + lengths kernel    | 1                 | starts (4R B)      | second kernel            | 2        | starts also needed
//  5   | look-back FUSED               | 1                 | none               | (count, last head) pair  | 1        | DEFAULT
//  6a  | + 7 items/thread              | 1                 | none               | pair, per-thread loop    | 1        | best hand-written
//  6b  | + 8 items/thread              | 1                 | none               | same, bank conflicts     | 1        | shows the conflict cost
//  7   | CUB RunLengthEncode::Encode   | 1                 | library temp       | library                  | 1        | real code
//  8a  | decode: binary search         | —                 | offsets            | —                        | 2        | few runs (log R small)
//  8b  | decode: scatter + max-scan    | —                 | offsets, 2 id arr. | —                        | 4        | many runs
//  9   | run-length sweep              | —                 | —                  | —                        | —        | output size 2N .. N/256
//
//  THE LESSONS (what RLE adds):
//    1. RLE = compaction of the run HEADS: head[i] = (in[i] != in[i-1]).
//    2. A neighbor dependency crosses tile borders: load a 1-element HALO.
//    3. A value that depends on the NEXT element (the run length) can be
//       computed in the same pass by scanning a PAIR that carries extra
//       state (here: the position of the last head) — design the operator,
//       keep it associative, and the whole scan machinery works unchanged.
//    4. Non-invertible operators (max) need the shuffle-shift exclusive scan.
//    5. Blocked per-thread items from shared memory: an ODD item count avoids
//       bank conflicts (stride 7 hits 32 banks; stride 8 hits 4).
//    6. Decode = the Variable-Length Output problem: scan the lengths, then
//       output-centric search or scatter + max-scan.
// ============================================================================
