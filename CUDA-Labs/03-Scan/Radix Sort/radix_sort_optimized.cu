// ============================================================================
//  RADIX SORT (LSD) — OPTIMIZATION STRATEGIES (Scan pattern)
// ============================================================================
//  Sort 32-bit keys by looking at R bits at a time, least significant first.
//  Each pass is a STABLE partition of the keys into 2^R buckets (digits):
//      position of a key = (number of keys with a SMALLER digit)
//                        + (number of keys with the SAME digit that come BEFORE it)
//  Both numbers come from histograms + exclusive scans. After 32/R stable
//  passes the keys are sorted.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo radix_sort_optimized.cu -o radix
//  Run:     ./radix
//
//  Where it is used: the fastest GPU sort for integer and float keys:
//  torch.sort / argsort / topk building blocks, sorting tokens by expert (MoE),
//  sorting particles by cell (physics), BVH construction (Morton codes),
//  database GROUP BY / JOIN, sparse-matrix construction (COO -> CSR).
//
//  What is NEW (it combines Histogram + Scan + Partition + Look-back):
//
//    1. STABILITY. LSD radix sort only works if every pass keeps the order of
//       equal digits. All rankings below follow the element order exactly.
//
//    2. RANKING MANY DIGITS AT ONCE. Compaction ranked 2 classes with a
//       ballot. Here 16 or 256 classes: __match_any_sync(mask, digit) returns
//       the lanes holding the SAME digit (a "peers" mask); the rank among them
//       is popc(peers & lower_lanes). Warp counts per digit go through shared
//       memory to rank across warps.
//
//    3. RADIX WIDTH TRADE-OFF:
//         1 bit : 32 passes, trivial ranking
//         4 bits:  8 passes, 16 buckets
//         8 bits:  4 passes, 256 buckets (bigger histograms, fewer passes)
//       Each pass reads and writes every key, so FEWER PASSES usually wins.
//
//    4. SCATTERED WRITES. Keys of one tile go to up to 256 different places.
//       Sorting the tile locally in shared memory first turns them into runs
//       of consecutive addresses (coalesced).
//
//    5. ONESWEEP (Adinets & Merrill, 2022 — CUB's current algorithm): ONE
//       read of the keys computes the histograms of ALL passes; then each pass
//       is a single kernel with a decoupled look-back PER DIGIT (256 look-backs
//       in parallel, one per thread). Traffic per pass: read 4 + write 4.
//
//  Strategy list:
//   BASIC
//     1. 1-bit split: flags -> CUB scan -> scatter, 32 passes
//     2. 4-bit digits, reduce-then-scan, direct scatter (8 passes)
//     3. 4-bit digits + shared-memory local sort (coalesced scatter)
//   ADVANCED
//     4. 8-bit digits + local sort (4 passes)
//     5. Onesweep: one histogram read + single-pass digit look-back (8-bit)
//     6. CUB DeviceRadixSort::SortKeys
//   COMBINED
//     7. Key-value pairs (payload travels with the key): onesweep vs CUB
//     8. Float keys: ordered-key transform fused into the first/last pass
//     9. Fewer bits: keys < 2^16 -> only 2 passes (end_bit) vs CUB(0, 16)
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
constexpr int TILE  = BLOCK * ITEMS;                   // 2048 keys per tile
constexpr unsigned FULL_MASK = 0xffffffffu;

// int indices: N below 2^31.


// ============================================================
// SHARED HELPERS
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

// Float <-> ordered unsigned key (the Max file's trick): integer order of the
// key == float order (negatives included).
__host__ __device__ __forceinline__ unsigned float_to_key(unsigned u)
{
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__host__ __device__ __forceinline__ unsigned key_to_float(unsigned k)
{
    return (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
}

// Striped tile load: thread t holds keys base + k*BLOCK + t (coalesced).
// Element order inside the tile = (k, warp, lane) lexicographic = index order.
template <bool FLOAT_IN>
__device__ __forceinline__ void load_keys(const unsigned* __restrict__ in, int base, int n,
                                          unsigned (&key)[ITEMS], bool (&valid)[ITEMS])
{
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const int g = base + k * BLOCK + threadIdx.x;
        valid[k] = g < n;
        unsigned v = valid[k] ? in[g] : 0u;
        if (FLOAT_IN) v = float_to_key(v);
        key[k] = v;
    }
}

// STABLE ranking of a whole tile by digit.
//   For every striped step k (256 consecutive keys):
//     peers = __match_any_sync(FULL, digit)    lanes of my warp with my digit
//     rank  = popc(peers & lower_lanes)        same-digit lanes before me
//     the lowest peer writes the warp's count for that digit to s_wc
//   pos = (same-digit keys in earlier steps: s_run) + (in earlier warps) + rank
//   At the end s_run[d] = the tile's count of digit d.
// Invalid (past the end) keys get the special digit BINS and are not counted.
template <int BINS>
__device__ __forceinline__ void rank_tile(const unsigned (&key)[ITEMS], const bool (&valid)[ITEMS], int shift,
                                          int (&pos)[ITEMS], int (&dig)[ITEMS], int* s_wc, int* s_run)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int d = threadIdx.x; d < BINS; d += BLOCK) s_run[d] = 0;
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        for (int e = threadIdx.x; e < WARPS * BINS; e += BLOCK) s_wc[e] = 0;
        __syncthreads();
        const int d = valid[k] ? static_cast<int>((key[k] >> shift) & (BINS - 1)) : BINS;
        const unsigned peers = __match_any_sync(FULL_MASK, d);
        if (valid[k] && lane == __ffs(peers) - 1) s_wc[warp * BINS + d] = __popc(peers);
        __syncthreads();
        if (valid[k]) {
            int before = s_run[d];
            for (int w = 0; w < warp; ++w) before += s_wc[w * BINS + d];
            pos[k] = before + __popc(peers & ((1u << lane) - 1u));
        }
        dig[k] = d;
        __syncthreads();
        for (int dd = threadIdx.x; dd < BINS; dd += BLOCK) {
            int s = 0;
            for (int w = 0; w < WARPS; ++w) s += s_wc[w * BINS + dd];
            s_run[dd] += s;
        }
        __syncthreads();
    }
}


// ============================================================
// 1. 1-BIT SPLIT: flags -> CUB scan -> scatter (32 passes)
// ============================================================
// How it works: for bit b: zero[i] = !(key bit b); exclusive scan of zero
//   gives each 0-key its slot; a 1-key goes to total_zeros + (i - zeros_before).
//   That is the stable PARTITION of the Compaction file, repeated 32 times.
// Advantages:
//   - The simplest correct radix sort; every step is a known primitive.
// Disadvantages:
//   - 32 passes, each with a flag array, a scan and a scattered write:
//     ~ 32 x 28 bytes per key of traffic. Slowest by far.

__global__ void __launch_bounds__(BLOCK)
bit_flags(const unsigned* __restrict__ in, int* __restrict__ zero, int n, int bit)
{
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += BLOCK * gridDim.x)
        zero[i] = ((in[i] >> bit) & 1u) ? 0 : 1;
}

__global__ void __launch_bounds__(BLOCK)
bit_scatter(const unsigned* __restrict__ in, unsigned* __restrict__ out, const int* __restrict__ zero,
            const int* __restrict__ zpos, int n)
{
    const int total_zeros = zpos[n - 1] + zero[n - 1];
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += BLOCK * gridDim.x) {
        const int p = zero[i] ? zpos[i] : total_zeros + (i - zpos[i]);
        out[p] = in[i];
    }
}


// ============================================================
// 2 / 3 / 4. DIGIT RADIX SORT, REDUCE-THEN-SCAN (per pass: 3 steps)
// ============================================================
// How it works (one pass, R bits, BINS = 2^R):
//   (A) tile_histogram: every tile counts its digits (shared-memory atomics)
//       and writes counts[d * tiles + tile]  (DIGIT-MAJOR layout).
//   (B) CUB exclusive scan over the BINS x tiles counts: in digit-major order
//       the scan gives  offset(d, tile) = all keys with a smaller digit +
//       keys with digit d in earlier tiles. Exactly the global position of the
//       tile's first digit-d key.
//   (C) tile_scatter: rank the tile (rank_tile), then write every key to
//       offset(d, tile) + pos.
//       STAGE = false (strategy 2): direct scatter: neighbouring lanes write
//         to up to BINS different places -> poorly coalesced.
//       STAGE = true  (strategies 3, 4): first put the keys at their
//         TILE-LOCAL sorted position in shared memory (digit start inside the
//         tile + pos), then write them out in local order: consecutive local
//         positions with the same digit go to consecutive global addresses
//         -> coalesced runs.
// Traffic per pass: read 4 (histogram) + read 4 + write 4 = 12 B/key.
// Advantages:
//   - No inter-block communication; deterministic; standard design
//     (Satish et al. 2009, early CUB/Thrust).
// Disadvantages:
//   - Reads the keys twice per pass; a counts array of BINS x tiles ints.

template <int BINS, bool FLOAT_IN>
__global__ void __launch_bounds__(BLOCK)
tile_histogram(const unsigned* __restrict__ in, int* __restrict__ counts, int n, int shift, int tiles)
{
    __shared__ int hist[BINS];
    for (int d = threadIdx.x; d < BINS; d += BLOCK) hist[d] = 0;
    __syncthreads();
    unsigned key[ITEMS]; bool valid[ITEMS];
    load_keys<FLOAT_IN>(in, blockIdx.x * TILE, n, key, valid);
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k)
        if (valid[k]) atomicAdd(&hist[(key[k] >> shift) & (BINS - 1)], 1);
    __syncthreads();
    for (int d = threadIdx.x; d < BINS; d += BLOCK) counts[d * tiles + blockIdx.x] = hist[d];
}

template <int BINS, bool STAGE, bool FLOAT_IN, bool FLOAT_OUT>
__global__ void __launch_bounds__(BLOCK)
tile_scatter(const unsigned* __restrict__ in, unsigned* __restrict__ out, const int* __restrict__ offsets,
             int n, int shift, int tiles)
{
    __shared__ int s_wc[WARPS * BINS];
    __shared__ int s_run[BINS];
    __shared__ int s_start[BINS];
    __shared__ unsigned s_keys[STAGE ? TILE : 1];

    const int base = blockIdx.x * TILE;
    unsigned key[ITEMS]; bool valid[ITEMS]; int pos[ITEMS], dig[ITEMS];
    load_keys<FLOAT_IN>(in, base, n, key, valid);
    rank_tile<BINS>(key, valid, shift, pos, dig, s_wc, s_run);

    if (!STAGE) {
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k)
            if (valid[k]) out[offsets[dig[k] * tiles + blockIdx.x] + pos[k]] = FLOAT_OUT ? key_to_float(key[k]) : key[k];
        return;
    }
    // tile-local digit starts: exclusive scan of the tile's digit counts
    int tile_total;
    const int c = (threadIdx.x < BINS) ? s_run[threadIdx.x] : 0;
    const int st = block_excl_scan(c, tile_total);
    if (threadIdx.x < BINS) s_start[threadIdx.x] = st;
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k)
        if (valid[k]) s_keys[s_start[dig[k]] + pos[k]] = key[k];       // local sort by digit
    __syncthreads();
    for (int p = threadIdx.x; p < tile_total; p += BLOCK) {             // coalesced runs
        const unsigned kk = s_keys[p];
        const int d = static_cast<int>((kk >> shift) & (BINS - 1));
        out[offsets[d * tiles + blockIdx.x] + (p - s_start[d])] = FLOAT_OUT ? key_to_float(kk) : kk;
    }
}


// ============================================================
// 5 / 7 / 8 / 9. ONESWEEP (8-bit digits)
// ============================================================
// How it works:
//   (G) global_histograms: ONE read of the keys counts the digits of ALL
//       passes (shared atomics, then global atomics) -> ghist[pass][256];
//       gscan turns each into exclusive digit starts gstart[pass][d].
//   (O) per pass ONE kernel: dynamic tile id; load + rank the tile
//       (rank_tile<256>) -> tile digit counts c[d]; then a DECOUPLED LOOK-BACK
//       PER DIGIT: thread d (256 threads = 256 digits) publishes
//       {AGG, c[d]} for its digit, walks back over earlier tiles' entries for
//       digit d until a PREFIX, publishes {PREFIX, prefix + c[d]}.
//       Global start of (d, tile) = gstart[pass][d] + prefix_d.
//       Then the shared-memory local sort and the coalesced write (as 3/4).
//   Template flags: VALUES (payload carried, strategy 7), FLOAT_IN / FLOAT_OUT
//   (ordered-key transform fused into the first / last pass, strategy 8).
//   Fewer passes for small keys (strategy 9) = just fewer launches.
// Traffic: histogram 4 B/key once; per pass read 4 + write 4 B/key.
// Advantages:
//   - The minimum traffic of any radix sort design; one kernel per pass.
// Disadvantages:
//   - A status array of tiles x 256 entries (cleared each pass); 256 parallel
//     look-backs per tile; the most complex code here.

constexpr unsigned long long FLAG_AGG = 1ull, FLAG_PREFIX = 2ull;
__device__ unsigned int g_tile_counter = 0;

template <bool FLOAT_IN>
__global__ void __launch_bounds__(BLOCK)
global_histograms(const unsigned* __restrict__ in, int* __restrict__ ghist, int n, int passes)
{
    __shared__ int h[4][256];
    for (int e = threadIdx.x; e < 4 * 256; e += BLOCK) (&h[0][0])[e] = 0;
    __syncthreads();
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += BLOCK * gridDim.x) {
        unsigned k = in[i];
        if (FLOAT_IN) k = float_to_key(k);
        for (int p = 0; p < passes; ++p) atomicAdd(&h[p][(k >> (8 * p)) & 255u], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < passes * 256; e += BLOCK) {
        const int c = (&h[0][0])[e];
        if (c) atomicAdd(&ghist[e], c);
    }
}

__global__ void __launch_bounds__(BLOCK)
global_starts(const int* __restrict__ ghist, int* __restrict__ gstart)       // <<<passes, 256>>>
{
    int total;
    const int st = block_excl_scan(ghist[blockIdx.x * 256 + threadIdx.x], total);
    gstart[blockIdx.x * 256 + threadIdx.x] = st;
}

template <bool VALUES, bool FLOAT_IN, bool FLOAT_OUT>
__global__ void __launch_bounds__(BLOCK)
onesweep_pass(const unsigned* __restrict__ keys_in, unsigned* __restrict__ keys_out,
              const int* __restrict__ vals_in, int* __restrict__ vals_out,
              const int* __restrict__ gstart, unsigned long long* __restrict__ status, int n, int pass)
{
    constexpr int BINS = 256;
    __shared__ int s_wc[WARPS * BINS];
    __shared__ int s_run[BINS];
    __shared__ int s_start[BINS];
    __shared__ int s_gbase[BINS];
    __shared__ unsigned s_keys[TILE];
    __shared__ int s_vals[VALUES ? TILE : 1];
    __shared__ int s_tile;

    if (threadIdx.x == 0) s_tile = static_cast<int>(atomicAdd(&g_tile_counter, 1u));
    __syncthreads();
    const int tile = s_tile, base = tile * TILE, shift = 8 * pass;

    unsigned key[ITEMS]; bool valid[ITEMS]; int pos[ITEMS], dig[ITEMS], val[ITEMS];
    load_keys<FLOAT_IN>(keys_in, base, n, key, valid);
    if (VALUES) {
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) { const int g = base + k * BLOCK + threadIdx.x; val[k] = valid[k] ? vals_in[g] : 0; }
    }
    rank_tile<BINS>(key, valid, shift, pos, dig, s_wc, s_run);

    // per-digit decoupled look-back: thread d handles digit d
    {
        const int d = threadIdx.x;                               // BLOCK == BINS
        const int c = s_run[d];
        unsigned long long* st = status + static_cast<size_t>(tile) * BINS + d;
        int prefix = 0;
        if (tile > 0) {
            atomicExch(st, (FLAG_AGG << 32) | static_cast<unsigned>(c));
            const volatile unsigned long long* vs = status;
            int j = tile - 1;
            while (true) {
                unsigned long long w;
                do { w = vs[static_cast<size_t>(j) * BINS + d]; } while ((w >> 32) == 0ull);
                prefix += static_cast<int>(static_cast<unsigned>(w));
                if ((w >> 32) == FLAG_PREFIX) break;
                --j;
            }
        }
        atomicExch(st, (FLAG_PREFIX << 32) | static_cast<unsigned>(prefix + c));
        s_gbase[d] = gstart[pass * BINS + d] + prefix;
    }
    // tile-local digit starts + local sort in shared memory
    int tile_total;
    const int lst = block_excl_scan(s_run[threadIdx.x], tile_total);
    s_start[threadIdx.x] = lst;
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k)
        if (valid[k]) {
            const int lp = s_start[dig[k]] + pos[k];
            s_keys[lp] = key[k];
            if (VALUES) s_vals[lp] = val[k];
        }
    __syncthreads();
    for (int p = threadIdx.x; p < tile_total; p += BLOCK) {      // coalesced runs
        const unsigned kk = s_keys[p];
        const int d = static_cast<int>((kk >> shift) & 255u);
        const int g = s_gbase[d] + (p - s_start[d]);
        keys_out[g] = FLOAT_OUT ? key_to_float(kk) : kk;
        if (VALUES) vals_out[g] = s_vals[p];
    }
}


// ============================================================
// 6. CUB DeviceRadixSort
// ============================================================
// SortKeys / SortPairs(temp, bytes, keys_in, keys_out, [vals_in, vals_out,] n,
//   begin_bit, end_bit): the tuned onesweep implementation. Floats are
//   handled natively (it applies the same ordered-key transform).


// ============================================================
// HOST HELPERS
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

struct Result {
    std::string name;
    float       ms;
    int         passes;
    double      bytes_per_key;    // approximate DRAM traffic of the whole sort
    bool        ok;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int N = (1 << 24) + 3;
    const int tiles = (N + TILE - 1) / TILE;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d keys, %d tiles of %d\n\n", N, tiles, TILE);

    // ---------------- Data + references ----------------
    std::vector<unsigned> h_keys(N), h_small(N), h_fbits(N);
    {
        uint32_t s = 12345u;
        for (int i = 0; i < N; ++i) {
            s = s * 1664525u + 1013904223u; h_keys[i] = s ^ (s >> 13) * 2654435761u;
            h_small[i] = h_keys[i] & 0xFFFFu;                                    // 16-bit keys
            const float f = (static_cast<float>(s >> 8) / 16777216.0f) * 2000.0f - 1000.0f;   // [-1000, 1000)
            std::memcpy(&h_fbits[i], &f, 4);
        }
    }
    std::vector<unsigned> ref_keys = h_keys, ref_small = h_small;
    std::sort(ref_keys.begin(), ref_keys.end());
    std::sort(ref_small.begin(), ref_small.end());
    std::vector<unsigned> ref_f = h_fbits;                    // sort floats by value, keep bit patterns
    std::sort(ref_f.begin(), ref_f.end(), [](unsigned a, unsigned b) { return float_to_key(a) < float_to_key(b); });

    // ---------------- Buffers ----------------
    unsigned *d_src = nullptr, *d_a = nullptr, *d_b = nullptr;
    int *d_va = nullptr, *d_vb = nullptr, *d_vsrc = nullptr;
    int *d_zero = nullptr, *d_zpos = nullptr, *d_counts = nullptr, *d_offsets = nullptr, *d_ghist = nullptr, *d_gstart = nullptr;
    unsigned long long* d_status = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, N * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&d_a,   N * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&d_b,   N * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&d_va,  N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_vb,  N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_vsrc, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_zero, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_zpos, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_counts,  256 * tiles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_offsets, 256 * tiles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_ghist,  4 * 256 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_gstart, 4 * 256 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_status, static_cast<size_t>(tiles) * 256 * sizeof(unsigned long long)));
    unsigned* d_counter = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_counter), g_tile_counter));
    {
        std::vector<int> iota(N);
        for (int i = 0; i < N; ++i) iota[i] = i;
        CUDA_CHECK(cudaMemcpy(d_vsrc, iota.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    }

    // CUB temp (max over all calls used below)
    size_t cb1 = 0, cb2 = 0, cb3 = 0, cb4 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, cb1, d_zero, d_zpos, N));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, cb2, d_counts, d_offsets, 256 * tiles));
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, cb3, d_a, d_b, N));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, cb4, d_a, d_b, d_va, d_vb, N));
    const size_t cub_bytes = std::max({cb1, cb2, cb3, cb4});
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, bit_scatter, BLOCK, 0));
    const int G_EW = std::max(1, numSMs * perSM);

    // Every sort starts from a fresh copy of the input in d_a and returns the
    // buffer that holds the result (ping-pong between d_a and d_b).
    auto load_input = [&](const std::vector<unsigned>& h) {
        CUDA_CHECK(cudaMemcpy(d_src, h.data(), N * sizeof(unsigned), cudaMemcpyHostToDevice));
    };
    auto fresh = [&]() { CUDA_CHECK(cudaMemcpyAsync(d_a, d_src, N * sizeof(unsigned), cudaMemcpyDeviceToDevice)); };

    // ---- 1. one bit at a time ----
    auto sort_1bit = [&]() -> unsigned* {
        fresh();
        unsigned *in = d_a, *out = d_b;
        for (int bit = 0; bit < 32; ++bit) {
            bit_flags<<<G_EW, BLOCK>>>(in, d_zero, N, bit);
            size_t b = cub_bytes;
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub, b, d_zero, d_zpos, N));
            bit_scatter<<<G_EW, BLOCK>>>(in, out, d_zero, d_zpos, N);
            std::swap(in, out);
        }
        return in;
    };

    // ---- 2/3/4. reduce-then-scan digit sort ----
    auto sort_digits = [&](int bits, bool stage) -> unsigned* {
        fresh();
        unsigned *in = d_a, *out = d_b;
        const int bins = 1 << bits, passes = 32 / bits;
        for (int p = 0; p < passes; ++p) {
            const int shift = p * bits;
            size_t b = cub_bytes;
            if (bits == 4) {
                tile_histogram<16, false><<<tiles, BLOCK>>>(in, d_counts, N, shift, tiles);
                CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub, b, d_counts, d_offsets, bins * tiles));
                if (stage) tile_scatter<16, true,  false, false><<<tiles, BLOCK>>>(in, out, d_offsets, N, shift, tiles);
                else       tile_scatter<16, false, false, false><<<tiles, BLOCK>>>(in, out, d_offsets, N, shift, tiles);
            } else {
                tile_histogram<256, false><<<tiles, BLOCK>>>(in, d_counts, N, shift, tiles);
                CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub, b, d_counts, d_offsets, bins * tiles));
                tile_scatter<256, true, false, false><<<tiles, BLOCK>>>(in, out, d_offsets, N, shift, tiles);
            }
            std::swap(in, out);
        }
        return in;
    };

    // ---- 5/7/8/9. onesweep ----
    // values: carry d_vsrc -> result values; is_float: input holds float bits.
    int* vals_result = nullptr;
    auto sort_onesweep = [&](int passes, bool values, bool is_float) -> unsigned* {
        fresh();
        unsigned *in = d_a, *out = d_b;
        int *vin = d_vsrc, *vout = d_va;
        CUDA_CHECK(cudaMemsetAsync(d_ghist, 0, 4 * 256 * sizeof(int)));
        if (is_float) global_histograms<true ><<<G_EW, BLOCK>>>(in, d_ghist, N, passes);
        else          global_histograms<false><<<G_EW, BLOCK>>>(in, d_ghist, N, passes);
        global_starts<<<passes, BLOCK>>>(d_ghist, d_gstart);
        for (int p = 0; p < passes; ++p) {
            CUDA_CHECK(cudaMemsetAsync(d_status, 0, static_cast<size_t>(tiles) * 256 * sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemsetAsync(d_counter, 0, sizeof(unsigned)));
            const bool fin = is_float && p == 0, fout = is_float && p == passes - 1;
            if (values) {
                onesweep_pass<true, false, false><<<tiles, BLOCK>>>(in, out, vin, vout, d_gstart, d_status, N, p);
            } else if (fin && fout) {
                onesweep_pass<false, true, true ><<<tiles, BLOCK>>>(in, out, nullptr, nullptr, d_gstart, d_status, N, p);
            } else if (fin) {
                onesweep_pass<false, true, false><<<tiles, BLOCK>>>(in, out, nullptr, nullptr, d_gstart, d_status, N, p);
            } else if (fout) {
                onesweep_pass<false, false, true><<<tiles, BLOCK>>>(in, out, nullptr, nullptr, d_gstart, d_status, N, p);
            } else {
                onesweep_pass<false, false, false><<<tiles, BLOCK>>>(in, out, nullptr, nullptr, d_gstart, d_status, N, p);
            }
            std::swap(in, out);
            if (values) { vin = vout; vout = (vout == d_va) ? d_vb : d_va; }
        }
        vals_result = vin;
        return in;
    };

    // ---- 6. CUB ----
    auto sort_cub = [&](int end_bit) -> unsigned* {
        fresh();
        size_t b = cub_bytes;
        CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_cub, b, d_a, d_b, N, 0, end_bit));
        return d_b;
    };
    auto sort_cub_pairs = [&]() -> unsigned* {
        fresh();
        size_t b = cub_bytes;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_cub, b, d_a, d_b, d_vsrc, d_va, N));
        vals_result = d_va;
        return d_b;
    };
    auto sort_cub_float = [&]() -> unsigned* {
        fresh();
        size_t b = cub_bytes;
        CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_cub, b, reinterpret_cast<float*>(d_a), reinterpret_cast<float*>(d_b), N));
        return d_b;
    };

    // ---------------- Validation ----------------
    std::vector<unsigned> h_out(N);
    std::vector<int> h_vals(N);
    auto check_keys = [&](unsigned* d_res, const std::vector<unsigned>& ref) {
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_res, N * sizeof(unsigned), cudaMemcpyDeviceToHost));
        return std::memcmp(h_out.data(), ref.data(), N * sizeof(unsigned)) == 0;
    };
    // pairs: keys sorted, every value points at an input key equal to it, and
    // equal keys keep increasing values (stability).
    auto check_pairs = [&](unsigned* d_res, const std::vector<unsigned>& in_keys, const std::vector<unsigned>& ref) {
        if (!check_keys(d_res, ref)) return false;
        CUDA_CHECK(cudaMemcpy(h_vals.data(), vals_result, N * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; ++i) {
            if (h_vals[i] < 0 || h_vals[i] >= N || in_keys[h_vals[i]] != h_out[i]) return false;
            if (i > 0 && h_out[i] == h_out[i - 1] && h_vals[i] < h_vals[i - 1]) return false;
        }
        return true;
    };

    std::vector<Result> results;
    auto add = [&](const char* name, int passes, double bpk, const std::vector<unsigned>& input,
                   const std::function<unsigned*()>& sorter, const std::function<bool(unsigned*)>& check) {
        load_input(input);
        CUDA_CHECK(cudaMemset(d_b, 0xFF, N * sizeof(unsigned)));
        unsigned* res = sorter();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool ok = check(res);
        const float ms = benchmark([&]() { sorter(); });
        results.push_back({name, ms, passes, bpk, ok});
    };
    auto keys_ok  = [&](unsigned* r) { return check_keys(r, ref_keys); };

    add("1. 1-bit split (flags|scan|scatter)",   32, 32 * 28.0, h_keys, sort_1bit,                                  keys_ok);
    add("2. 4-bit, direct scatter",              8,  8 * 12.0,  h_keys, [&]() { return sort_digits(4, false); },    keys_ok);
    add("3. 4-bit + shared-memory local sort",   8,  8 * 12.0,  h_keys, [&]() { return sort_digits(4, true); },     keys_ok);
    add("4. 8-bit + local sort",                 4,  4 * 12.0,  h_keys, [&]() { return sort_digits(8, true); },     keys_ok);
    add("5. Onesweep (8-bit, look-back/digit)",  4,  4 + 4 * 8.0, h_keys, [&]() { return sort_onesweep(4, false, false); }, keys_ok);
    add("6. CUB DeviceRadixSort::SortKeys",      4,  4 + 4 * 8.0, h_keys, [&]() { return sort_cub(32); },           keys_ok);
    add("7a. Key-value pairs: onesweep",         4,  4 + 4 * 16.0, h_keys, [&]() { return sort_onesweep(4, true, false); },
        [&](unsigned* r) { return check_pairs(r, h_keys, ref_keys); });
    add("7b. Key-value pairs: CUB SortPairs",    4,  4 + 4 * 16.0, h_keys, sort_cub_pairs,
        [&](unsigned* r) { return check_pairs(r, h_keys, ref_keys); });
    add("8a. Float keys: onesweep (fused xform)", 4, 4 + 4 * 8.0, h_fbits, [&]() { return sort_onesweep(4, false, true); },
        [&](unsigned* r) { return check_keys(r, ref_f); });
    add("8b. Float keys: CUB",                   4,  4 + 4 * 8.0, h_fbits, sort_cub_float,
        [&](unsigned* r) { return check_keys(r, ref_f); });
    add("9a. 16-bit keys: onesweep, 2 passes",   2,  4 + 2 * 8.0, h_small, [&]() { return sort_onesweep(2, false, false); },
        [&](unsigned* r) { return check_keys(r, ref_small); });
    add("9b. 16-bit keys: CUB end_bit = 16",     2,  4 + 2 * 8.0, h_small, [&]() { return sort_cub(16); },
        [&](unsigned* r) { return check_keys(r, ref_small); });

    // ---------------- Results table ----------------
    std::printf("%-42s %10s %10s %7s %10s %8s  %s\n", "Strategy", "ms", "Mkeys/s", "passes", "B/key", "GB/s", "check");
    std::printf("%s\n", std::string(104, '-').c_str());
    bool all_ok = true;
    for (size_t i = 0; i < results.size(); ++i) {
        const Result& r = results[i];
        std::printf("%-42s %10.3f %10.1f %7d %10.0f %8.1f  %s\n", r.name.c_str(), r.ms, N / (r.ms * 1e-3) / 1e6,
                    r.passes, r.bytes_per_key, r.bytes_per_key * N / (r.ms * 1e-3) / 1e9, r.ok ? "OK" : "FAIL");
        if (r.name.rfind("6.", 0) == 0) std::printf("%s\n", std::string(104, '-').c_str());
        all_ok = all_ok && r.ok;
    }
    std::printf("\nB/key = approximate DRAM traffic of the whole sort; GB/s = that traffic / time.\n");
    std::printf("Times include copying the input into the work buffer (4 B read + 4 B write per key).\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_va)); CUDA_CHECK(cudaFree(d_vb)); CUDA_CHECK(cudaFree(d_vsrc));
    CUDA_CHECK(cudaFree(d_zero)); CUDA_CHECK(cudaFree(d_zpos)); CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_offsets)); CUDA_CHECK(cudaFree(d_ghist)); CUDA_CHECK(cudaFree(d_gstart));
    CUDA_CHECK(cudaFree(d_status)); CUDA_CHECK(cudaFree(d_cub));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — RADIX SORT
// ============================================================================
//
//  #   | Strategy                 | Digit | Passes | Per pass                              | B/key (total) | Use when
//  ----+--------------------------+-------+--------+---------------------------------------+---------------+------------------------------
//  1   | 1-bit split              | 1 bit | 32     | flags, CUB scan, scatter              | ~900          | learning the partition idea
//  2   | 4-bit, direct scatter    | 4     | 8      | histogram, scan, ranked scatter       | ~96           | learning
//  3   | 4-bit + local sort       | 4     | 8      | + shared-memory sort, coalesced write | ~96           | small digit counts
//  4   | 8-bit + local sort       | 8     | 4      | 256 buckets, match_any ranking        | ~48           | no inter-block sync wanted
//  5   | onesweep                 | 8     | 4      | 1 histogram read + single pass/digit  | ~36           | hand-written best
//  6   | CUB SortKeys             | 8*    | 4      | tuned onesweep                        | ~36           | real code
//  7   | key-value pairs          | 8     | 4      | payload staged and written with keys  | ~68           | argsort, sort by key
//  8   | float keys               | 8     | 4      | ordered-key xform in pass 0 / last    | ~36           | float data (no extra passes)
//  9   | 16-bit keys              | 8     | 2      | end_bit = 16                          | ~20           | small key ranges: fewer passes
//
//  THE LESSONS (what Radix Sort adds — the summary of the Scan pattern):
//    1. A sort pass = histogram + exclusive scan + STABLE ranked scatter.
//    2. Rank many classes at once: __match_any_sync + popc, warp counts in
//       shared memory, digit-major global offsets.
//    3. Fewer passes beat cheaper passes (8-bit digits): every pass moves all
//       the keys.
//    4. Sort locally in shared memory before writing: scattered writes become
//       coalesced runs.
//    5. Onesweep = Prefix Sum's decoupled look-back, 256 of them in parallel,
//       plus all histograms in one read: the minimum traffic.
//    6. Payloads double the traffic; float keys cost nothing extra (fused
//       transform); small key ranges need fewer passes (end_bit).
// ============================================================================
