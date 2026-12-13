// ============================================================================
//  VARIABLE-LENGTH OUTPUT ALLOCATION — OPTIMIZATION STRATEGIES (Scan pattern)
// ============================================================================
//  Each input i produces cnt[i] outputs (0, 1, 2, ... any number). All outputs
//  must be packed in ONE array, in input order:
//      cnt    = [3, 0, 2, 1]
//      offset = [0, 3, 3, 5]          <- exclusive prefix sum of cnt
//      out    = [a0 a1 a2 | c0 c1 | d0]    total = 6
//  Here output (i, j) = the j-th output of input i is encoded as i*512 + j,
//  exactly like torch.repeat_interleave(arange(N), cnt) with the j added.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo variable_length_output_optimized.cu -o varlen
//  Run:     ./varlen
//
//  Where it is used: torch.repeat_interleave, graph frontier expansion (each
//  vertex emits its neighbours), sparse matrix construction, particle
//  emission, mesh generation (marching cubes: 0-5 triangles per cell),
//  ragged batches, tokenization (variable tokens per word), MoE dispatch.
//
//  What is NEW compared with Stream Compaction:
//
//    1. COUNT -> EXCLUSIVE SCAN -> WRITE. Compaction is the special case
//       cnt in {0, 1}. Here each input owns a RANGE [offset[i], offset[i]+cnt[i]).
//
//    2. THE TOTAL SIZE IS ONLY KNOWN AFTER THE SCAN. The output must be
//       allocated: either read the total back to the host (a sync), or use a
//       known upper bound, or keep the total on the device for the next
//       kernel. (Here the buffer is sized once for the test.)
//
//    3. LOAD IMBALANCE. "One thread per input" is natural, but with SKEWED
//       counts (most inputs emit 0-1 outputs, a few emit hundreds) one thread
//       writes 300 values while its 31 warp-mates idle. The fix is to assign
//       work per OUTPUT instead of per input:
//         - output-centric: one thread per output, binary search for its input;
//         - merge path: split the merged sequence (inputs + outputs) into equal
//           chunks; every thread does EXACTLY the same amount of work.
//
//  Strategy list:
//   BASIC
//     1. One thread, sequential                          (ordered)
//     2. atomicAdd allocation per input                  (UNORDERED ranges)
//     3. Warp-aggregated allocation (warp scan + 1 atomic per warp)   (UNORDERED)
//     4. Scan (CUB) + one thread per input writes its range           (ordered)
//   ADVANCED
//     5. Single pass: scan fused with the writes (decoupled look-back)
//     6. Output-centric: one thread per OUTPUT + binary search in the offsets
//     7. Merge-path load-balanced search: equal work per thread
//   COMBINED
//     8. Skew sweep: uniform counts vs skewed counts (load imbalance)
//     9. Full combined: single-pass offsets (no library) + merge-path write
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
constexpr int ITEMS = 8;                         // inputs per thread (strategy 5) / diagonal steps (7)
constexpr int TILE  = BLOCK * ITEMS;             // 2048 inputs per tile
constexpr unsigned FULL_MASK = 0xffffffffu;

// Output (i, j) -> i * 512 + j   (i < 2^22, j < 512: fits in 32 bits)
__host__ __device__ __forceinline__ unsigned enc(int i, int j) { return static_cast<unsigned>(i) * 512u + static_cast<unsigned>(j); }

// int indices: N inputs and T outputs below 2^31.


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

// Exclusive block scan of one int per thread; 'total' = block sum.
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
// How it works: <<<1,1>>>: for every input, write its cnt[i] outputs at a
//   running position.
// Advantages: the definition of the correct result.
// Disadvantages: one thread.

__global__ void varlen_sequential(const int* __restrict__ cnt, unsigned* __restrict__ out,
                                  int* __restrict__ total, int n)
{
    int pos = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < cnt[i]; ++j) out[pos++] = enc(i, j);
    *total = pos;
}


// ============================================================
// 2. atomicAdd ALLOCATION PER INPUT (UNORDERED)
// ============================================================
// How it works: thread i reserves its range with one atomic:
//   start = atomicAdd(total, cnt[i]); then writes out[start .. start+cnt-1].
// Advantages:
//   - One kernel, no scan; each input's outputs are contiguous.
// Disadvantages:
//   - The RANGES come in random order (output differs run to run).
//   - One atomic per input on one address.
//   - Load imbalance with skewed counts (thread per input).

__global__ void varlen_atomic(const int* __restrict__ cnt, unsigned* __restrict__ out,
                              int* __restrict__ total, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = cnt[i];
    if (c == 0) return;
    const int start = atomicAdd(total, c);
    for (int j = 0; j < c; ++j) out[start + j] = enc(i, j);
}


// ============================================================
// 3. WARP-AGGREGATED ALLOCATION (UNORDERED)
// ============================================================
// How it works: per warp step, an inclusive warp scan of the 32 counts
//   (__shfl_up_sync) gives every lane its offset INSIDE the warp and the warp
//   total; lane 0 does ONE atomicAdd(total, warp_total) and broadcasts the
//   base; lane k writes at base + (exclusive offset of k).
// Advantages:
//   - 32x fewer atomics; inside a warp the ranges are in input order.
// Disadvantages:
//   - Warps still reserve in random order -> global order not preserved.
//   - Still thread-per-input load imbalance.

__global__ void __launch_bounds__(BLOCK)
varlen_warp_aggregated(const int* __restrict__ cnt, unsigned* __restrict__ out,
                       int* __restrict__ total, int n)
{
    const int lane   = threadIdx.x & 31;
    const int warpId = (blockIdx.x * BLOCK + threadIdx.x) >> 5;
    const int warps  = (BLOCK * gridDim.x) >> 5;
    for (int base_i = warpId * 32; base_i < n; base_i += warps * 32) {    // warp-uniform
        const int i    = base_i + lane;
        const int c    = (i < n) ? cnt[i] : 0;
        const int incl = warp_incl_scan(c);
        const int wtot = __shfl_sync(FULL_MASK, incl, 31);
        if (wtot == 0) continue;
        int base = 0;
        if (lane == 0) base = atomicAdd(total, wtot);
        base = __shfl_sync(FULL_MASK, base, 0);
        const int start = base + incl - c;
        for (int j = 0; j < c; ++j) out[start + j] = enc(i, j);
    }
}


// ============================================================
// 4. SCAN (CUB) + ONE THREAD PER INPUT WRITES ITS RANGE
// ============================================================
// How it works: CUB ExclusiveSum(cnt -> offset); then thread i writes
//   out[offset[i] + j] for j < cnt[i]. Total = offset[n-1] + cnt[n-1].
// Memory: scan read 4 + write 4, write pass read cnt 4 + offset 4, plus the
//   outputs: 16 B per input + 4 B per output.
// Advantages:
//   - ORDERED and deterministic; the textbook "count, scan, write".
// Disadvantages:
//   - An N-sized offset array; 2+ launches.
//   - LOAD IMBALANCE: the warp waits for its busiest thread; with skewed
//     counts most lanes idle while one writes hundreds of values, and the
//     writes of neighbouring lanes are far apart (poor coalescing).

__global__ void __launch_bounds__(BLOCK)
write_per_input(const int* __restrict__ cnt, const int* __restrict__ offset, unsigned* __restrict__ out,
                int* __restrict__ total, int n)
{
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += BLOCK * gridDim.x) {
        const int c = cnt[i], o = offset[i];
        for (int j = 0; j < c; ++j) out[o + j] = enc(i, j);
        if (i == n - 1) *total = o + c;
    }
}


// ============================================================
// 5 / 9a. SINGLE PASS: SCAN FUSED WITH THE WRITES (decoupled look-back)
// ============================================================
// How it works: dynamic tile id; each thread loads 8 CONSECUTIVE counts (two
//   int4 loads), scans them in registers, block_excl_scan of the thread
//   totals, look-back on the tile totals ({flag, sum} in one 64-bit word, as
//   in the Prefix Sum file); then:
//     MODE 0 (strategy 5): every thread writes the ranges of its 8 inputs.
//     MODE 1 (strategy 9a): every thread writes offset[i] for its 8 inputs
//                           (the offsets feed the merge-path writer).
//   The last tile stores the total.
// Memory (mode 0): read cnt once (4 B/input) + outputs: no offset array.
// Advantages:
//   - One kernel, ordered, minimum traffic for uniform counts.
// Disadvantages:
//   - Still thread-per-input writes: same imbalance as 4 when counts are
//     skewed (a thread owns 8 inputs -> even more work on one thread).

constexpr unsigned long long FLAG_AGG = 1ull, FLAG_PREFIX = 2ull;
__device__ unsigned int g_tile_counter = 0;

__device__ __forceinline__ void publish(unsigned long long* status, int tile, unsigned long long flag, int value)
{
    atomicExch(status + tile, (flag << 32) | static_cast<unsigned int>(value));
}

template <int MODE>
__global__ void __launch_bounds__(BLOCK)
varlen_single_pass(const int* __restrict__ cnt, unsigned* __restrict__ out, int* __restrict__ offset_out,
                   int* __restrict__ total_out, unsigned long long* __restrict__ status, int n)
{
    __shared__ int s_tile, s_prefix;
    if (threadIdx.x == 0) s_tile = static_cast<int>(atomicAdd(&g_tile_counter, 1u));
    __syncthreads();
    const int tile = s_tile, base = tile * TILE;
    const int first = base + threadIdx.x * ITEMS;

    int c[ITEMS];
    if (first + ITEMS <= n) {
        const int4 a = *reinterpret_cast<const int4*>(cnt + first);
        const int4 b = *reinterpret_cast<const int4*>(cnt + first + 4);
        c[0] = a.x; c[1] = a.y; c[2] = a.z; c[3] = a.w; c[4] = b.x; c[5] = b.y; c[6] = b.z; c[7] = b.w;
    } else {
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) c[k] = (first + k < n) ? cnt[first + k] : 0;
    }
    int local[ITEMS], run = 0;
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) { local[k] = run; run += c[k]; }
    int tile_total;
    const int thread_off = block_excl_scan(run, tile_total);

    if (threadIdx.x == 0) {
        int prefix = 0;
        if (tile > 0) {
            publish(status, tile, FLAG_AGG, tile_total);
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
        publish(status, tile, FLAG_PREFIX, prefix + tile_total);
        s_prefix = prefix;
        if (tile == static_cast<int>(gridDim.x) - 1) *total_out = prefix + tile_total;
    }
    __syncthreads();
    const int start = s_prefix + thread_off;

    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const int i = first + k;
        if (i >= n) break;
        const int o = start + local[k];
        if (MODE == 0) { for (int j = 0; j < c[k]; ++j) out[o + j] = enc(i, j); }
        else           { offset_out[i] = o; }
    }
}


// ============================================================
// 6. OUTPUT-CENTRIC: ONE THREAD PER OUTPUT + BINARY SEARCH
// ============================================================
// How it works: after the scan, thread j (one per OUTPUT) finds its input:
//   i = upper_bound(offset, j) - 1   (the last input whose range starts <= j)
//   then writes out[j] = enc(i, j - offset[i]).
//   Inputs with cnt = 0 share their offset with the next input; upper_bound
//   skips them automatically (it returns past all equal offsets).
// Memory: writes are perfectly COALESCED (consecutive threads write
//   consecutive outputs); the offset array (4N bytes) is read ~log2(N) times
//   per output, mostly from L2.
// Advantages:
//   - PERFECT load balance: every thread writes exactly one output, whatever
//     the skew. Simple code.
// Disadvantages:
//   - log2(N) = 22 dependent loads per output: latency-heavy; many threads of
//     a warp search the same region redundantly.

__global__ void __launch_bounds__(BLOCK)
write_output_centric(const int* __restrict__ offset, unsigned* __restrict__ out, int n, int total)
{
    for (int j = blockIdx.x * BLOCK + threadIdx.x; j < total; j += BLOCK * gridDim.x) {
        int lo = 0, hi = n;                               // upper_bound: first offset > j
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (offset[mid] <= j) lo = mid + 1; else hi = mid;
        }
        const int i = lo - 1;
        out[j] = enc(i, j - offset[i]);
    }
}


// ============================================================
// 7 / 9b. MERGE-PATH LOAD-BALANCED SEARCH
// ============================================================
// How it works: think of TWO sorted lists merged into one:
//   A = the input start offsets  offset[0..N-1]
//   B = the output indices        0..T-1
//   "Input i comes before output j if offset[i] <= j." Walking the merged
//   list of N + T items: an A-item means "move to the next input", a B-item
//   means "emit one output of the current input".
//   Every thread takes EXACTLY 8 consecutive items of the merged list
//   (a "diagonal" range). To know where to start, a binary search on the
//   diagonal d finds the split (i, j) with i + j = d:
//       smallest i in [max(0, d-T), min(d, N)] with offset[i] > d - i - 1
//   then the thread walks its 8 items:
//       if (i < N && offset[i] <= j)  i++                       (consume input)
//       else                          out[j] = enc(i-1, j - offset[i-1]); j++
// Memory: one binary search per THREAD (not per output); a thread's outputs
//   are consecutive.
// Advantages:
//   - Perfect balance like 6, with 8x fewer searches; inputs with zero
//     outputs cost one step each (they are items of the merged list too).
//   - The technique behind ModernGPU's load-balancing search and CUB's
//     segmented algorithms; it also balances SpMV over skewed rows.
// Disadvantages:
//   - Trickier indexing; writes are 8-element runs per thread (partly
//     coalesced; a block-level version stages them in shared memory).

__global__ void __launch_bounds__(BLOCK)
write_merge_path(const int* __restrict__ offset, unsigned* __restrict__ out, int n, int total)
{
    const long long merged = static_cast<long long>(n) + total;
    const long long d0 = (static_cast<long long>(blockIdx.x) * BLOCK + threadIdx.x) * ITEMS;
    if (d0 >= merged) return;

    long long lo = d0 > total ? d0 - total : 0;
    long long hi = d0 < n ? d0 : n;
    while (lo < hi) {                                     // split of diagonal d0
        const long long mid = (lo + hi) >> 1;
        if (offset[mid] <= d0 - mid - 1) lo = mid + 1; else hi = mid;
    }
    int i = static_cast<int>(lo);
    int j = static_cast<int>(d0 - lo);

    #pragma unroll
    for (int step = 0; step < ITEMS; ++step) {
        if (static_cast<long long>(i) + j >= merged) break;
        if (i < n && (j >= total || offset[i] <= j)) {
            ++i;                                          // A-item: next input starts at or before j
        } else {
            out[j] = enc(i - 1, j - offset[i - 1]);       // B-item: output j of input i-1
            ++j;
        }
    }
}


// ============================================================
// 8 / 9 — see the host code
// ============================================================
//  8. Skew sweep: strategies 4, 5, 6, 7, 9 on UNIFORM counts (0..7) and on
//     SKEWED counts (99%: 0 or 1 output; 1%: 300 outputs). Thread-per-input
//     methods slow down on skew; output-balanced methods do not.
//  9. Full combined: 9a single-pass offsets (no library) + 9b merge-path.


// ============================================================
// HOST HELPERS
// ============================================================

static void make_counts(std::vector<int>& c, bool skewed, uint32_t seed)
{
    uint32_t s = seed;
    for (int& v : c) {
        s = s * 1664525u + 1013904223u;
        const uint32_t r = s >> 8;
        if (!skewed) v = static_cast<int>(r & 7u);                       // 0..7, mean 3.5
        else         v = (r % 100u == 0u) ? 300 : ((r >> 8) % 4u == 0u ? 1 : 0);   // 1%: 300, else 0/1
    }
}

static void cpu_reference(const std::vector<int>& cnt, std::vector<unsigned>& out)
{
    out.clear();
    for (int i = 0; i < static_cast<int>(cnt.size()); ++i)
        for (int j = 0; j < cnt[i]; ++j) out.push_back(enc(i, j));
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


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int N = (1 << 22) + 3;                                 // inputs

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    // ---------------- Data: uniform and skewed counts ----------------
    std::vector<int> h_uni(N), h_skew(N);
    make_counts(h_uni, false, 12345u);
    make_counts(h_skew, true, 777u);
    std::vector<unsigned> ref_uni, ref_skew;
    cpu_reference(h_uni, ref_uni);
    cpu_reference(h_skew, ref_skew);
    const int T_uni = static_cast<int>(ref_uni.size()), T_skew = static_cast<int>(ref_skew.size());
    const int T_max = std::max(T_uni, T_skew);

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d inputs. Uniform counts 0..7 -> %d outputs; skewed (1%% emit 300) -> %d outputs\n\n",
                N, T_uni, T_skew);

    int *d_uni = nullptr, *d_skew = nullptr, *d_off = nullptr, *d_total = nullptr;
    unsigned* d_out = nullptr;
    unsigned long long* d_status = nullptr;
    const int tiles = (N + TILE - 1) / TILE;
    CUDA_CHECK(cudaMalloc(&d_uni,  N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_skew, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_off,  N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_total, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(T_max) * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&d_status, tiles * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemcpy(d_uni,  h_uni.data(),  N * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_skew, h_skew.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    unsigned* d_counter = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_counter), g_tile_counter));

    size_t cub_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, cub_bytes, d_uni, d_off, N));
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    const int G_WA = occupancy_grid(varlen_warp_aggregated, numSMs);
    const int G_WR = occupancy_grid(write_per_input, numSMs);
    const int G_OC = occupancy_grid(write_output_centric, numSMs);

    // ---------------- Launchers (cnt pointer + total outputs) ----------------
    auto scan_cub = [&](const int* cnt) {
        size_t b = cub_bytes;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub, b, cnt, d_off, N));
    };
    auto single_pass = [&](int mode, const int* cnt) {
        CUDA_CHECK(cudaMemsetAsync(d_status, 0, tiles * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemsetAsync(d_counter, 0, sizeof(unsigned)));
        if (mode == 0) varlen_single_pass<0><<<tiles, BLOCK>>>(cnt, d_out, d_off, d_total, d_status, N);
        else           varlen_single_pass<1><<<tiles, BLOCK>>>(cnt, d_out, d_off, d_total, d_status, N);
    };
    auto merge_grid = [&](int T) {
        const long long threads = (static_cast<long long>(N) + T + ITEMS - 1) / ITEMS;
        return static_cast<int>((threads + BLOCK - 1) / BLOCK);
    };
    auto set_total = [&](int T) { CUDA_CHECK(cudaMemcpyAsync(d_total, &T, sizeof(int), cudaMemcpyHostToDevice)); };

    // Each strategy: run(cnt, T). T (total outputs) is known to the host here;
    // a real pipeline reads it back or keeps it on the device (see the notes).
    struct Strategy {
        const char* name;
        bool        ordered;
        double      bytes_in, bytes_out;            // traffic per input / per output
        std::function<void(const int*, int)> run;
    };
    std::vector<Strategy> strategies = {
        {"1. One thread, sequential", true, 4, 4, [&](const int* c, int) {
            varlen_sequential<<<1, 1>>>(c, d_out, d_total, N); }},
        {"2. atomicAdd per input", false, 4, 4, [&](const int* c, int) {
            CUDA_CHECK(cudaMemsetAsync(d_total, 0, sizeof(int)));
            varlen_atomic<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(c, d_out, d_total, N); }},
        {"3. Warp-aggregated allocation", false, 4, 4, [&](const int* c, int) {
            CUDA_CHECK(cudaMemsetAsync(d_total, 0, sizeof(int)));
            varlen_warp_aggregated<<<G_WA, BLOCK>>>(c, d_out, d_total, N); }},
        {"4. CUB scan + thread per input", true, 16, 4, [&](const int* c, int) {
            scan_cub(c);
            write_per_input<<<G_WR, BLOCK>>>(c, d_off, d_out, d_total, N); }},
        {"5. Single pass, scan fused with writes", true, 4, 4, [&](const int* c, int) {
            single_pass(0, c); }},
        {"6. Output-centric + binary search", true, 12, 4, [&](const int* c, int T) {
            scan_cub(c);
            write_output_centric<<<G_OC, BLOCK>>>(d_off, d_out, N, T);
            set_total(T); }},
        {"7. Merge-path load-balanced", true, 12, 4, [&](const int* c, int T) {
            scan_cub(c);
            write_merge_path<<<merge_grid(T), BLOCK>>>(d_off, d_out, N, T);
            set_total(T); }},
        {"9. Full combined: 1-pass offsets + merge path", true, 12, 4, [&](const int* c, int T) {
            single_pass(1, c);
            write_merge_path<<<merge_grid(T), BLOCK>>>(d_off, d_out, N, T); }},
    };

    // ---------------- Validation ----------------
    std::vector<unsigned> h_out(T_max);
    auto validate = [&](bool ordered, const std::vector<unsigned>& ref) {
        int t = 0;
        CUDA_CHECK(cudaMemcpy(&t, d_total, sizeof(int), cudaMemcpyDeviceToHost));
        if (t != static_cast<int>(ref.size())) return std::string("FAIL total");
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, t * sizeof(unsigned), cudaMemcpyDeviceToHost));
        if (std::memcmp(h_out.data(), ref.data(), t * sizeof(unsigned)) == 0) return std::string("OK ordered");
        if (ordered) return std::string("FAIL");
        std::vector<unsigned> a(h_out.begin(), h_out.begin() + t);
        std::sort(a.begin(), a.end());                         // ref is already sorted (i*512 + j)
        return a == ref ? std::string("OK random") : std::string("FAIL");
    };

    // ---------------- Run: both distributions (the skew sweep = strategy 8) ----------------
    struct Row { std::string name; float ms[2]; double gbs[2]; std::string chk[2]; };
    std::vector<Row> table;
    bool all_ok = true;
    for (const Strategy& st : strategies) {
        Row row{st.name, {0, 0}, {0, 0}, {"", ""}};
        for (int d = 0; d < 2; ++d) {
            const int* cnt = d == 0 ? d_uni : d_skew;
            const int  T   = d == 0 ? T_uni : T_skew;
            const std::vector<unsigned>& ref = d == 0 ? ref_uni : ref_skew;
            CUDA_CHECK(cudaMemset(d_out, 0xFF, static_cast<size_t>(T_max) * sizeof(unsigned)));
            CUDA_CHECK(cudaMemset(d_total, 0xFF, sizeof(int)));
            st.run(cnt, T);
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            row.chk[d] = validate(st.ordered, ref);
            all_ok = all_ok && row.chk[d].rfind("OK", 0) == 0;
            row.ms[d]  = benchmark([&]() { st.run(cnt, T); });
            row.gbs[d] = (st.bytes_in * N + st.bytes_out * T) / (row.ms[d] * 1e-3) / 1e9;
        }
        table.push_back(row);
    }

    // ---------------- Results table ----------------
    std::printf("%-46s | %-32s | %-32s | %s\n", "Strategy", "UNIFORM counts (0..7)", "SKEWED counts (1% x 300)", "skew");
    std::printf("%-46s | %9s %8s %13s | %9s %8s %13s | %s\n", "", "ms", "GB/s", "check", "ms", "GB/s", "check", "slowdown");
    std::printf("%s\n", std::string(142, '-').c_str());
    for (const Row& r : table)
        std::printf("%-46s | %9.4f %8.1f %13s | %9.4f %8.1f %13s | %6.2fx\n",
                    r.name.c_str(), r.ms[0], r.gbs[0], r.chk[0].c_str(), r.ms[1], r.gbs[1], r.chk[1].c_str(),
                    (r.ms[1] / T_skew) / (r.ms[0] / T_uni));
    std::printf("\nGB/s = this method's traffic (per input + per output) / time. 'skew slowdown' = time per output,\n"
                "skewed / uniform: ~1x means balanced, >> 1x means load imbalance.\n");
    std::printf("%s\n", all_ok ? "All strategies correct on both distributions." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_uni)); CUDA_CHECK(cudaFree(d_skew)); CUDA_CHECK(cudaFree(d_off));
    CUDA_CHECK(cudaFree(d_total)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_status));
    CUDA_CHECK(cudaFree(d_cub));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — VARIABLE-LENGTH OUTPUT ALLOCATION
// ============================================================================
//
//  #  | Strategy                  | Work assignment     | Order   | Traffic (per in / per out) | Skew-proof | Use when
//  ---+---------------------------+---------------------+---------+----------------------------+------------+------------------------------
//  1  | sequential                | one thread          | ordered | 4 / 4                      | —          | reference
//  2  | atomic per input          | thread per input    | RANDOM  | 4 / 4                      | no         | order irrelevant, uniform
//  3  | warp-aggregated           | thread per input    | RANDOM  | 4 / 4                      | no         | order irrelevant (queues)
//  4  | CUB scan + per input      | thread per input    | ordered | 16 / 4                     | no         | uniform, small counts
//  5  | single pass fused         | 8 inputs per thread | ordered | 4 / 4                      | no         | uniform counts: fastest
//  6  | output-centric search     | thread per OUTPUT   | ordered | 12 / 4 (+ L2 searches)     | YES        | skewed, simple code
//  7  | merge path                | 8 merged items/thr  | ordered | 12 / 4                     | YES        | skewed: DEFAULT
//  9  | 1-pass offsets + merge    | as 7, no library    | ordered | 12 / 4                     | YES        | full hand-written pipeline
//
//  ALLOCATION (the total is known only after the scan):
//    - read the total back to the host, then cudaMalloc: exact, but a SYNC;
//    - allocate an upper bound (N x max count) once and reuse: no sync,
//      wastes memory;
//    - keep the total on the device and pass a pointer to the next kernel
//      (it launches enough threads and checks j < *total): no sync, no waste.
//
//  THE LESSONS (what variable-length outputs add):
//    1. Count -> exclusive scan -> write: offsets give ordered, packed ranges.
//    2. Thread-per-input is natural but IMBALANCED under skew: a warp is as
//       slow as its busiest lane.
//    3. Balance by OUTPUT: binary search per output (simple) or merge path
//       (one search per thread, equal work per thread, zero-length inputs
//       handled for free).
//    4. Merge path is a general tool: any "many producers of different sizes"
//       problem (SpMV on skewed rows, graph expansion, segmented ops).
// ============================================================================
