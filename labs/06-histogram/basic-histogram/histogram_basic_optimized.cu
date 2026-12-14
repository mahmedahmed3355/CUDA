// ============================================================================
//  BASIC HISTOGRAM (8-bit data, 256 bins) — OPTIMIZATION STRATEGIES
// ============================================================================
//  hist[v] = number of input bytes equal to v,  v in 0..255
//
//  A histogram is a SCATTER with an ADD: the address each thread writes
//  depends on the data. Two consequences drive every strategy below:
//    1. Atomics are required (two threads may hit the same bin at once).
//    2. CONTENTION: when many threads hit the SAME bin at the SAME time,
//       their atomics serialize. The worse the data (dark images, constant
//       regions, few distinct values), the slower a naive kernel gets.
//  The cure is PRIVATIZATION: give each block (or warp, or thread) its own
//  copy of the histogram, update it cheaply, merge the copies at the end.
//
//  Minimum traffic: read N bytes (+ 1 KB of output). A well-built kernel is
//  limited by DRAM bandwidth; a contended one by atomic throughput.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_basic_optimized.cu -o hist_basic
//  Run:     ./hist_basic
//
//  Strategy list:
//   BASIC
//     1. One thread, sequential
//     2. Global atomics: one atomicAdd per byte on the global histogram
//     3. Shared-memory privatization: a private histogram per block, merged at the end
//     4. + grid-stride loop: as many blocks as fit on the GPU (fewer merges)
//   ADVANCED
//     5. Per-warp sub-histograms: 8 private copies per block (less contention inside the block)
//     6. Replicated, interleaved copies: copy = lane % 8, laid out so copies sit in different banks
//     7. Warp aggregation: __match_any_sync groups lanes with the same value, one atomic per group
//     8. Run aggregation in registers: count runs of equal consecutive bytes before any atomic
//     9. Vectorized: 16 bytes per uint4 load + per-warp sub-histograms
//    10. Two-level merge without global atomics (deterministic): partials + a reduce kernel
//    11. CUB DeviceHistogram::HistogramEven
//   COMBINED
//    12. Best combination: uint4 loads + per-warp copies + run aggregation
//    13. Data sweep: uniform noise / smooth image / constant image (the contention test)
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

constexpr int BINS  = 256;
constexpr int BLOCK = 256;
constexpr int WARPS = BLOCK / 32;
constexpr int REPL  = 8;                        // strategy 6: copies per block
constexpr unsigned FULL_MASK = 0xffffffffu;


// ============================================================
// 1. ONE THREAD, SEQUENTIAL
// ============================================================
// Definition: the CPU loop on one GPU thread. Idea: the reference.

__global__ void h_sequential(const uint8_t* __restrict__ in, unsigned* __restrict__ hist, size_t n)
{
    for (size_t i = 0; i < n; ++i) hist[in[i]]++;
}


// ============================================================
// 2. GLOBAL ATOMICS
// ============================================================
// Definition: one thread per byte, atomicAdd on the global histogram.
// Idea: the simplest correct parallel histogram.
// What it does: N atomics on only 256 addresses; they are resolved in L2.
// Advantages: one line of code; fine when values are spread out.
// Disadvantages: on a constant image every atomic hits ONE address -> fully
//   serialized; even uniform data puts 256 addresses under 2^26 updates.

__global__ void __launch_bounds__(BLOCK)
h_global(const uint8_t* __restrict__ in, unsigned* __restrict__ hist, size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i < n) atomicAdd(&hist[in[i]], 1u);
}


// ============================================================
// 3 / 4. SHARED-MEMORY PRIVATIZATION (+ GRID-STRIDE)
// ============================================================
// Definition: each block keeps its own 256-bin histogram in shared memory;
//   threads update it with shared atomics; at the end each thread adds one
//   bin of the block's histogram to the global one.
// Idea: shared atomics are much faster than global ones, and contention is
//   limited to one block. Global atomics drop from N to 256 per block.
// 3 = one byte per thread (N/256 blocks -> 262K merges of 256 bins);
// 4 = grid-stride loop with a grid sized to the GPU (a few hundred blocks ->
//   a few hundred merges).
// Advantages: the textbook fix (PMPP chapter 9).
// Disadvantages: inside a block, 256 threads still contend on hot bins.

__global__ void __launch_bounds__(BLOCK)
h_shared(const uint8_t* __restrict__ in, unsigned* __restrict__ hist, size_t n)
{
    __shared__ unsigned s[BINS];
    s[threadIdx.x] = 0;
    __syncthreads();
    const size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i < n) atomicAdd(&s[in[i]], 1u);
    __syncthreads();
    if (s[threadIdx.x]) atomicAdd(&hist[threadIdx.x], s[threadIdx.x]);
}

__global__ void __launch_bounds__(BLOCK)
h_shared_gs(const uint8_t* __restrict__ in, unsigned* __restrict__ hist, size_t n)
{
    __shared__ unsigned s[BINS];
    s[threadIdx.x] = 0;
    __syncthreads();
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK)
        atomicAdd(&s[in[i]], 1u);
    __syncthreads();
    if (s[threadIdx.x]) atomicAdd(&hist[threadIdx.x], s[threadIdx.x]);
}


// ============================================================
// 5. PER-WARP SUB-HISTOGRAMS
// ============================================================
// Definition: WARPS = 8 private histograms per block (8 KB), one per warp.
// Idea: only the 32 lanes of one warp can collide on a copy, instead of
//   256 threads; the merge sums 8 copies per bin.
// Advantages: big gain on low-entropy data. Disadvantages: 8x the shared
//   memory and the merge work.

__global__ void __launch_bounds__(BLOCK)
h_per_warp(const uint8_t* __restrict__ in, unsigned* __restrict__ hist, size_t n)
{
    __shared__ unsigned s[WARPS][BINS];
    for (int q = threadIdx.x; q < WARPS * BINS; q += BLOCK) (&s[0][0])[q] = 0;
    __syncthreads();
    unsigned* mine = s[threadIdx.x >> 5];
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK)
        atomicAdd(&mine[in[i]], 1u);
    __syncthreads();
    unsigned c = 0;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) c += s[w][threadIdx.x];
    if (c) atomicAdd(&hist[threadIdx.x], c);
}


// ============================================================
// 6. REPLICATED, INTERLEAVED COPIES
// ============================================================
// Definition: REPL = 8 copies laid out as s[bin * REPL + copy], copy = lane % 8.
// Idea: lanes of a warp that hit the SAME bin are spread over 8 different
//   words in 8 consecutive banks, so their atomics do not collide; lanes
//   that hit different bins land in different banks too (the 8-word stride
//   cycles through the banks).
// Advantages: contention / 8 with the same 8 KB as strategy 5.
// Disadvantages: two lanes with the same bin and the same lane % 8 still
//   collide; the merge sums 8 adjacent words per bin.

__global__ void __launch_bounds__(BLOCK)
h_replicated(const uint8_t* __restrict__ in, unsigned* __restrict__ hist, size_t n)
{
    __shared__ unsigned s[BINS * REPL];
    for (int q = threadIdx.x; q < BINS * REPL; q += BLOCK) s[q] = 0;
    __syncthreads();
    const int copy = threadIdx.x % REPL;
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK)
        atomicAdd(&s[in[i] * REPL + copy], 1u);
    __syncthreads();
    unsigned c = 0;
    #pragma unroll
    for (int r = 0; r < REPL; ++r) c += s[threadIdx.x * REPL + r];
    if (c) atomicAdd(&hist[threadIdx.x], c);
}


// ============================================================
// 7. WARP AGGREGATION (__match_any_sync)
// ============================================================
// Definition: each warp loads 32 bytes; __match_any_sync returns, for every
//   lane, the mask of lanes holding the same value; the lowest lane of each
//   group adds the group size with ONE atomic.
// Idea: turn 32 colliding atomics into 1 (constant image: 1 atomic per 32 bytes).
// What it does: the loop is warp-uniform (i0 per warp) so all lanes reach
//   the match; out-of-range lanes use the key 256 and do not write.
// Advantages: removes contention where it is worst. Disadvantages: the
//   match instruction costs a few cycles even on uniform data (Volta+ only).

__global__ void __launch_bounds__(BLOCK)
h_warp_agg(const uint8_t* __restrict__ in, unsigned* __restrict__ hist, size_t n)
{
    __shared__ unsigned s[BINS];
    s[threadIdx.x] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t stride = static_cast<size_t>(gridDim.x) * BLOCK;
    for (size_t i0 = static_cast<size_t>(blockIdx.x) * BLOCK + warp * 32; i0 < n; i0 += stride) {
        const size_t i = i0 + lane;
        const int key = (i < n) ? in[i] : BINS;
        const unsigned peers = __match_any_sync(FULL_MASK, key);
        if (key < BINS && lane == __ffs(static_cast<int>(peers)) - 1) atomicAdd(&s[key], static_cast<unsigned>(__popc(peers)));
    }
    __syncthreads();
    if (s[threadIdx.x]) atomicAdd(&hist[threadIdx.x], s[threadIdx.x]);
}


// ============================================================
// 8 / 9 / 12. VECTORIZED, RUN AGGREGATION, AND THE COMBINATION
// ============================================================
// Each thread loads a uint4 = 16 CONSECUTIVE bytes (grid-stride over uint4s).
//   RUNS = false (9):  16 per-warp shared atomics per uint4.
//   RUNS = true (8,12): walk the 16 bytes keeping (current value, count) in
//     registers; an atomic is issued only when the value changes, with the
//     whole run length. Smooth images have long runs -> far fewer atomics.
//   PERWARP: per-warp copies (true) or one copy per block (false).
// Strategy 8 = RUNS + one copy; 9 = per-warp, no runs; 12 = per-warp + runs.
// The tail (n % 16 bytes) is handled by block 0 with scalar code.
// Advantages: 16 bytes per load instruction; runs remove most atomics on
//   real images. Disadvantages: uniform noise has no runs (the run test
//   costs a compare per byte); needs 16-byte alignment (cudaMalloc gives it).

template <bool RUNS, bool PERWARP>
__global__ void __launch_bounds__(BLOCK)
h_vec(const uint8_t* __restrict__ in, unsigned* __restrict__ hist, size_t n)
{
    __shared__ unsigned s[PERWARP ? WARPS : 1][BINS];
    for (int q = threadIdx.x; q < (PERWARP ? WARPS : 1) * BINS; q += BLOCK) (&s[0][0])[q] = 0;
    __syncthreads();
    unsigned* mine = s[PERWARP ? (threadIdx.x >> 5) : 0];
    const size_t n16 = n / 16;
    const uint4* in16 = reinterpret_cast<const uint4*>(in);
    for (size_t v = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; v < n16; v += static_cast<size_t>(gridDim.x) * BLOCK) {
        const uint4 q = in16[v];
        const unsigned w[4] = {q.x, q.y, q.z, q.w};
        if (RUNS) {
            unsigned cur = w[0] & 255u, cnt = 0;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const unsigned b = (w[k >> 2] >> (8 * (k & 3))) & 255u;
                if (b == cur) { ++cnt; }
                else { atomicAdd(&mine[cur], cnt); cur = b; cnt = 1; }
            }
            atomicAdd(&mine[cur], cnt);
        } else {
            #pragma unroll
            for (int k = 0; k < 16; ++k) atomicAdd(&mine[(w[k >> 2] >> (8 * (k & 3))) & 255u], 1u);
        }
    }
    if (blockIdx.x == 0)
        for (size_t i = n16 * 16 + threadIdx.x; i < n; i += BLOCK) atomicAdd(&mine[in[i]], 1u);
    __syncthreads();
    unsigned c = 0;
    #pragma unroll
    for (int w = 0; w < (PERWARP ? WARPS : 1); ++w) c += s[w][threadIdx.x];
    if (c) atomicAdd(&hist[threadIdx.x], c);
}


// ============================================================
// 10. TWO-LEVEL MERGE WITHOUT GLOBAL ATOMICS (deterministic)
// ============================================================
// Definition: kernel A: each block builds its private histogram (per-warp
//   copies, uint4 loads) and WRITES it to partial[block][256] (no global
//   atomics); kernel B: thread per bin sums the partials in block order.
// Idea: the merge order is fixed -> the same result bit for bit every run
//   (matters for float weights, see the float-histogram lab); no global
//   atomic contention at all.
// Advantages: deterministic, no global atomics. Disadvantages: a second
//   launch and a partials buffer (blocks x 1 KB).

__global__ void __launch_bounds__(BLOCK)
h_partials(const uint8_t* __restrict__ in, unsigned* __restrict__ partial, size_t n)
{
    __shared__ unsigned s[WARPS][BINS];
    for (int q = threadIdx.x; q < WARPS * BINS; q += BLOCK) (&s[0][0])[q] = 0;
    __syncthreads();
    unsigned* mine = s[threadIdx.x >> 5];
    const size_t n16 = n / 16;
    const uint4* in16 = reinterpret_cast<const uint4*>(in);
    for (size_t v = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; v < n16; v += static_cast<size_t>(gridDim.x) * BLOCK) {
        const uint4 q = in16[v];
        const unsigned w[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int k = 0; k < 16; ++k) atomicAdd(&mine[(w[k >> 2] >> (8 * (k & 3))) & 255u], 1u);
    }
    if (blockIdx.x == 0)
        for (size_t i = n16 * 16 + threadIdx.x; i < n; i += BLOCK) atomicAdd(&mine[in[i]], 1u);
    __syncthreads();
    unsigned c = 0;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) c += s[w][threadIdx.x];
    partial[static_cast<size_t>(blockIdx.x) * BINS + threadIdx.x] = c;
}

__global__ void h_reduce_partials(const unsigned* __restrict__ partial, int blocks, unsigned* __restrict__ hist)
{
    const int b = threadIdx.x;
    unsigned c = 0;
    for (int k = 0; k < blocks; ++k) c += partial[static_cast<size_t>(k) * BINS + b];
    hist[b] = c;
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

template <typename Kernel>
static int grid_for(Kernel k, int numSMs)
{
    int per = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k, BLOCK, 0));
    return std::max(1, per * numSMs);
}

int main()
{
    const size_t N = size_t(1) << 26;                             // 64 MB: an 8192 x 8192 8-bit image
    const int W = 8192;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;
    std::printf("GPU: %s, %d SMs, ~%.0f GB/s. N = %zu bytes, %d bins. GB/s = input bytes / time.\n\n", prop.name, numSMs, peakGBs, N, BINS);

    // ---------------- three data sets (strategy 13) ----------------
    const char* names[3] = {"uniform noise", "smooth image", "constant image"};
    std::vector<uint8_t> data[3];
    std::vector<unsigned> ref[3];
    uint32_t s = 12345u;
    for (int k = 0; k < 3; ++k) {
        data[k].resize(N);
        ref[k].assign(BINS, 0);
        for (size_t i = 0; i < N; ++i) {
            s = s * 1664525u + 1013904223u;
            uint8_t v;
            if (k == 0) v = static_cast<uint8_t>(s >> 24);
            else if (k == 1) {
                const int x = static_cast<int>(i % W), y = static_cast<int>(i / W);
                const double f = 128.0 + 90.0 * std::sin(x / 700.0) * std::cos(y / 900.0);
                v = static_cast<uint8_t>(std::min(255.0, std::max(0.0, f)) + ((s >> 30) & 1u));   // smooth + 1-bit noise
            } else v = 7;
            data[k][i] = v;
            ref[k][v]++;
        }
    }

    uint8_t* d_in;
    unsigned *d_hist, *d_partial;
    CUDA_CHECK(cudaMalloc(&d_in, N));
    CUDA_CHECK(cudaMalloc(&d_hist, BINS * sizeof(unsigned)));

    const int gGS   = grid_for(h_shared_gs, numSMs);
    const int gPW   = grid_for(h_per_warp, numSMs);
    const int gRep  = grid_for(h_replicated, numSMs);
    const int gAgg  = grid_for(h_warp_agg, numSMs);
    const int gVec  = grid_for(h_vec<true, true>, numSMs);
    const int gPart = grid_for(h_partials, numSMs);
    CUDA_CHECK(cudaMalloc(&d_partial, static_cast<size_t>(gPart) * BINS * sizeof(unsigned)));
    size_t cub_bytes = 0;
    CUDA_CHECK(cub::DeviceHistogram::HistogramEven(nullptr, cub_bytes, d_in, d_hist, BINS + 1, 0, BINS, static_cast<int>(N)));
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    const unsigned g1 = static_cast<unsigned>((N + BLOCK - 1) / BLOCK);
    auto zero = [&]() { CUDA_CHECK(cudaMemsetAsync(d_hist, 0, BINS * sizeof(unsigned))); };
    struct Strategy { const char* name; std::function<void()> run; };
    const std::vector<Strategy> st = {
        {"1. One thread, sequential",              [&]() { zero(); h_sequential<<<1, 1>>>(d_in, d_hist, N); }},
        {"2. Global atomics",                      [&]() { zero(); h_global<<<g1, BLOCK>>>(d_in, d_hist, N); }},
        {"3. Shared privatization, 1 byte/thread", [&]() { zero(); h_shared<<<g1, BLOCK>>>(d_in, d_hist, N); }},
        {"4. + grid-stride (grid = GPU size)",     [&]() { zero(); h_shared_gs<<<gGS, BLOCK>>>(d_in, d_hist, N); }},
        {"5. Per-warp sub-histograms",             [&]() { zero(); h_per_warp<<<gPW, BLOCK>>>(d_in, d_hist, N); }},
        {"6. Replicated interleaved copies (x8)",  [&]() { zero(); h_replicated<<<gRep, BLOCK>>>(d_in, d_hist, N); }},
        {"7. Warp aggregation (match_any)",        [&]() { zero(); h_warp_agg<<<gAgg, BLOCK>>>(d_in, d_hist, N); }},
        {"8. Run aggregation in registers",        [&]() { zero(); h_vec<true, false><<<gVec, BLOCK>>>(d_in, d_hist, N); }},
        {"9. uint4 loads + per-warp copies",       [&]() { zero(); h_vec<false, true><<<gVec, BLOCK>>>(d_in, d_hist, N); }},
        {"10. Two-level merge (deterministic)",    [&]() { h_partials<<<gPart, BLOCK>>>(d_in, d_partial, N); h_reduce_partials<<<1, BINS>>>(d_partial, gPart, d_hist); }},
        {"11. CUB HistogramEven",                  [&]() { zero(); size_t b = cub_bytes; CUDA_CHECK(cub::DeviceHistogram::HistogramEven(d_cub, b, d_in, d_hist, BINS + 1, 0, BINS, static_cast<int>(N))); }},
        {"12. uint4 + per-warp + runs (best)",     [&]() { zero(); h_vec<true, true><<<gVec, BLOCK>>>(d_in, d_hist, N); }},
    };

    bool all_ok = true;
    std::vector<unsigned> got(BINS);
    std::printf("%-42s", "Strategy");
    for (int k = 0; k < 3; ++k) std::printf(" | %-24s", names[k]);
    std::printf("\n%-42s", "");
    for (int k = 0; k < 3; ++k) std::printf(" | %9s %8s %5s", "ms", "GB/s", "");
    std::printf("\n%s\n", std::string(124, '-').c_str());
    for (const Strategy& x : st) {
        std::printf("%-42s", x.name);
        for (int k = 0; k < 3; ++k) {
            CUDA_CHECK(cudaMemcpy(d_in, data[k].data(), N, cudaMemcpyHostToDevice));
            x.run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_hist, BINS * sizeof(unsigned), cudaMemcpyDeviceToHost));
            const bool ok = got == ref[k];
            all_ok = all_ok && ok;
            const float ms = benchmark(x.run);
            std::printf(" | %9.3f %8.1f %5s", ms, N / (ms * 1e-3) / 1e9, ok ? "OK" : "!!");
        }
        std::printf("\n");
    }
    std::printf("\n13. Columns = data sweep. Watch strategy 2 collapse on the constant image, and 7/12 hold up.\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_hist)); CUDA_CHECK(cudaFree(d_partial)); CUDA_CHECK(cudaFree(d_cub));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — BASIC HISTOGRAM
// ============================================================================
//
//  #   | Strategy                    | Atomics land in           | Contention scope    | Use when
//  ----+-----------------------------+---------------------------+---------------------+------------------------------
//  1   | sequential                  | —                         | —                   | reference
//  2   | global atomics              | L2 (256 addresses)        | the whole GPU       | never on images
//  3   | shared, 1 byte/thread       | shared, + 256/block global| one block           | textbook baseline
//  4   | + grid-stride               | shared, few merges        | one block           | simple default
//  5   | per-warp copies             | shared (8 copies)         | one warp            | low-entropy data
//  6   | replicated interleaved      | shared (8 copies by lane) | lanes with same %8  | same, same smem as 5
//  7   | warp aggregation            | 1 atomic per value group  | none inside a warp  | heavy contention
//  8   | run aggregation             | 1 atomic per run          | runs                | smooth images, sorted data
//  9   | uint4 + per-warp            | shared                    | one warp            | uniform data
//  10  | two-level, no global atomics| shared + partials         | one warp            | determinism required
//  11  | CUB HistogramEven           | library                   | library             | production
//  12  | uint4 + per-warp + runs     | shared, per run           | runs in one warp    | DEFAULT for images
//  13  | data sweep                  | —                         | —                   | always test the worst case
//
//  THE LESSONS:
//    1. A histogram is a data-dependent scatter: contention, not bandwidth,
//       is the enemy, and it depends on the INPUT.
//    2. Privatize: block copies -> warp copies -> registers (runs).
//    3. Aggregate before the atomic: match_any groups, run lengths.
//    4. Merge partials with a fixed order when results must be reproducible.
// ============================================================================
