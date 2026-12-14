// ============================================================================
//  SMALL-BIN HISTOGRAM (4 to 32 bins) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Count labels in [0, B), B <= 32: class labels of a segmentation mask,
//  predicted classes in a batch, flags, quantization codes.
//
//  With few bins, CONTENTION is extreme: every atomic targets one of B
//  addresses, and real label data is skewed (a segmentation mask is mostly
//  "background"). Shared atomics serialize on the hot bin.
//  But few bins also allow something impossible with 256 bins: counting
//  entirely in REGISTERS.
//    - Ballot: for each bin b, __ballot_sync(label == b) gives a 32-bit mask
//      of the lanes holding b; __popc counts them. Lane b keeps the running
//      count of bin b. Zero atomics in the main loop.
//    - Packed counters: each thread keeps B 8-bit counters packed in B/4
//      registers and adds to them with plain integer adds; flushed before
//      any counter can overflow (every 240 labels).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_small_bins_optimized.cu -o hist_small
//  Run:     ./hist_small
//
//  Strategy list:
//   BASIC
//     1. One thread, sequential
//     2. Global atomics
//     3. Shared-memory privatization (grid-stride)
//     4. Per-warp sub-histograms
//   ADVANCED
//     5. Warp aggregation (__match_any_sync)
//     6. Ballot counting: B ballots per 32 labels, counts in registers, no atomics in the loop
//     7. Ballot + uint4: 16 labels per lane per load
//     8. Packed 8-bit counters in registers (SWAR), flushed every 240 labels
//     9. CUB DeviceHistogram::HistogramEven
//   COMBINED
//    10. Bin-count sweep B = 4, 8, 16, 32 on a skewed mask (70% class 0)
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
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

constexpr int BLOCK = 256;
constexpr int WARPS = BLOCK / 32;
constexpr unsigned FULL_MASK = 0xffffffffu;

__device__ __forceinline__ unsigned byte_of(const unsigned (&w)[4], int k) { return (w[k >> 2] >> (8 * (k & 3))) & 255u; }

// Block-level merge: s[B] -> global
template <int B>
__device__ __forceinline__ void merge_block(const unsigned* s, unsigned* __restrict__ hist)
{
    if (threadIdx.x < B && s[threadIdx.x]) atomicAdd(&hist[threadIdx.x], s[threadIdx.x]);
}


// ============================================================
// 1 / 2 / 3 / 4. SEQUENTIAL, GLOBAL, SHARED, PER-WARP
// ============================================================
// 1: reference. 2: thread per label, global atomic (with 70% of labels in
//   bin 0, most atomics hit one address). 3: block-private B bins.
// 4: one private copy per warp (8 copies of B bins).

template <int B>
__global__ void sb_sequential(const uint8_t* __restrict__ in, unsigned* __restrict__ hist, size_t n)
{
    for (size_t i = 0; i < n; ++i) hist[in[i]]++;
}

template <int B>
__global__ void __launch_bounds__(BLOCK)
sb_global(const uint8_t* __restrict__ in, unsigned* __restrict__ hist, size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i < n) atomicAdd(&hist[in[i]], 1u);
}

template <int B, int COPIES>
__global__ void __launch_bounds__(BLOCK)
sb_shared(const uint8_t* __restrict__ in, unsigned* __restrict__ hist, size_t n)
{
    __shared__ unsigned s[COPIES * B];
    for (int q = threadIdx.x; q < COPIES * B; q += BLOCK) s[q] = 0;
    __syncthreads();
    unsigned* mine = s + (COPIES > 1 ? (threadIdx.x >> 5) : 0) * B;
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK)
        atomicAdd(&mine[in[i]], 1u);
    __syncthreads();
    if (threadIdx.x < B) {
        unsigned c = 0;
        for (int w = 0; w < COPIES; ++w) c += s[w * B + threadIdx.x];
        if (c) atomicAdd(&hist[threadIdx.x], c);
    }
}


// ============================================================
// 5. WARP AGGREGATION
// ============================================================
// Definition: __match_any_sync groups equal labels; the group leader adds
//   the group size. With B bins at most B atomics per 32 labels, usually
//   1 or 2 on a skewed mask.

template <int B>
__global__ void __launch_bounds__(BLOCK)
sb_warp_agg(const uint8_t* __restrict__ in, unsigned* __restrict__ hist, size_t n)
{
    __shared__ unsigned s[B];
    if (threadIdx.x < B) s[threadIdx.x] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (size_t i0 = static_cast<size_t>(blockIdx.x) * BLOCK + warp * 32; i0 < n; i0 += static_cast<size_t>(gridDim.x) * BLOCK) {
        const size_t i = i0 + lane;
        const int key = (i < n) ? in[i] : B;
        const unsigned peers = __match_any_sync(FULL_MASK, key);
        if (key < B && lane == __ffs(static_cast<int>(peers)) - 1) atomicAdd(&s[key], static_cast<unsigned>(__popc(peers)));
    }
    __syncthreads();
    merge_block<B>(s, hist);
}


// ============================================================
// 6 / 7. BALLOT COUNTING (registers only)
// ============================================================
// Definition: for every group of 32 labels (one per lane) and every bin b:
//   mask = __ballot_sync(FULL, label == b); lane b adds __popc(mask) to its
//   register counter. After the loop, lane b of every warp holds the warp's
//   count of bin b: one shared atomic per warp per bin, at the very end.
// Idea: replace atomics by warp votes; the cost is B ballots per 32 labels,
//   independent of how skewed the data is (no contention at all).
// VEC (7): each lane loads a uint4 (16 labels); 16 rounds of B ballots per load.
// Advantages: perfectly contention-free, deterministic.
// Disadvantages: work grows with B (B/32 ballots per label): good up to ~32 bins.

template <int B, bool VEC>
__global__ void __launch_bounds__(BLOCK)
sb_ballot(const uint8_t* __restrict__ in, unsigned* __restrict__ hist, size_t n)
{
    static_assert(B <= 32, "one bin per lane");
    __shared__ unsigned s[B];
    if (threadIdx.x < B) s[threadIdx.x] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t stride = static_cast<size_t>(gridDim.x) * BLOCK;
    unsigned cnt = 0;
    if (VEC) {
        const size_t n16 = n / 16;
        const uint4* in16 = reinterpret_cast<const uint4*>(in);
        for (size_t v0 = static_cast<size_t>(blockIdx.x) * BLOCK + warp * 32; v0 < n16; v0 += stride) {
            const size_t v = v0 + lane;
            const uint4 q = (v < n16) ? in16[v] : make_uint4(~0u, ~0u, ~0u, ~0u);   // 255 = no bin
            const unsigned w[4] = {q.x, q.y, q.z, q.w};
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const unsigned key = byte_of(w, k);
                #pragma unroll
                for (int b = 0; b < B; ++b) {
                    const unsigned m = __ballot_sync(FULL_MASK, key == static_cast<unsigned>(b));
                    if (lane == b) cnt += __popc(m);
                }
            }
        }
        if (blockIdx.x == 0)                                      // tail: plain shared atomics
            for (size_t i = n16 * 16 + threadIdx.x; i < n; i += BLOCK) atomicAdd(&s[in[i]], 1u);
    } else {
        for (size_t i0 = static_cast<size_t>(blockIdx.x) * BLOCK + warp * 32; i0 < n; i0 += stride) {
            const size_t i = i0 + lane;
            const int key = (i < n) ? in[i] : B;
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                const unsigned m = __ballot_sync(FULL_MASK, key == b);
                if (lane == b) cnt += __popc(m);
            }
        }
    }
    if (lane < B && cnt) atomicAdd(&s[lane], cnt);
    __syncthreads();
    merge_block<B>(s, hist);
}


// ============================================================
// 8. PACKED 8-BIT COUNTERS IN REGISTERS (SWAR)
// ============================================================
// Definition: each thread keeps B counters of 8 bits packed in B/4 32-bit
//   registers: counter b lives in word b/4, byte b%4. Counting a label is
//   "word[b/4] += 1 << 8*(b%4)", written as an unrolled select over the
//   B/4 words so the array stays in registers (no dynamic indexing).
// Idea: one integer add per word per label, no atomics, no votes; a counter
//   can reach 255 at most, so the thread FLUSHES (adds its counts to shared
//   memory and clears) every 15 uint4 loads = 240 labels.
// Advantages: no contention, cheap for B <= 16.
// Disadvantages: B/4 adds per label (8 at B = 32); flush logic; per-thread state.

template <int B>
__global__ void __launch_bounds__(BLOCK)
sb_packed(const uint8_t* __restrict__ in, unsigned* __restrict__ hist, size_t n)
{
    constexpr int NW = (B + 3) / 4;
    __shared__ unsigned s[B];
    if (threadIdx.x < B) s[threadIdx.x] = 0;
    __syncthreads();
    unsigned words[NW];
    #pragma unroll
    for (int w = 0; w < NW; ++w) words[w] = 0;
    auto flush = [&]() {
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned c = (words[w] >> (8 * j)) & 255u;
                if (c && w * 4 + j < B) atomicAdd(&s[w * 4 + j], c);
            }
            words[w] = 0;
        }
    };
    const size_t n16 = n / 16;
    const uint4* in16 = reinterpret_cast<const uint4*>(in);
    int since = 0;
    for (size_t v = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; v < n16; v += static_cast<size_t>(gridDim.x) * BLOCK) {
        const uint4 q = in16[v];
        const unsigned w4[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const unsigned key = byte_of(w4, k);
            const unsigned inc = 1u << (8 * (key & 3u));
            #pragma unroll
            for (int w = 0; w < NW; ++w) words[w] += ((key >> 2) == static_cast<unsigned>(w)) ? inc : 0u;
        }
        if (++since == 15) { flush(); since = 0; }
    }
    flush();
    if (blockIdx.x == 0)
        for (size_t i = n16 * 16 + threadIdx.x; i < n; i += BLOCK) atomicAdd(&s[in[i]], 1u);
    __syncthreads();
    merge_block<B>(s, hist);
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

struct Result { double gbs; bool ok; };

template <int B>
static std::vector<Result> run_bins(size_t N, uint8_t* d_in, unsigned* d_hist, void* d_cub, size_t cub_bytes, int numSMs,
                                    std::vector<const char*>& names)
{
    // skewed mask: 70% class 0, the rest uniform over 1..B-1
    std::vector<uint8_t> h(N);
    std::vector<unsigned> ref(B, 0);
    uint32_t s = 4242u + B;
    for (size_t i = 0; i < N; ++i) {
        s = s * 1664525u + 1013904223u;
        const unsigned r = s >> 8;
        h[i] = (r % 100u < 70u) ? 0 : static_cast<uint8_t>(1 + (r >> 8) % (B - 1));
        ref[h[i]]++;
    }
    CUDA_CHECK(cudaMemcpy(d_in, h.data(), N, cudaMemcpyHostToDevice));

    const unsigned g1 = static_cast<unsigned>((N + BLOCK - 1) / BLOCK);
    const int gS = grid_for(sb_shared<B, 1>, numSMs), gW = grid_for(sb_shared<B, WARPS>, numSMs);
    const int gA = grid_for(sb_warp_agg<B>, numSMs), gB = grid_for(sb_ballot<B, false>, numSMs);
    const int gBV = grid_for(sb_ballot<B, true>, numSMs), gP = grid_for(sb_packed<B>, numSMs);
    auto zero = [&]() { CUDA_CHECK(cudaMemsetAsync(d_hist, 0, 32 * sizeof(unsigned))); };
    const std::vector<std::pair<const char*, std::function<void()>>> st = {
        {"1. One thread, sequential",          [&]() { zero(); sb_sequential<B><<<1, 1>>>(d_in, d_hist, N); }},
        {"2. Global atomics",                  [&]() { zero(); sb_global<B><<<g1, BLOCK>>>(d_in, d_hist, N); }},
        {"3. Shared privatization",            [&]() { zero(); sb_shared<B, 1><<<gS, BLOCK>>>(d_in, d_hist, N); }},
        {"4. Per-warp sub-histograms",         [&]() { zero(); sb_shared<B, WARPS><<<gW, BLOCK>>>(d_in, d_hist, N); }},
        {"5. Warp aggregation (match_any)",    [&]() { zero(); sb_warp_agg<B><<<gA, BLOCK>>>(d_in, d_hist, N); }},
        {"6. Ballot counting (registers)",     [&]() { zero(); sb_ballot<B, false><<<gB, BLOCK>>>(d_in, d_hist, N); }},
        {"7. Ballot + uint4 (16 per lane)",    [&]() { zero(); sb_ballot<B, true><<<gBV, BLOCK>>>(d_in, d_hist, N); }},
        {"8. Packed 8-bit counters (SWAR)",    [&]() { zero(); sb_packed<B><<<gP, BLOCK>>>(d_in, d_hist, N); }},
        {"9. CUB HistogramEven",               [&]() { zero(); size_t b = cub_bytes; CUDA_CHECK(cub::DeviceHistogram::HistogramEven(d_cub, b, d_in, d_hist, B + 1, 0, B, static_cast<int>(N))); }},
    };
    std::vector<Result> res;
    std::vector<unsigned> got(B);
    names.clear();
    for (const auto& [name, run] : st) {
        names.push_back(name);
        run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_hist, B * sizeof(unsigned), cudaMemcpyDeviceToHost));
        const bool ok = got == ref;
        const float ms = benchmark(run);
        res.push_back({N / (ms * 1e-3) / 1e9, ok});
    }
    return res;
}

int main()
{
    const size_t N = size_t(1) << 26;
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s. N = %zu uint8 labels, 70%% in class 0. GB/s = input bytes / time.\n\n", prop.name, N);

    uint8_t* d_in;
    unsigned* d_hist;
    CUDA_CHECK(cudaMalloc(&d_in, N));
    CUDA_CHECK(cudaMalloc(&d_hist, 32 * sizeof(unsigned)));
    size_t cub_bytes = 0, b = 0;
    for (int B : {4, 8, 16, 32}) {
        CUDA_CHECK(cub::DeviceHistogram::HistogramEven(nullptr, b, d_in, d_hist, B + 1, 0, B, static_cast<int>(N)));
        cub_bytes = std::max(cub_bytes, b);
    }
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    std::vector<const char*> names;
    const auto r4 = run_bins<4>(N, d_in, d_hist, d_cub, cub_bytes, numSMs, names);
    const auto r8 = run_bins<8>(N, d_in, d_hist, d_cub, cub_bytes, numSMs, names);
    const auto r16 = run_bins<16>(N, d_in, d_hist, d_cub, cub_bytes, numSMs, names);
    const auto r32 = run_bins<32>(N, d_in, d_hist, d_cub, cub_bytes, numSMs, names);

    bool all_ok = true;
    std::printf("%-38s | %14s | %14s | %14s | %14s\n", "Strategy (GB/s)", "B = 4", "B = 8", "B = 16", "B = 32");
    std::printf("%s\n", std::string(106, '-').c_str());
    for (size_t i = 0; i < names.size(); ++i) {
        std::printf("%-38s", names[i]);
        for (const auto* r : {&r4, &r8, &r16, &r32}) {
            std::printf(" | %9.1f %4s", (*r)[i].gbs, (*r)[i].ok ? "OK" : "!!");
            all_ok = all_ok && (*r)[i].ok;
        }
        std::printf("\n");
    }
    std::printf("\n10. Columns = bin-count sweep: ballot cost grows with B, atomic strategies suffer from the hot class.\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_hist)); CUDA_CHECK(cudaFree(d_cub));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SMALL-BIN HISTOGRAM
// ============================================================================
//
//  #  | Strategy                 | Counts live in        | Atomics in the loop | Cost per label       | Use when
//  ---+--------------------------+-----------------------+---------------------+----------------------+------------------------
//  1  | sequential               | global                | —                   | —                    | reference
//  2  | global atomics           | global (B addresses)  | 1 global            | contended            | never
//  3  | shared privatization     | shared, per block     | 1 shared            | contended            | baseline
//  4  | per-warp copies          | shared, per warp      | 1 shared            | less contended       | moderate skew
//  5  | warp aggregation         | shared                | <= B per 32 labels  | 1 match              | skewed data
//  6  | ballot counting          | REGISTERS (lane = bin)| none                | B/32 ballots         | B <= 16-32, any skew
//  7  | ballot + uint4           | registers             | none                | B/32 ballots         | DEFAULT for B <= 16
//  8  | packed 8-bit counters    | registers (SWAR)      | none (flush /240)   | B/4 integer adds     | B <= 16
//  9  | CUB HistogramEven        | library               | library             | library              | production
//  10 | B sweep                  | —                     | —                   | —                    | pick by B
//
//  THE LESSONS:
//    1. Few bins = extreme contention for atomics, but an opportunity for registers.
//    2. Warp votes (ballot + popc) count without atomics: lane b owns bin b.
//    3. SWAR packing turns many small counters into a few integer adds; flush before overflow.
// ============================================================================
