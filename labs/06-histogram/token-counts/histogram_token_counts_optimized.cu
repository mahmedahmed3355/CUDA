// ============================================================================
//  TOKEN COUNTS (BINCOUNT OVER A LARGE VOCABULARY) — OPTIMIZATION STRATEGIES
// ============================================================================
//  LLM serving and training count tokens all the time:
//    A. GLOBAL BINCOUNT: how often each token id appears in a batch
//       (vocabulary statistics, data-mix checks, MoE expert load with V = #experts).
//    B. PER-ROW COUNTS for the REPETITION / FREQUENCY / PRESENCE PENALTY:
//       for every sequence, how many times each token was already generated.
//  Vocabulary V = 128,256 (Llama 3): 501 KB of uint32 bins -> a private copy
//  does NOT fit in shared memory (48-228 KB). And token data is Zipf-like:
//  a few ids (punctuation, "the") are extremely hot -> contention.
//
//  What is NEW:
//    1. Bins that do not fit in shared memory: privatize only PART of them
//       (multi-pass over bin ranges, or only the hot range), aggregate in
//       the warp, or SORT then run-length encode (no atomics at all).
//    2. Output size can dominate: a dense [rows x V] count matrix is 64 x
//       128K x 4 B = 33 MB to clear and write, while the input is only
//       64 x 4096 tokens = 1 MB. A SPARSE output (unique tokens + counts per
//       row) is what a penalty kernel needs anyway.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_token_counts_optimized.cu -o hist_tokens
//  Run:     ./hist_tokens
//
//  Strategy list:
//   A. GLOBAL BINCOUNT (N = 16M tokens)
//     1. One thread, sequential
//     2. Global atomics
//     3. Warp aggregation (__match_any_sync) + global atomics
//     4. Multi-pass shared privatization (11 passes of 12K bins each; reads the input 11 times)
//     5. Hot-range privatization: ids < 12K in shared memory, the rest global
//     6. Sort + run-length encode (CUB SortKeys on 17 bits + RunLengthEncode) + scatter
//     7. CUB DeviceHistogram::HistogramEven with V bins
//   B. PER-ROW COUNTS (64 rows x 4096 tokens)
//     8. Dense [rows x V] output with global atomics (clear 33 MB + atomics)
//     9. Sparse output: block per row, BlockRadixSort in shared memory, unique tokens + counts
//   COMBINED
//    10. Skew sweep for A: Zipf-like (realistic) vs uniform ids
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
#include <map>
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

constexpr int V      = 128256;                  // vocabulary (Llama 3)
constexpr int VBITS  = 17;                      // V < 2^17
constexpr int BLOCK  = 256;
constexpr int CHUNK  = 12288;                   // bins per shared-memory pass (48 KB)
constexpr int ROW_L  = 4096;                    // tokens per row (part B)
constexpr int ITEMS  = ROW_L / BLOCK;           // 16 tokens per thread
constexpr unsigned FULL_MASK = 0xffffffffu;


// ============================================================
// A1 / A2. SEQUENTIAL, GLOBAL ATOMICS
// ============================================================
// 2: thread per token, atomicAdd(&counts[token], 1). With Zipf data the
//    hottest ids get a large share of all atomics -> serialized in L2.

__global__ void tc_sequential(const int* __restrict__ tok, unsigned* __restrict__ counts, size_t n)
{
    for (size_t i = 0; i < n; ++i) counts[tok[i]]++;
}

__global__ void __launch_bounds__(BLOCK)
tc_global(const int* __restrict__ tok, unsigned* __restrict__ counts, size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i < n) atomicAdd(&counts[tok[i]], 1u);
}


// ============================================================
// A3. WARP AGGREGATION + GLOBAL ATOMICS
// ============================================================
// Definition: __match_any_sync groups lanes holding the same token; the
//   leader issues one global atomic with the group size.
// Idea: no private copy is needed (bins do not fit anyway); the hot tokens
//   that collide inside a warp collapse into one atomic.
// Advantages: one pass, no shared memory. Disadvantages: only collisions
//   within a warp are merged.

__global__ void __launch_bounds__(BLOCK)
tc_warp_agg(const int* __restrict__ tok, unsigned* __restrict__ counts, size_t n)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (size_t i0 = static_cast<size_t>(blockIdx.x) * BLOCK + warp * 32; i0 < n; i0 += static_cast<size_t>(gridDim.x) * BLOCK) {
        const size_t i = i0 + lane;
        const int key = (i < n) ? tok[i] : -1;
        const unsigned peers = __match_any_sync(FULL_MASK, key);
        if (key >= 0 && lane == __ffs(static_cast<int>(peers)) - 1) atomicAdd(&counts[key], static_cast<unsigned>(__popc(peers)));
    }
}


// ============================================================
// A4. MULTI-PASS SHARED PRIVATIZATION
// ============================================================
// Definition: split the V bins into ranges of CHUNK = 12,288 (48 KB); one
//   launch per range; every block reads ALL tokens and counts only those in
//   the range into its private shared histogram.
// Idea: shared-memory privatization for any number of bins.
// Advantages: all counting in fast shared atomics.
// Disadvantages: the input is read ceil(V / CHUNK) = 11 times: good only
//   when the input is small or the atomic contention is extreme.

__global__ void __launch_bounds__(BLOCK)
tc_multipass(const int* __restrict__ tok, unsigned* __restrict__ counts, size_t n, int base)
{
    __shared__ unsigned s[CHUNK];
    for (int q = threadIdx.x; q < CHUNK; q += BLOCK) s[q] = 0;
    __syncthreads();
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK) {
        const unsigned off = static_cast<unsigned>(tok[i] - base);
        if (off < static_cast<unsigned>(CHUNK)) atomicAdd(&s[off], 1u);
    }
    __syncthreads();
    for (int q = threadIdx.x; q < CHUNK && base + q < V; q += BLOCK) if (s[q]) atomicAdd(&counts[base + q], s[q]);
}


// ============================================================
// A5. HOT-RANGE PRIVATIZATION
// ============================================================
// Definition: ids below CHUNK go to a shared private histogram; others go
//   straight to global atomics. One pass.
// Idea: BPE vocabularies are roughly ordered by frequency (low ids = merges
//   learned first = frequent), so the hot tokens fall in the privatized
//   range and the long tail (rarely colliding) uses global atomics.
// Advantages: one read, contention removed where it is. Disadvantages:
//   depends on the hot ids being known (here: a range; in general a lookup
//   table of the top-K ids mapped to shared slots).

__global__ void __launch_bounds__(BLOCK)
tc_hot_range(const int* __restrict__ tok, unsigned* __restrict__ counts, size_t n)
{
    __shared__ unsigned s[CHUNK];
    for (int q = threadIdx.x; q < CHUNK; q += BLOCK) s[q] = 0;
    __syncthreads();
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK) {
        const int t = tok[i];
        if (t < CHUNK) atomicAdd(&s[t], 1u); else atomicAdd(&counts[t], 1u);
    }
    __syncthreads();
    for (int q = threadIdx.x; q < CHUNK; q += BLOCK) if (s[q]) atomicAdd(&counts[q], s[q]);
}


// ============================================================
// A6. SORT + RUN-LENGTH ENCODE + SCATTER (no atomics)
// ============================================================
// Definition: CUB radix sort of the tokens on 17 bits, CUB RunLengthEncode
//   (unique ids + run lengths), then a scatter of the counts into the
//   cleared dense output (the number of unique ids is read on the device).
// Idea: equal tokens become adjacent; counting runs needs no atomics, and
//   skew does not matter at all.
// Advantages: contention-free, deterministic, also yields the unique list.
// Disadvantages: a sort moves the data several times (~3 passes of 4 B
//   per token for 17 bits) + temporary storage.

__global__ void scatter_counts(const int* __restrict__ uniq, const int* __restrict__ cnt, const int* __restrict__ num,
                               unsigned* __restrict__ counts)
{
    const int u = *num;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < u; i += gridDim.x * BLOCK) counts[uniq[i]] = static_cast<unsigned>(cnt[i]);
}


// ============================================================
// B8. PER-ROW DENSE COUNTS (global atomics)
// ============================================================
// Definition: counts[row][token] += 1 with global atomics into a dense
//   [rows x V] matrix that must be cleared first.
// Disadvantages: clearing and writing 33 MB to describe 1 MB of tokens; the
//   penalty kernel then scans 128K entries per row.

__global__ void __launch_bounds__(BLOCK)
rows_dense(const int* __restrict__ tok, unsigned* __restrict__ counts, int rows)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= static_cast<size_t>(rows) * ROW_L) return;
    const size_t row = i / ROW_L;
    atomicAdd(&counts[row * V + tok[i]], 1u);
}


// ============================================================
// B9. PER-ROW SPARSE COUNTS (block per row, sort in shared memory)
// ============================================================
// Definition: one block per row loads its 4096 tokens (16 per thread),
//   sorts them with cub::BlockRadixSort (17 bits) in shared memory, marks
//   run heads, numbers them with a BlockScan, and writes the unique tokens
//   and their counts compactly: out_tok[row][u], out_cnt[row][u], len[row].
// Idea: produce exactly what a repetition penalty needs (the tokens that
//   occurred, with counts); nothing proportional to V is touched.
// Advantages: ~32 KB written per row instead of 501 KB; no global atomics;
//   deterministic. Disadvantages: rows longer than one block's capacity
//   need a multi-block sort.

using BlockSort = cub::BlockRadixSort<int, BLOCK, ITEMS>;
using BlockScanI = cub::BlockScan<int, BLOCK>;

__global__ void __launch_bounds__(BLOCK)
rows_sparse(const int* __restrict__ tok, int* __restrict__ out_tok, int* __restrict__ out_cnt, int* __restrict__ len)
{
    __shared__ union { typename BlockSort::TempStorage sort; typename BlockScanI::TempStorage scan; } tmp;
    __shared__ int s_last[BLOCK];
    __shared__ int s_head_idx[ROW_L + 1];
    __shared__ int s_unique;
    const int row = blockIdx.x;
    int keys[ITEMS];
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) keys[k] = tok[static_cast<size_t>(row) * ROW_L + threadIdx.x * ITEMS + k];
    BlockSort(tmp.sort).Sort(keys, 0, VBITS);                     // blocked: thread t holds sorted items t*16 .. t*16+15
    s_last[threadIdx.x] = keys[ITEMS - 1];
    __syncthreads();
    int prev = threadIdx.x > 0 ? s_last[threadIdx.x - 1] : -1;
    int flags[ITEMS], heads = 0;
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) { flags[k] = keys[k] != prev; heads += flags[k]; prev = keys[k]; }
    int offset = 0, total = 0;
    BlockScanI(tmp.scan).ExclusiveSum(heads, offset, total);
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k)
        if (flags[k]) { s_head_idx[offset] = threadIdx.x * ITEMS + k; out_tok[static_cast<size_t>(row) * ROW_L + offset] = keys[k]; ++offset; }
    if (threadIdx.x == 0) { s_unique = total; s_head_idx[total] = ROW_L; }
    __syncthreads();
    for (int u = threadIdx.x; u < s_unique; u += BLOCK)
        out_cnt[static_cast<size_t>(row) * ROW_L + u] = s_head_idx[u + 1] - s_head_idx[u];
    if (threadIdx.x == 0) len[row] = s_unique;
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

static void make_tokens(std::vector<int>& t, bool zipf, uint32_t seed)
{
    uint32_t s = seed;
    for (auto& x : t) {
        s = s * 1664525u + 1013904223u;
        const double u = ((s >> 8) + 0.5) / 16777216.0;
        x = zipf ? std::min(V - 1, static_cast<int>(V * u * u * u * u)) : static_cast<int>(u * V) % V;   // u^4: heavy head
    }
}

int main()
{
    const size_t N = size_t(1) << 24;
    const int ROWS = 64;
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s. V = %d. Part A: N = %zu tokens. Part B: %d rows x %d tokens.\n\n", prop.name, V, N, ROWS, ROW_L);

    int *d_tok, *d_sorted, *d_uniq, *d_cnt, *d_num;
    unsigned* d_counts;
    CUDA_CHECK(cudaMalloc(&d_tok, N * 4)); CUDA_CHECK(cudaMalloc(&d_sorted, N * 4));
    CUDA_CHECK(cudaMalloc(&d_uniq, N * 4)); CUDA_CHECK(cudaMalloc(&d_cnt, N * 4)); CUDA_CHECK(cudaMalloc(&d_num, 4));
    CUDA_CHECK(cudaMalloc(&d_counts, V * 4));
    size_t b1 = 0, b2 = 0, b3 = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, b1, d_tok, d_sorted, static_cast<int>(N), 0, VBITS));
    CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(nullptr, b2, d_sorted, d_uniq, d_cnt, d_num, static_cast<int>(N)));
    CUDA_CHECK(cub::DeviceHistogram::HistogramEven(nullptr, b3, d_tok, d_counts, V + 1, 0, V, static_cast<int>(N)));
    const size_t cub_bytes = std::max(b1, std::max(b2, b3));
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    const unsigned g1 = static_cast<unsigned>((N + BLOCK - 1) / BLOCK);
    const int gA = grid_for(tc_warp_agg, numSMs), gM = grid_for(tc_multipass, numSMs), gH = grid_for(tc_hot_range, numSMs);
    auto zero = [&]() { CUDA_CHECK(cudaMemsetAsync(d_counts, 0, V * 4)); };
    const std::vector<std::pair<const char*, std::function<void()>>> stA = {
        {"1. One thread, sequential",             [&]() { zero(); tc_sequential<<<1, 1>>>(d_tok, d_counts, N); }},
        {"2. Global atomics",                     [&]() { zero(); tc_global<<<g1, BLOCK>>>(d_tok, d_counts, N); }},
        {"3. Warp aggregation + global atomics",  [&]() { zero(); tc_warp_agg<<<gA, BLOCK>>>(d_tok, d_counts, N); }},
        {"4. Multi-pass shared (11 passes)",      [&]() { zero(); for (int base = 0; base < V; base += CHUNK) tc_multipass<<<gM, BLOCK>>>(d_tok, d_counts, N, base); }},
        {"5. Hot-range privatization",            [&]() { zero(); tc_hot_range<<<gH, BLOCK>>>(d_tok, d_counts, N); }},
        {"6. Sort + RLE + scatter",               [&]() {
            size_t b = cub_bytes;
            CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_cub, b, d_tok, d_sorted, static_cast<int>(N), 0, VBITS));
            b = cub_bytes;
            CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(d_cub, b, d_sorted, d_uniq, d_cnt, d_num, static_cast<int>(N)));
            zero();
            scatter_counts<<<numSMs * 4, BLOCK>>>(d_uniq, d_cnt, d_num, d_counts); }},
        {"7. CUB HistogramEven (V bins)",         [&]() { zero(); size_t b = cub_bytes; CUDA_CHECK(cub::DeviceHistogram::HistogramEven(d_cub, b, d_tok, d_counts, V + 1, 0, V, static_cast<int>(N))); }},
    };

    bool all_ok = true;
    std::vector<int> h(N);
    std::vector<unsigned> got(V);
    std::printf("A. Global bincount          | %-24s | %-24s\n", "Zipf-like ids", "uniform ids");
    std::printf("%s\n", std::string(82, '-').c_str());
    std::vector<std::vector<unsigned>> refs(2, std::vector<unsigned>(V, 0));
    std::vector<std::vector<int>> data(2, std::vector<int>(N));
    for (int k = 0; k < 2; ++k) { make_tokens(data[k], k == 0, 7u + k); for (int t : data[k]) refs[k][t]++; }
    for (const auto& [name, run] : stA) {
        std::printf("%-40s", name);
        for (int k = 0; k < 2; ++k) {
            CUDA_CHECK(cudaMemcpy(d_tok, data[k].data(), N * 4, cudaMemcpyHostToDevice));
            run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_counts, V * 4, cudaMemcpyDeviceToHost));
            const bool ok = got == refs[k];
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf(" | %8.3f ms %6.0f GB/s %s", ms, 4.0 * N / (ms * 1e-3) / 1e9, ok ? "OK" : "!!");
        }
        std::printf("\n");
    }

    // ---------------- B. per-row counts ----------------
    const size_t RT = static_cast<size_t>(ROWS) * ROW_L;
    std::vector<int> rt(RT);
    make_tokens(rt, true, 99u);
    int *d_rt, *d_otok, *d_ocnt, *d_len;
    unsigned* d_dense;
    CUDA_CHECK(cudaMalloc(&d_rt, RT * 4)); CUDA_CHECK(cudaMalloc(&d_otok, RT * 4)); CUDA_CHECK(cudaMalloc(&d_ocnt, RT * 4));
    CUDA_CHECK(cudaMalloc(&d_len, ROWS * 4)); CUDA_CHECK(cudaMalloc(&d_dense, static_cast<size_t>(ROWS) * V * 4));
    CUDA_CHECK(cudaMemcpy(d_rt, rt.data(), RT * 4, cudaMemcpyHostToDevice));
    auto runDense = [&]() { CUDA_CHECK(cudaMemsetAsync(d_dense, 0, static_cast<size_t>(ROWS) * V * 4)); rows_dense<<<static_cast<unsigned>((RT + BLOCK - 1) / BLOCK), BLOCK>>>(d_rt, d_dense, ROWS); };
    auto runSparse = [&]() { rows_sparse<<<ROWS, BLOCK>>>(d_rt, d_otok, d_ocnt, d_len); };

    // references: per-row sorted (token, count)
    std::vector<std::map<int, int>> rowref(ROWS);
    for (int r = 0; r < ROWS; ++r) for (int i = 0; i < ROW_L; ++i) rowref[r][rt[static_cast<size_t>(r) * ROW_L + i]]++;

    runDense(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
    bool okD = true;
    {
        std::vector<unsigned> dense(static_cast<size_t>(ROWS) * V);
        CUDA_CHECK(cudaMemcpy(dense.data(), d_dense, dense.size() * 4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < ROWS && okD; ++r) {
            size_t nz = 0;
            for (int t = 0; t < V; ++t) if (dense[static_cast<size_t>(r) * V + t]) ++nz;
            okD = nz == rowref[r].size();
            for (const auto& [t, c] : rowref[r]) okD = okD && dense[static_cast<size_t>(r) * V + t] == static_cast<unsigned>(c);
        }
    }
    runSparse(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
    bool okS = true;
    {
        std::vector<int> ot(RT), oc(RT), ln(ROWS);
        CUDA_CHECK(cudaMemcpy(ot.data(), d_otok, RT * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(oc.data(), d_ocnt, RT * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ln.data(), d_len, ROWS * 4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < ROWS && okS; ++r) {
            okS = ln[r] == static_cast<int>(rowref[r].size());
            int u = 0;
            for (const auto& [t, c] : rowref[r]) {
                if (!okS) break;
                okS = ot[static_cast<size_t>(r) * ROW_L + u] == t && oc[static_cast<size_t>(r) * ROW_L + u] == c;
                ++u;
            }
        }
    }
    all_ok = all_ok && okD && okS;
    const float msD = benchmark(runDense), msS = benchmark(runSparse);
    std::printf("\nB. Per-row counts (%d x %d tokens)\n", ROWS, ROW_L);
    std::printf("   %-44s %9.1f us  output %6.1f MB  %s\n", "8. Dense [rows x V], clear + global atomics", msD * 1e3, ROWS * static_cast<double>(V) * 4 / 1e6, okD ? "OK" : "!!");
    std::printf("   %-44s %9.1f us  output %6.1f MB  %s\n", "9. Sparse, block radix sort per row", msS * 1e3, 2.0 * RT * 4 / 1e6, okS ? "OK" : "!!");

    std::printf("\n10. Part A columns = skew sweep. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_tok), static_cast<void*>(d_sorted), static_cast<void*>(d_uniq), static_cast<void*>(d_cnt),
                    static_cast<void*>(d_num), static_cast<void*>(d_counts), d_cub, static_cast<void*>(d_rt), static_cast<void*>(d_otok),
                    static_cast<void*>(d_ocnt), static_cast<void*>(d_len), static_cast<void*>(d_dense)})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — TOKEN COUNTS
// ============================================================================
//
//  #  | Strategy                     | Input reads | Atomics                  | Skew-sensitive | Use when
//  ---+------------------------------+-------------+--------------------------+----------------+------------------------------
//  1  | sequential                   | 1           | —                        | —              | reference
//  2  | global atomics               | 1           | N global                 | very           | uniform ids only
//  3  | warp aggregation             | 1           | <= N global (merged/warp)| less           | DEFAULT one-pass bincount
//  4  | multi-pass shared            | V / 12K     | shared + merges          | no             | small inputs, extreme skew
//  5  | hot-range privatization      | 1           | shared (hot) + global    | no (if hot known)| Zipf data, frequency-ordered ids
//  6  | sort + RLE + scatter         | ~3-4        | none                     | no             | deterministic, unique list needed
//  7  | CUB HistogramEven            | library     | library                  | library        | baseline
//  8  | per-row dense                | 1           | global, + 33 MB clear    | —              | never for penalties
//  9  | per-row sparse (block sort)  | 1           | none                     | no             | DEFAULT for repetition penalty
//
//  THE LESSONS:
//    1. When bins do not fit on chip: privatize a PART (range passes, hot set),
//       aggregate in the warp, or sort and run-length encode.
//    2. Output size can dominate input size: produce sparse results when
//       most bins are zero.
//    3. Real token streams are Zipf-distributed: test with skewed data.
// ============================================================================
