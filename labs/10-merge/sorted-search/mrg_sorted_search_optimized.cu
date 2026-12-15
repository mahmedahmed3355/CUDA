// ============================================================================
//  SORTED SEARCH (VECTORIZED lower_bound) — OPTIMIZATION STRATEGIES
// ============================================================================
//  For each of Q queries, find lower_bound in a sorted array of N keys (the
//  first position with key >= query): bucketing values into sorted bins,
//  CSR row lookup ("which row owns nonzero k"), searchsorted / bucketize in
//  PyTorch, quantile assignment, interpolation-table lookups, B-tree index
//  probes in databases. N = 64M keys (256 MB, far bigger than L2).
//
//  A binary search is ~26 DEPENDENT memory loads for N = 64M; random
//  queries make each load a cache miss. The optimizations:
//    - make neighbouring threads follow the same path (sort the queries)
//    - keep the top of the search tree on chip (shared memory)
//    - change the LAYOUT so the hot top levels are contiguous (Eytzinger)
//    - when queries are sorted and numerous, replace Q log N searches by
//      ONE merge of queries with data: O(N + Q)
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_sorted_search_optimized.cu -o mrg_search
//  Run:     ./mrg_search
//
//  Strategy list:
//   BASIC
//     1. Binary search per query, random query order
//     2. Binary search on SORTED queries (cost includes sorting (query, id) and scattering results back)
//   ADVANCED
//     3. Two-level search: 4,096 splitters (every N/4096-th key) in shared memory, then a binary search
//        inside one 16K-key bucket in global memory
//     4. Eytzinger (BFS) layout: k -> 2k + (t[k] < x); the first levels share cache lines across queries
//     5. Merge-based search for sorted queries: merge path over (queries, data); a query's answer =
//        the number of data keys merged before it — O(N + Q) total
//     6. thrust::lower_bound (vectorized)
//   COMBINED
//     7. Query-count sweep: Q = 1M (searches win) vs Q = 64M (merge wins)
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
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

constexpr int N = 1 << 26;
constexpr int SPLIT = 4096, BUCKET = N / SPLIT;
constexpr int BLOCK = 256, ITEMS = 8, TILE = BLOCK * ITEMS;

__device__ __forceinline__ int lower_bound_range(const unsigned* a, int lo, int hi, unsigned x)
{
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (__ldg(&a[mid]) < x) lo = mid + 1; else hi = mid; }
    return lo;
}


// ============================================================
// 1 / 2. BINARY SEARCH PER QUERY
// ============================================================
// 1: random queries -> each of the ~26 loads is an independent cache miss.
// 2: queries sorted first (CUB SortPairs with their original ids): the 32
//    queries of a warp are close in value, follow almost the same path,
//    and share cache lines; the result is scattered back to the original
//    order. Sorting costs more than it saves unless queries are reused or
//    already sorted.

__global__ void __launch_bounds__(BLOCK)
q_binary(const unsigned* __restrict__ data, const unsigned* __restrict__ q, int nq, int* __restrict__ res)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < nq) res[i] = lower_bound_range(data, 0, N, q[i]);
}

__global__ void __launch_bounds__(BLOCK)
q_binary_scatter(const unsigned* __restrict__ data, const unsigned* __restrict__ qs, const int* __restrict__ qid, int nq, int* __restrict__ res)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < nq) res[qid[i]] = lower_bound_range(data, 0, N, qs[i]);
}


// ============================================================
// 3. TWO-LEVEL SEARCH WITH SHARED-MEMORY SPLITTERS
// ============================================================
// Definition: splitter[s] = data[s * BUCKET] for s < 4,096 (16 KB, loaded
//   by every block into shared memory). Step 1: binary search among the
//   splitters (12 steps, shared memory). Step 2: binary search inside
//   [ (s-1) * BUCKET, s * BUCKET ] in global memory (14 steps).
// Idea: the top 12 levels of the search tree come from shared memory.
// Disadvantages: every block reloads 16 KB of splitters (cheap relative to
//   millions of queries per launch with a grid-stride loop).

__global__ void __launch_bounds__(BLOCK)
q_two_level(const unsigned* __restrict__ data, const unsigned* __restrict__ split, const unsigned* __restrict__ q, int nq, int* __restrict__ res)
{
    __shared__ unsigned sp[SPLIT];
    for (int k = threadIdx.x; k < SPLIT; k += BLOCK) sp[k] = split[k];
    __syncthreads();
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < nq; i += gridDim.x * BLOCK) {
        const unsigned x = q[i];
        int lo = 0, hi = SPLIT;                                   // first splitter >= x
        while (lo < hi) { const int mid = (lo + hi) >> 1; if (sp[mid] < x) lo = mid + 1; else hi = mid; }
        // answer is in ((lo-1)*BUCKET, lo*BUCKET]
        const int a = lo == 0 ? 0 : (lo - 1) * BUCKET + 1, b = lo == SPLIT ? N : lo * BUCKET;
        res[i] = lo == 0 ? 0 : lower_bound_range(data, a, b, x);
    }
}


// ============================================================
// 4. EYTZINGER LAYOUT
// ============================================================
// Definition: store the sorted keys in BFS order of the implicit balanced
//   binary search tree: t[1] = median, children of k at 2k and 2k+1.
//   Search: k = 1; while (k <= N) k = 2k + (t[k] < x); then strip the
//   trailing 1-bits plus one (k >>= __ffs(~k)): k is the node of the
//   answer; rank[k] gives its sorted position (N if k == 0).
// Idea: the first ~10 levels occupy the first ~1,000 entries: shared by
//   ALL queries, they live in L1/L2; branch-free loop.
// Advantages: fewer cache misses than plain binary search; prefetch-friendly.
// Disadvantages: a separate layout (+ the rank array) must be built.

__global__ void __launch_bounds__(BLOCK)
q_eytzinger(const unsigned* __restrict__ t, const int* __restrict__ rank, const unsigned* __restrict__ q, int nq, int* __restrict__ res)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= nq) return;
    const unsigned x = q[i];
    unsigned k = 1;
    while (k <= static_cast<unsigned>(N)) k = 2 * k + (__ldg(&t[k]) < x);
    k >>= __ffs(~k);
    res[i] = k == 0 ? N : __ldg(&rank[k]);
}


// ============================================================
// 5. MERGE-BASED SEARCH (sorted queries)
// ============================================================
// Definition: merge path over A = sorted queries, B = data, queries win
//   ties. When query i is emitted, the number of data keys already merged
//   is exactly lower_bound(query i). Nothing else is written.
// Idea: Q binary searches cost Q log N random loads; one merge costs a
//   streaming read of N + Q keys.

__host__ __device__ __forceinline__ int merge_path(const unsigned* A, int na, const unsigned* B, int nb, int diag)
{
    int lo = diag - nb > 0 ? diag - nb : 0, hi = diag < na ? diag : na;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (A[mid] <= B[diag - 1 - mid]) lo = mid + 1; else hi = mid; }
    return lo;
}

__global__ void __launch_bounds__(BLOCK)
q_merge_search(const unsigned* __restrict__ qs, int nq, const unsigned* __restrict__ data, int* __restrict__ res_sorted)
{
    __shared__ unsigned s_in[TILE];
    __shared__ int range[2];
    const int total = nq + N;
    const int d0 = blockIdx.x * TILE, d1 = min(d0 + TILE, total);
    if (threadIdx.x == 0) { range[0] = merge_path(qs, nq, data, N, d0); range[1] = merge_path(qs, nq, data, N, d1); }
    __syncthreads();
    const int a0 = range[0], a1 = range[1], b0 = d0 - a0, b1 = d1 - a1;
    const int alen = a1 - a0, blen = b1 - b0, n = alen + blen;
    for (int k = threadIdx.x; k < n; k += BLOCK) s_in[k] = k < alen ? qs[a0 + k] : data[b0 + (k - alen)];
    __syncthreads();
    const unsigned* sA = s_in;
    const unsigned* sB = s_in + alen;
    const int diag = min(static_cast<int>(threadIdx.x) * ITEMS, n);
    int i = merge_path(sA, alen, sB, blen, diag), j = diag - i;
    for (int q = 0; q < ITEMS && diag + q < n; ++q) {
        if (j >= blen || (i < alen && sA[i] <= sB[j])) { res_sorted[a0 + i] = b0 + j; ++i; }
        else ++j;
    }
}


__global__ void __launch_bounds__(BLOCK)
q_scatter_back(const int* __restrict__ rs, const int* __restrict__ qid, int nq, int* __restrict__ res)
{
    const int k = blockIdx.x * BLOCK + threadIdx.x;
    if (k < nq) res[qid[k]] = rs[k];
}


// ============================================================
// HOST
// ============================================================

template <typename Launcher>
static float benchmark(Launcher launch)
{
    cudaEvent_t a{}, b{};
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    launch(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(a));
    for (int i = 0; i < 5; ++i) launch();
    CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b)); CUDA_CHECK(cudaGetLastError());
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
    return ms / 5;
}

static void build_eytzinger(const std::vector<unsigned>& a, std::vector<unsigned>& t, std::vector<int>& rank)
{
    // iterative in-order traversal of the implicit tree 1..N
    t.assign(a.size() + 1, 0); rank.assign(a.size() + 1, 0);
    const size_t n = a.size();
    size_t i = 0, k = 1;
    std::vector<size_t> stack;
    while (true) {
        while (k <= n) { stack.push_back(k); k = 2 * k; }
        if (stack.empty()) break;
        k = stack.back(); stack.pop_back();
        t[k] = a[i]; rank[k] = static_cast<int>(i); ++i;
        k = 2 * k + 1;
    }
}

int main()
{
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s. Sorted data: %d uint32 keys. Mq/s = queries answered per second.\n\n", prop.name, N);

    uint32_t s = 7u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    std::vector<unsigned> data(N);
    for (auto& x : data) x = rnd();
    std::sort(data.begin(), data.end());
    std::vector<unsigned> split(SPLIT), t;
    std::vector<int> rank;
    for (int k = 0; k < SPLIT; ++k) split[k] = data[static_cast<size_t>(k) * BUCKET];
    build_eytzinger(data, t, rank);

    const int QMAX = 1 << 26;
    unsigned *d_data, *d_split, *d_t, *d_q, *d_qs;
    int *d_rank, *d_res, *d_rs, *d_iota, *d_qid;
    CUDA_CHECK(cudaMalloc(&d_data, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_split, SPLIT * 4)); CUDA_CHECK(cudaMalloc(&d_t, (N + 1) * 4ull));
    CUDA_CHECK(cudaMalloc(&d_rank, (N + 1) * 4ull)); CUDA_CHECK(cudaMalloc(&d_q, QMAX * 4ull)); CUDA_CHECK(cudaMalloc(&d_qs, QMAX * 4ull));
    CUDA_CHECK(cudaMalloc(&d_res, QMAX * 4ull)); CUDA_CHECK(cudaMalloc(&d_rs, QMAX * 4ull)); CUDA_CHECK(cudaMalloc(&d_iota, QMAX * 4ull)); CUDA_CHECK(cudaMalloc(&d_qid, QMAX * 4ull));
    CUDA_CHECK(cudaMemcpy(d_data, data.data(), N * 4ull, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_split, split.data(), SPLIT * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_t, t.data(), (N + 1) * 4ull, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rank, rank.data(), (N + 1) * 4ull, cudaMemcpyHostToDevice));
    std::vector<int> iota(QMAX);
    std::iota(iota.begin(), iota.end(), 0);
    CUDA_CHECK(cudaMemcpy(d_iota, iota.data(), QMAX * 4ull, cudaMemcpyHostToDevice));
    size_t tmp_bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tmp_bytes, d_q, d_qs, d_iota, d_qid, QMAX));
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    bool all_ok = true;
    for (int nq : {1 << 20, 1 << 26}) {
        std::vector<unsigned> q(nq);
        for (auto& x : q) x = rnd();
        std::vector<int> ref(nq);
        for (int i = 0; i < nq; ++i) ref[i] = static_cast<int>(std::lower_bound(data.begin(), data.end(), q[i]) - data.begin());
        CUDA_CHECK(cudaMemcpy(d_q, q.data(), nq * 4ull, cudaMemcpyHostToDevice));
        const unsigned g = (nq + BLOCK - 1) / BLOCK;
        auto sort_queries = [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, b, d_q, d_qs, d_iota, d_qid, nq)); };
        const std::vector<std::pair<const char*, std::function<void()>>> st = {
            {"1. Binary search, random query order",     [&]() { q_binary<<<g, BLOCK>>>(d_data, d_q, nq, d_res); }},
            {"2. Sort queries + binary search + scatter", [&]() { sort_queries(); q_binary_scatter<<<g, BLOCK>>>(d_data, d_qs, d_qid, nq, d_res); }},
            {"3. Two-level: smem splitters + bucket",     [&]() { q_two_level<<<numSMs * 8, BLOCK>>>(d_data, d_split, d_q, nq, d_res); }},
            {"4. Eytzinger layout",                       [&]() { q_eytzinger<<<g, BLOCK>>>(d_t, d_rank, d_q, nq, d_res); }},
            {"5. Sort queries + merge-based search",      [&]() {
                sort_queries();
                q_merge_search<<<(nq + N + TILE - 1) / TILE, BLOCK>>>(d_qs, nq, d_data, d_rs);
                q_scatter_back<<<g, BLOCK>>>(d_rs, d_qid, nq, d_res); }},   // results back to the original query order
            {"6. thrust::lower_bound (vectorized)",       [&]() { thrust::lower_bound(thrust::device, d_data, d_data + N, d_q, d_q + nq, d_res); }},
        };
        std::printf("Q = %d random queries\n", nq);
        std::printf("  %-46s %10s %10s %8s\n", "Strategy", "ms", "Mq/s", "exact");
        std::printf("  %s\n", std::string(80, '-').c_str());
        std::vector<int> got(nq);
        for (const auto& [name, run] : st) {
            CUDA_CHECK(cudaMemset(d_res, 0xff, nq * 4ull));
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_res, nq * 4ull, cudaMemcpyDeviceToHost));
            bool ok;
            ok = got == ref;
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-46s %10.3f %10.0f %8s\n", name, ms, nq / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
        }
        std::printf("\n");
    }
    std::printf("7. Query-count sweep = the two tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_data), static_cast<void*>(d_split), static_cast<void*>(d_t), static_cast<void*>(d_rank), static_cast<void*>(d_q),
                    static_cast<void*>(d_qs), static_cast<void*>(d_res), static_cast<void*>(d_rs), static_cast<void*>(d_iota), static_cast<void*>(d_qid), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SORTED SEARCH
// ============================================================================
//
//  #  | Strategy                         | Global loads per query     | Extra work           | Use when
//  ---+----------------------------------+----------------------------+----------------------+--------------------------
//  1  | binary search, random order      | ~26 dependent, uncached    | —                    | few queries
//  2  | sorted queries + binary search   | ~26, shared by the warp    | sort + scatter       | queries already sorted
//  3  | smem splitters + bucket search   | ~14                        | 16 KB smem per block | DEFAULT random queries
//  4  | Eytzinger layout                 | ~26, top levels cached     | layout + rank array  | static data, many lookups
//  5  | merge-based search               | streaming (N + Q) / Q      | sort queries         | Q comparable to N
//  6  | thrust::lower_bound              | library                    | —                    | production
//
//  THE LESSONS:
//    1. Binary search is latency-bound: cache the top levels (shared memory or a cache-friendly layout).
//    2. Coherent (sorted) queries share their paths.
//    3. Many sorted queries: merge instead of search (O(N + Q) vs O(Q log N)).
// ============================================================================
