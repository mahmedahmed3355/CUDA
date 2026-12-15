// ============================================================================
//  CO-RANK SELECTION: k-TH ELEMENT OF THE UNION OF SORTED ARRAYS — STRATEGIES
// ============================================================================
//  The k-th smallest element of A u B (both sorted) without merging:
//  medians and quantiles of combined distributions, splitting work for
//  parallel merges, order statistics over sharded sorted data, "median of
//  two sorted arrays" in batch.
//  CO-RANK (the merge-path diagonal search): i = number of A elements among
//  the first k of the stable merge, found by binary search in
//  O(log min(|A|, |B|)); then merged[k] = A[i] if (i < |A| and (k - i >= |B|
//  or A[i] <= B[k - i])) else B[k - i]. Merge path IS co-rank applied at
//  regularly spaced k.
//    A. One pair of 32M + 32M keys, Q queries k (Q = 1K / 1M / 64M)
//    B. 4M independent small pairs (8..64 keys each): the median of each pair
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_corank_selection_optimized.cu -o mrg_corank
//  Run:     ./mrg_corank
//
//  Strategy list:
//   A. MANY QUERIES ON ONE PAIR
//     1. Merge everything (merge path), then gather C[k] for every query
//     2. Co-rank per query: one diagonal binary search (~25 steps) + one comparison
//     3. Value-space bisection per query: 32 steps, each counting with two binary searches
//   B. BATCHED SMALL PAIRS (median of every pair)
//     4. Thread per pair: walk the two-pointer merge up to position k (linear)
//     5. Thread per pair: co-rank binary search (logarithmic)
//   COMBINED
//     6. Query-count sweep: merging wins when Q is comparable to |A| + |B|
// ============================================================================

#include <cuda_runtime.h>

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

constexpr int NA = 1 << 25, NB = 1 << 25, TOTAL = NA + NB;
constexpr int BLOCK = 256, ITEMS = 8, TILE = BLOCK * ITEMS;

__host__ __device__ __forceinline__ int corank(const unsigned* A, int na, const unsigned* B, int nb, int k)
{
    int lo = k - nb > 0 ? k - nb : 0, hi = k < na ? k : na;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (A[mid] <= B[k - 1 - mid]) lo = mid + 1; else hi = mid; }
    return lo;
}
__host__ __device__ __forceinline__ unsigned kth(const unsigned* A, int na, const unsigned* B, int nb, int k)
{
    const int i = corank(A, na, B, nb, k), j = k - i;
    return (i < na && (j >= nb || A[i] <= B[j])) ? A[i] : B[j];
}


// ============================================================
// 1. MERGE EVERYTHING, THEN GATHER
// ============================================================

__global__ void __launch_bounds__(BLOCK)
c_merge(const unsigned* __restrict__ A, const unsigned* __restrict__ B, unsigned* __restrict__ C)
{
    __shared__ unsigned s_in[TILE], s_out[TILE];
    __shared__ int range[2];
    const int d0 = blockIdx.x * TILE, d1 = min(d0 + TILE, TOTAL);
    if (threadIdx.x == 0) { range[0] = corank(A, NA, B, NB, d0); range[1] = corank(A, NA, B, NB, d1); }
    __syncthreads();
    const int a0 = range[0], a1 = range[1], b0 = d0 - a0, b1 = d1 - a1;
    const int alen = a1 - a0, blen = b1 - b0, n = alen + blen;
    for (int k = threadIdx.x; k < n; k += BLOCK) s_in[k] = k < alen ? A[a0 + k] : B[b0 + (k - alen)];
    __syncthreads();
    const unsigned* sA = s_in;
    const unsigned* sB = s_in + alen;
    const int diag = min(static_cast<int>(threadIdx.x) * ITEMS, n);
    int i = corank(sA, alen, sB, blen, diag), j = diag - i;
    for (int q = 0; q < ITEMS && diag + q < n; ++q) s_out[diag + q] = (j >= blen || (i < alen && sA[i] <= sB[j])) ? sA[i++] : sB[j++];
    __syncthreads();
    for (int k = threadIdx.x; k < n; k += BLOCK) C[d0 + k] = s_out[k];
}

__global__ void __launch_bounds__(BLOCK)
c_gather(const unsigned* __restrict__ C, const int* __restrict__ ks, int q, unsigned* __restrict__ out)
{
    const int t = blockIdx.x * BLOCK + threadIdx.x;
    if (t < q) out[t] = C[ks[t]];
}


// ============================================================
// 2. CO-RANK PER QUERY
// ============================================================
// Definition: one diagonal binary search over min(|A|, |B|) + one compare.
// Advantages: O(log) per query, no intermediate array.
// Disadvantages: ~25 dependent random loads per query (cache misses).

__global__ void __launch_bounds__(BLOCK)
c_corank(const unsigned* __restrict__ A, const unsigned* __restrict__ B, const int* __restrict__ ks, int q, unsigned* __restrict__ out)
{
    const int t = blockIdx.x * BLOCK + threadIdx.x;
    if (t < q) out[t] = kth(A, NA, B, NB, ks[t]);
}


// ============================================================
// 3. VALUE-SPACE BISECTION PER QUERY
// ============================================================
// Definition: smallest v with count(A <= v) + count(B <= v) >= k + 1;
//   32 bisection steps on the 32-bit value, each with two binary searches.
// Idea: works for K arrays (see k-way-merge), but for two arrays it costs
//   ~32 x 2 x 25 loads vs ~25 for co-rank: index-space search is better.

__device__ __forceinline__ int count_le(const unsigned* a, int n, unsigned v)
{
    int lo = 0, hi = n;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (__ldg(&a[mid]) <= v) lo = mid + 1; else hi = mid; }
    return lo;
}

__global__ void __launch_bounds__(BLOCK)
c_value_bisect(const unsigned* __restrict__ A, const unsigned* __restrict__ B, const int* __restrict__ ks, int q, unsigned* __restrict__ out)
{
    const int t = blockIdx.x * BLOCK + threadIdx.x;
    if (t >= q) return;
    const long long target = static_cast<long long>(ks[t]) + 1;
    unsigned lo = 0, hi = 0xffffffffu;
    while (lo < hi) {
        const unsigned mid = lo + ((hi - lo) >> 1);
        if (count_le(A, NA, mid) + static_cast<long long>(count_le(B, NB, mid)) >= target) hi = mid; else lo = mid + 1;
    }
    out[t] = lo;
}


// ============================================================
// 4 / 5. BATCHED SMALL PAIRS: MEDIAN OF EACH PAIR
// ============================================================
// 4: walk the merge up to position k = (na + nb) / 2: O(k) steps.
// 5: co-rank: O(log min(na, nb)) steps.

__global__ void __launch_bounds__(BLOCK)
c_pair_walk(const unsigned* __restrict__ data, const int* __restrict__ offA, const int* __restrict__ offB, int pairs, unsigned* __restrict__ out)
{
    const int p = blockIdx.x * BLOCK + threadIdx.x;
    if (p >= pairs) return;
    const unsigned* A = data + offA[p];
    const unsigned* B = data + offB[p];
    const int na = offB[p] - offA[p], nb = offA[p + 1] - offB[p], k = (na + nb) / 2;
    int i = 0, j = 0;
    for (int s = 0; s < k; ++s) { if (j >= nb || (i < na && A[i] <= B[j])) ++i; else ++j; }
    out[p] = (i < na && (j >= nb || A[i] <= B[j])) ? A[i] : B[j];
}

__global__ void __launch_bounds__(BLOCK)
c_pair_corank(const unsigned* __restrict__ data, const int* __restrict__ offA, const int* __restrict__ offB, int pairs, unsigned* __restrict__ out)
{
    const int p = blockIdx.x * BLOCK + threadIdx.x;
    if (p >= pairs) return;
    const int na = offB[p] - offA[p], nb = offA[p + 1] - offB[p];
    out[p] = kth(data + offA[p], na, data + offB[p], nb, (na + nb) / 2);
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

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s.\n\n", prop.name);
    uint32_t s = 41u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    bool all_ok = true;

    // ---------------- A. many queries on one pair ----------------
    std::vector<unsigned> A(NA), B(NB), C(TOTAL);
    for (auto& x : A) x = rnd();
    for (auto& x : B) x = rnd() >> 1;                             // different distribution
    std::sort(A.begin(), A.end()); std::sort(B.begin(), B.end());
    std::merge(A.begin(), A.end(), B.begin(), B.end(), C.begin());
    const int QMAX = 1 << 26;
    unsigned *d_A, *d_B, *d_C, *d_out;
    int* d_k;
    CUDA_CHECK(cudaMalloc(&d_A, NA * 4ull)); CUDA_CHECK(cudaMalloc(&d_B, NB * 4ull)); CUDA_CHECK(cudaMalloc(&d_C, TOTAL * 4ull));
    CUDA_CHECK(cudaMalloc(&d_out, QMAX * 4ull)); CUDA_CHECK(cudaMalloc(&d_k, QMAX * 4ull));
    CUDA_CHECK(cudaMemcpy(d_A, A.data(), NA * 4ull, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_B, B.data(), NB * 4ull, cudaMemcpyHostToDevice));
    std::printf("A. |A| = |B| = %d; random query positions k\n  %-10s %-42s %10s %12s %8s\n", NA, "Q", "Strategy", "ms", "Mq/s", "exact");
    std::printf("  %s\n", std::string(88, '-').c_str());
    for (int Q : {1 << 10, 1 << 20, 1 << 26}) {
        std::vector<int> ks(Q);
        for (auto& k : ks) k = static_cast<int>(rnd() % TOTAL);
        CUDA_CHECK(cudaMemcpy(d_k, ks.data(), Q * 4ull, cudaMemcpyHostToDevice));
        const unsigned g = (Q + BLOCK - 1) / BLOCK;
        const std::vector<std::pair<const char*, std::function<void()>>> st = {
            {"1. Merge everything + gather C[k]", [&]() { c_merge<<<(TOTAL + TILE - 1) / TILE, BLOCK>>>(d_A, d_B, d_C); c_gather<<<g, BLOCK>>>(d_C, d_k, Q, d_out); }},
            {"2. Co-rank per query",              [&]() { c_corank<<<g, BLOCK>>>(d_A, d_B, d_k, Q, d_out); }},
            {"3. Value-space bisection per query", [&]() { c_value_bisect<<<g, BLOCK>>>(d_A, d_B, d_k, Q, d_out); }},
        };
        std::vector<unsigned> got(Q);
        for (const auto& [name, run] : st) {
            if (name[0] == '3' && Q > (1 << 20)) { std::printf("  %-10d %-42s %10s\n", Q, name, "skipped (slow)"); continue; }
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, Q * 4ull, cudaMemcpyDeviceToHost));
            bool ok = true;
            for (int t = 0; t < Q && ok; ++t) ok = got[t] == C[ks[t]];
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-10d %-42s %10.3f %12.1f %8s\n", Q, name, ms, Q / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
        }
    }

    // ---------------- B. batched small pairs ----------------
    {
        const int P = 1 << 22;
        std::vector<int> offA(P + 1), offB(P);
        std::vector<unsigned> data;
        data.reserve(static_cast<size_t>(P) * 72);
        std::vector<unsigned> ref(P);
        for (int p = 0; p < P; ++p) {
            const int na = 8 + static_cast<int>(rnd() % 57), nb = 8 + static_cast<int>(rnd() % 57);
            offA[p] = static_cast<int>(data.size());
            std::vector<unsigned> a(na), b(nb), m(na + nb);
            for (auto& x : a) x = rnd() % 100000;
            for (auto& x : b) x = rnd() % 100000;
            std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
            std::merge(a.begin(), a.end(), b.begin(), b.end(), m.begin());
            ref[p] = m[(na + nb) / 2];
            data.insert(data.end(), a.begin(), a.end());
            offB[p] = static_cast<int>(data.size());
            data.insert(data.end(), b.begin(), b.end());
        }
        offA[P] = static_cast<int>(data.size());
        unsigned *d_data, *d_med;
        int *d_offA, *d_offB;
        CUDA_CHECK(cudaMalloc(&d_data, data.size() * 4)); CUDA_CHECK(cudaMalloc(&d_med, P * 4ull));
        CUDA_CHECK(cudaMalloc(&d_offA, (P + 1) * 4ull)); CUDA_CHECK(cudaMalloc(&d_offB, P * 4ull));
        CUDA_CHECK(cudaMemcpy(d_data, data.data(), data.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_offA, offA.data(), (P + 1) * 4ull, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_offB, offB.data(), P * 4ull, cudaMemcpyHostToDevice));
        std::printf("\nB. Median of each of %d small pairs (8..64 keys per array)\n", P);
        for (int k = 0; k < 2; ++k) {
            auto run = [&]() {
                if (k == 0) c_pair_walk<<<(P + BLOCK - 1) / BLOCK, BLOCK>>>(d_data, d_offA, d_offB, P, d_med);
                else c_pair_corank<<<(P + BLOCK - 1) / BLOCK, BLOCK>>>(d_data, d_offA, d_offB, P, d_med);
            };
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<unsigned> got(P);
            CUDA_CHECK(cudaMemcpy(got.data(), d_med, P * 4ull, cudaMemcpyDeviceToHost));
            const bool ok = got == ref;
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-53s %10.3f %12.1f %8s\n", k == 0 ? "4. Thread per pair, walk the merge to k" : "5. Thread per pair, co-rank binary search",
                        ms, P / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
        }
        for (void* p : {static_cast<void*>(d_data), static_cast<void*>(d_med), static_cast<void*>(d_offA), static_cast<void*>(d_offB)}) CUDA_CHECK(cudaFree(p));
    }
    std::printf("\n6. Query-count sweep = table A. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_A), static_cast<void*>(d_B), static_cast<void*>(d_C), static_cast<void*>(d_out), static_cast<void*>(d_k)}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — CO-RANK SELECTION
// ============================================================================
//
//  #  | Strategy                         | Cost per query            | Use when
//  ---+----------------------------------+---------------------------+-------------------------------------
//  1  | merge everything + gather        | (|A|+|B|)/Q + 1 gather    | Q comparable to |A| + |B|
//  2  | co-rank per query                | log2 min(|A|,|B|) loads   | DEFAULT for Q << |A| + |B|
//  3  | value-space bisection            | 32 x 2 x log loads        | K > 2 arrays (see k-way merge)
//  4  | pair walk to k                   | O(k)                      | tiny pairs only
//  5  | pair co-rank                     | O(log)                    | DEFAULT batched pairs
//
//  THE LESSONS:
//    1. The merge-path search answers "what is at position k of the merge" without merging.
//    2. Search in index space (co-rank) for two arrays; value space only when there are many arrays.
//    3. Many queries amortize a full merge; few queries do not.
// ============================================================================
