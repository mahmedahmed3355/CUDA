// ============================================================================
//  K-WAY MERGE OF SORTED RUNS — OPTIMIZATION STRATEGIES
// ============================================================================
//  Merge K sorted runs into one sorted array: the last phase of external
//  sorting (runs sorted in chunks that fit memory), merging sorted shards
//  from multiple GPUs/nodes, LSM-tree compaction, combining per-thread or
//  per-block sorted results. 32M keys in K = 8 / 64 / 1,024 runs.
//  On a CPU this is a heap of K cursors (inherently sequential). On a GPU:
//    - ignore the runs and sort everything (radix sort is data-oblivious)
//    - a TREE of 2-way merges: log2(K) rounds, each a balanced merge path
//    - for a few order statistics (median, percentiles) no merge at all:
//      multi-way SELECTION with K binary searches per step
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_k_way_merge_optimized.cu -o mrg_kway
//  Run:     ./mrg_kway
//
//  Strategy list:
//   BASIC
//     1. Sort the concatenation with CUB radix sort (sortedness ignored)
//     2. Pairwise merge tree, ONE LAUNCH PER PAIR (merge path kernel per pair)
//   ADVANCED
//     3. Pairwise merge tree, ONE LAUNCH PER ROUND: every block finds its pair from a tile prefix
//        table (K/2 merges in one grid) -> log2(K) launches in total
//     4. Pairwise tree with thrust::merge per pair (library, one call per pair)
//   COMBINED
//     5. Run-count sweep K = 8 / 64 / 1,024
//     6. Multi-way selection without merging: the global d-th smallest key by bisection on the value,
//        counting with K binary searches per step (median and 99th percentile)
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/execution_policy.h>
#include <thrust/merge.h>

#include <algorithm>
#include <cmath>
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

constexpr int TOTAL = 1 << 25;
constexpr int BLOCK = 256, ITEMS = 8, TILE = BLOCK * ITEMS;

__host__ __device__ __forceinline__ int merge_path(const unsigned* A, int na, const unsigned* B, int nb, int diag)
{
    int lo = diag - nb > 0 ? diag - nb : 0, hi = diag < na ? diag : na;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (A[mid] <= B[diag - 1 - mid]) lo = mid + 1; else hi = mid; }
    return lo;
}

// one 2,048-output tile of the merge of A and B into C (merge path, smem staging)
__device__ __forceinline__ void merge_tile(const unsigned* A, int na, const unsigned* B, int nb, unsigned* C, int tile,
                                           unsigned* s_in, unsigned* s_out, int* range)
{
    const int total = na + nb;
    const int d0 = tile * TILE, d1 = min(d0 + TILE, total);
    if (threadIdx.x == 0) { range[0] = merge_path(A, na, B, nb, d0); range[1] = merge_path(A, na, B, nb, d1); }
    __syncthreads();
    const int a0 = range[0], a1 = range[1], b0 = d0 - a0, b1 = d1 - a1;
    const int alen = a1 - a0, blen = b1 - b0, n = alen + blen;
    for (int k = threadIdx.x; k < n; k += BLOCK) s_in[k] = k < alen ? A[a0 + k] : B[b0 + (k - alen)];
    __syncthreads();
    const unsigned* sA = s_in;
    const unsigned* sB = s_in + alen;
    const int diag = min(static_cast<int>(threadIdx.x) * ITEMS, n);
    int i = merge_path(sA, alen, sB, blen, diag), j = diag - i;
    for (int q = 0; q < ITEMS && diag + q < n; ++q) {
        const bool takeA = j >= blen || (i < alen && sA[i] <= sB[j]);
        s_out[diag + q] = takeA ? sA[i++] : sB[j++];
    }
    __syncthreads();
    for (int k = threadIdx.x; k < n; k += BLOCK) C[d0 + k] = s_out[k];
}


// ============================================================
// 2. ONE LAUNCH PER PAIR
// ============================================================
// Definition: round r merges runs (2p, 2p+1); the host launches one merge
//   path grid per pair. Simple, but K/2 + K/4 + ... = K-1 launches: for
//   K = 1,024 that is 1,023 launches, most of them small (launch-bound).

__global__ void __launch_bounds__(BLOCK)
k_merge_pair(const unsigned* __restrict__ A, int na, const unsigned* __restrict__ B, int nb, unsigned* __restrict__ C)
{
    __shared__ unsigned s_in[TILE], s_out[TILE];
    __shared__ int range[2];
    merge_tile(A, na, B, nb, C, blockIdx.x, s_in, s_out, range);
}


// ============================================================
// 3. ONE LAUNCH PER ROUND
// ============================================================
// Definition: tile_prefix[p] = number of tiles of pairs 0..p-1. Block b
//   finds its pair p by binary search in tile_prefix (shared by the grid),
//   then merges tile (b - tile_prefix[p]) of pair p. An unpaired last run
//   is "merged" with an empty run (a copy).
// Idea: batch all independent merges of a round into one balanced grid:
//   log2(K) launches instead of K - 1.

__global__ void __launch_bounds__(BLOCK)
k_merge_round(const unsigned* __restrict__ src, unsigned* __restrict__ dst, const int* __restrict__ off, int runs,
              const int* __restrict__ tile_prefix, int pairs)
{
    __shared__ unsigned s_in[TILE], s_out[TILE];
    __shared__ int range[2];
    __shared__ int pair;
    if (threadIdx.x == 0) {
        int lo = 0, hi = pairs;                                   // largest p with tile_prefix[p] <= blockIdx.x
        while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (tile_prefix[mid] <= static_cast<int>(blockIdx.x)) lo = mid; else hi = mid; }
        pair = lo;
    }
    __syncthreads();
    const int p = pair;
    const int ra = 2 * p, rb = 2 * p + 1;
    const int a0 = off[ra], na = off[ra + 1] - a0;
    const int nb = rb < runs ? off[rb + 1] - off[rb] : 0;
    merge_tile(src + a0, na, src + a0 + na, nb, dst + a0, blockIdx.x - tile_prefix[p], s_in, s_out, range);
}


// ============================================================
// 6. MULTI-WAY SELECTION (no merge)
// ============================================================
// The d-th smallest key (0-based) over K runs is the smallest v with
// count(keys <= v) >= d + 1; count(v) = sum over runs of upper_bound(run, v).
// Bisection over the 32-bit value range: 32 steps x K binary searches.
// One block: thread r searches run r (K <= 1,024), block reduction.

__global__ void __launch_bounds__(1024)
k_select(const unsigned* __restrict__ data, const int* __restrict__ off, int runs, long long d, unsigned* __restrict__ out)
{
    __shared__ typename cub::BlockReduce<long long, 1024>::TempStorage red;
    __shared__ unsigned lo_s, hi_s;
    if (threadIdx.x == 0) { lo_s = 0; hi_s = 0xffffffffu; }
    __syncthreads();
    for (int step = 0; step < 33; ++step) {
        const unsigned lo = lo_s, hi = hi_s;
        if (lo >= hi) break;                                      // uniform: all threads read the same values
        const unsigned mid = lo + ((hi - lo) >> 1);
        long long c = 0;
        if (static_cast<int>(threadIdx.x) < runs) {
            const unsigned* r = data + off[threadIdx.x];
            int a = 0, b = off[threadIdx.x + 1] - off[threadIdx.x];
            while (a < b) { const int m = (a + b) >> 1; if (r[m] <= mid) a = m + 1; else b = m; }
            c = a;
        }
        const long long total = cub::BlockReduce<long long, 1024>(red).Sum(c);
        __syncthreads();
        if (threadIdx.x == 0) { if (total >= d + 1) hi_s = mid; else lo_s = mid + 1; }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = lo_s;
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
    for (int i = 0; i < 3; ++i) launch();
    CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b)); CUDA_CHECK(cudaGetLastError());
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
    return ms / 3;
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s. %d keys in K sorted runs. Inputs are never modified (merges ping-pong in scratch buffers).\n\n", prop.name, TOTAL);
    unsigned *d_runs, *d_a, *d_b, *d_sel;
    int *d_off, *d_tp, *d_off_round;
    CUDA_CHECK(cudaMalloc(&d_runs, TOTAL * 4ull)); CUDA_CHECK(cudaMalloc(&d_a, TOTAL * 4ull)); CUDA_CHECK(cudaMalloc(&d_b, TOTAL * 4ull));
    CUDA_CHECK(cudaMalloc(&d_sel, 4)); CUDA_CHECK(cudaMalloc(&d_off, 1025 * 4)); CUDA_CHECK(cudaMalloc(&d_tp, 1025 * 4)); CUDA_CHECK(cudaMalloc(&d_off_round, 1025 * 4));
    size_t tmp_bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, tmp_bytes, d_runs, d_a, TOTAL));
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
    bool all_ok = true;
    uint32_t s = 11u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    std::vector<unsigned> h(TOTAL), ref(TOTAL), got(TOTAL);
    for (auto& x : h) x = rnd();
    ref = h;
    std::sort(ref.begin(), ref.end());

    for (int K : {8, 64, 1024}) {
        // K runs of equal length, each sorted
        std::vector<int> off(K + 1);
        for (int r = 0; r <= K; ++r) off[r] = static_cast<int>(static_cast<long long>(TOTAL) * r / K);
        std::vector<unsigned> runs(h);
        for (int r = 0; r < K; ++r) std::sort(runs.begin() + off[r], runs.begin() + off[r + 1]);
        CUDA_CHECK(cudaMemcpy(d_runs, runs.data(), TOTAL * 4ull, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_off, off.data(), (K + 1) * 4, cudaMemcpyHostToDevice));

        unsigned* result = nullptr;
        // generic tree driver: mode 0 = launch per pair, 1 = launch per round, 2 = thrust per pair
        auto tree = [&](int mode) {
            CUDA_CHECK(cudaMemcpyAsync(d_a, d_runs, TOTAL * 4ull, cudaMemcpyDeviceToDevice));
            std::vector<int> cur(off);
            unsigned *src = d_a, *dst = d_b;
            while (cur.size() > 2) {
                const int runs_n = static_cast<int>(cur.size()) - 1, pairs = (runs_n + 1) / 2;
                std::vector<int> next;
                std::vector<int> tp(pairs + 1, 0);
                for (int p = 0; p < pairs; ++p) {
                    next.push_back(cur[2 * p]);
                    const int len = cur[std::min(2 * p + 2, runs_n)] - cur[2 * p];
                    tp[p + 1] = tp[p] + (len + TILE - 1) / TILE;
                }
                next.push_back(cur[runs_n]);
                if (mode == 1) {
                    CUDA_CHECK(cudaMemcpyAsync(d_off_round, cur.data(), (runs_n + 1) * 4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpyAsync(d_tp, tp.data(), (pairs + 1) * 4, cudaMemcpyHostToDevice));
                    k_merge_round<<<tp[pairs], BLOCK>>>(src, dst, d_off_round, runs_n, d_tp, pairs);
                } else {
                    for (int p = 0; p < pairs; ++p) {
                        const int a0 = cur[2 * p], na = cur[2 * p + 1] - a0;
                        const int nb = 2 * p + 1 < runs_n ? cur[2 * p + 2] - cur[2 * p + 1] : 0;
                        if (mode == 0) k_merge_pair<<<(na + nb + TILE - 1) / TILE, BLOCK>>>(src + a0, na, src + a0 + na, nb, dst + a0);
                        else thrust::merge(thrust::device, src + a0, src + a0 + na, src + a0 + na, src + a0 + na + nb, dst + a0);
                    }
                }
                cur.swap(next);
                std::swap(src, dst);
            }
            result = src;
        };
        const std::vector<std::pair<const char*, std::function<void()>>> st = {
            {"1. CUB radix sort of the concatenation", [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, d_runs, d_a, TOTAL)); result = d_a; }},
            {"2. Merge tree, one launch per pair",     [&]() { tree(0); }},
            {"3. Merge tree, one launch per round",    [&]() { tree(1); }},
            {"4. Merge tree, thrust::merge per pair",  [&]() { tree(2); }},
        };
        std::printf("K = %d runs of %d keys (%d merge rounds)\n", K, TOTAL / K, static_cast<int>(std::log2(K) + 0.5));
        std::printf("  %-44s %10s %12s %8s\n", "Strategy", "ms", "Mkeys/s", "sorted");
        std::printf("  %s\n", std::string(78, '-').c_str());
        for (const auto& [name, run] : st) {
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), result, TOTAL * 4ull, cudaMemcpyDeviceToHost));
            const bool ok = got == ref;
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-44s %10.3f %12.0f %8s\n", name, ms, TOTAL / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
        }
        // ---- 6. multi-way selection ----
        for (double qtl : {0.5, 0.99}) {
            const long long d = static_cast<long long>(qtl * (TOTAL - 1));
            auto sel = [&]() { k_select<<<1, 1024>>>(d_runs, d_off, K, d, d_sel); };
            sel(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            unsigned v = 0;
            CUDA_CHECK(cudaMemcpy(&v, d_sel, 4, cudaMemcpyDeviceToHost));
            const bool ok = v == ref[d];
            all_ok = all_ok && ok;
            std::printf("  6. %-41s %10.3f %12s %8s\n", qtl == 0.5 ? "Multi-way selection: median" : "Multi-way selection: 99th percentile",
                        benchmark(sel), "-", ok ? "yes" : "NO");
        }
        std::printf("\n");
    }
    std::printf("5. Run-count sweep = the three tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_runs), static_cast<void*>(d_a), static_cast<void*>(d_b), static_cast<void*>(d_sel), static_cast<void*>(d_off),
                    static_cast<void*>(d_tp), static_cast<void*>(d_off_round), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — K-WAY MERGE
// ============================================================================
//
//  #  | Strategy                       | Passes over data   | Launches        | Use when
//  ---+--------------------------------+--------------------+-----------------+---------------------------------
//  1  | radix sort of everything       | 4 digit passes     | ~4-8            | large K (runs give little)
//  2  | merge tree, launch per pair    | log2 K             | K - 1           | small K only
//  3  | merge tree, launch per round   | log2 K             | log2 K          | DEFAULT for small/medium K
//  4  | thrust::merge per pair         | log2 K             | K - 1 (+ temp)  | quick library solution
//  6  | multi-way selection            | 32 x K searches    | 1               | quantiles without merging
//
//  THE LESSONS:
//    1. A k-way merge on a GPU = a tree of balanced 2-way merges; batch each round into one grid.
//    2. When log2 K reaches the number of radix passes, just sort.
//    3. Order statistics over many sorted runs need only binary searches (co-rank / selection).
// ============================================================================
