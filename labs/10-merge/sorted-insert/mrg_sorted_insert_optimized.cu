// ============================================================================
//  INCREMENTAL UPDATES OF A SORTED ARRAY (INSERT / DELETE BATCHES) — STRATEGIES
// ============================================================================
//  A large sorted array (an index, a sorted column, the key array of a
//  GPU hash-free dictionary) receives batches of new keys and of deletions.
//  Re-sorting everything per batch ignores that the base is already
//  sorted. N = 64M base keys; batches of M = 1K / 1M / 16M unsorted keys.
//    INSERT = sort the (small) batch + MERGE it into the base
//    DELETE = keep base keys that are not in the batch: a set difference
//             (sorted search + flags + ordered compaction)
//  And the systems question: merging every batch into 64M keys costs a
//  full pass each time; an LSM-style buffer (merge small runs together,
//  merge into the base rarely) amortizes it.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_sorted_insert_optimized.cu -o mrg_insert
//  Run:     ./mrg_insert
//
//  Strategy list:
//   INSERT ONE BATCH
//     1. Concatenate + CUB radix sort of N + M keys
//     2. CUB radix sort of the batch only + merge-path merge into the base (O(M log M + N + M))
//   MANY BATCHES
//     3a. 16 batches of 1M, each merged into the base (16 full merges)
//     3b. LSM-style: batches merged into a small level-1 run; level 1 merged into the base when it
//         reaches 4M keys (4 full merges instead of 16)
//   DELETE ONE BATCH
//     4. Sort the delete batch, flag base keys found in it (binary search), ordered compaction (CUB)
//   COMBINED
//     5. Batch-size sweep for 1 and 2: M = 1K / 1M / 16M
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

constexpr int N = 1 << 26;
constexpr int BLOCK = 256, ITEMS = 8, TILE = BLOCK * ITEMS;

__host__ __device__ __forceinline__ int merge_path(const unsigned* A, int na, const unsigned* B, int nb, int diag)
{
    int lo = diag - nb > 0 ? diag - nb : 0, hi = diag < na ? diag : na;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (A[mid] <= B[diag - 1 - mid]) lo = mid + 1; else hi = mid; }
    return lo;
}

__global__ void __launch_bounds__(BLOCK)
m_merge(const unsigned* __restrict__ A, int na, const unsigned* __restrict__ B, int nb, unsigned* __restrict__ C)
{
    __shared__ unsigned s_in[TILE], s_out[TILE];
    __shared__ int range[2];
    const int total = na + nb;
    const int d0 = blockIdx.x * TILE, d1 = min(d0 + TILE, total);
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

static void merge(const unsigned* A, int na, const unsigned* B, int nb, unsigned* C)
{
    m_merge<<<(na + nb + TILE - 1) / TILE, BLOCK>>>(A, na, B, nb, C);
}


// ============================================================
// 4. DELETE: SEARCH + FLAGS + ORDERED COMPACTION
// ============================================================
// Definition: keep[i] = base[i] not found in the sorted delete batch
//   (binary search, log M steps); CUB DeviceSelect::Flagged keeps the
//   base's order. (All copies of a deleted key are removed.)

__global__ void __launch_bounds__(BLOCK)
d_flags(const unsigned* __restrict__ base, int n, const unsigned* __restrict__ del, int m, uint8_t* __restrict__ keep)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n) return;
    const unsigned x = base[i];
    int lo = 0, hi = m;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (__ldg(&del[mid]) < x) lo = mid + 1; else hi = mid; }
    keep[i] = !(lo < m && __ldg(&del[lo]) == x);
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
    std::printf("GPU: %s. Sorted base: %d keys. Inputs are never modified.\n\n", prop.name, N);
    const int MMAX = 1 << 24, CAP = N + MMAX;
    uint32_t s = 23u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    std::vector<unsigned> base(N);
    for (auto& x : base) x = rnd();
    std::sort(base.begin(), base.end());

    unsigned *d_base, *d_batch, *d_bs, *d_cat, *d_out, *d_x, *d_y, *d_l1, *d_l1b;
    uint8_t* d_keep;
    int* d_num;
    CUDA_CHECK(cudaMalloc(&d_base, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_batch, MMAX * 4ull)); CUDA_CHECK(cudaMalloc(&d_bs, MMAX * 4ull));
    CUDA_CHECK(cudaMalloc(&d_cat, CAP * 4ull)); CUDA_CHECK(cudaMalloc(&d_out, CAP * 4ull));
    CUDA_CHECK(cudaMalloc(&d_x, CAP * 4ull)); CUDA_CHECK(cudaMalloc(&d_y, CAP * 4ull));
    CUDA_CHECK(cudaMalloc(&d_l1, MMAX * 4ull)); CUDA_CHECK(cudaMalloc(&d_l1b, MMAX * 4ull));
    CUDA_CHECK(cudaMalloc(&d_keep, N)); CUDA_CHECK(cudaMalloc(&d_num, 4));
    CUDA_CHECK(cudaMemcpy(d_base, base.data(), N * 4ull, cudaMemcpyHostToDevice));
    size_t t1 = 0, t2 = 0, t3 = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, t1, d_cat, d_out, CAP));
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, t2, d_batch, d_bs, MMAX));
    CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, t3, d_base, d_keep, d_out, d_num, N));
    const size_t tmp_bytes = std::max({t1, t2, t3});
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
    bool all_ok = true;

    // ---------------- 1 / 2 / 5: one insert batch ----------------
    std::printf("Insert one batch\n  %-8s %-46s %10s %8s\n", "M", "Strategy", "ms", "sorted");
    std::printf("  %s\n", std::string(78, '-').c_str());
    std::vector<unsigned> got(CAP);
    for (int M : {1 << 10, 1 << 20, 1 << 24}) {
        std::vector<unsigned> batch(M);
        for (auto& x : batch) x = rnd();
        std::vector<unsigned> sb(batch), ref(N + M);
        std::sort(sb.begin(), sb.end());
        std::merge(base.begin(), base.end(), sb.begin(), sb.end(), ref.begin());
        CUDA_CHECK(cudaMemcpy(d_batch, batch.data(), M * 4ull, cudaMemcpyHostToDevice));
        unsigned* result = nullptr;
        const std::vector<std::pair<const char*, std::function<void()>>> st = {
            {"1. Concatenate + radix sort of N + M", [&]() {
                CUDA_CHECK(cudaMemcpyAsync(d_cat, d_base, N * 4ull, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpyAsync(d_cat + N, d_batch, M * 4ull, cudaMemcpyDeviceToDevice));
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, d_cat, d_out, N + M)); result = d_out; }},
            {"2. Sort batch + merge-path merge", [&]() {
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, d_batch, d_bs, M));
                merge(d_base, N, d_bs, M, d_out); result = d_out; }},
        };
        for (const auto& [name, run] : st) {
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), result, (N + M) * 4ull, cudaMemcpyDeviceToHost));
            const bool ok = std::equal(ref.begin(), ref.end(), got.begin());
            all_ok = all_ok && ok;
            std::printf("  %-8d %-46s %10.3f %8s\n", M, name, benchmark(run), ok ? "yes" : "NO");
        }
    }

    // ---------------- 3: many batches, eager vs LSM ----------------
    {
        const int B = 16, M = 1 << 20, L1_LIMIT = 1 << 22;
        std::vector<std::vector<unsigned>> batches(B, std::vector<unsigned>(M));
        std::vector<unsigned> all(base);
        for (auto& bt : batches) { for (auto& x : bt) x = rnd(); all.insert(all.end(), bt.begin(), bt.end()); }
        std::sort(all.begin(), all.end());
        std::vector<unsigned> hb(static_cast<size_t>(B) * M);
        for (int b = 0; b < B; ++b) std::copy(batches[b].begin(), batches[b].end(), hb.begin() + static_cast<size_t>(b) * M);
        unsigned* d_batches = nullptr;
        CUDA_CHECK(cudaMalloc(&d_batches, hb.size() * 4));
        CUDA_CHECK(cudaMemcpy(d_batches, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
        unsigned* final_ptr = nullptr;
        int final_n = 0;
        auto eager = [&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x, d_base, N * 4ull, cudaMemcpyDeviceToDevice));
            unsigned *cur = d_x, *nxt = d_y;
            int n = N;
            for (int b = 0; b < B; ++b) {
                size_t t = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, t, d_batches + static_cast<size_t>(b) * M, d_bs, M));
                merge(cur, n, d_bs, M, nxt); n += M; std::swap(cur, nxt);
            }
            final_ptr = cur; final_n = n;
        };
        auto lsm = [&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_x, d_base, N * 4ull, cudaMemcpyDeviceToDevice));
            unsigned *cur = d_x, *nxt = d_y, *l1 = d_l1, *l1n = d_l1b;
            int n = N, n1 = 0;
            for (int b = 0; b < B; ++b) {
                size_t t = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, t, d_batches + static_cast<size_t>(b) * M, d_bs, M));
                merge(l1, n1, d_bs, M, l1n); n1 += M; std::swap(l1, l1n);          // cheap: level 1 is small
                if (n1 >= L1_LIMIT || b == B - 1) { merge(cur, n, l1, n1, nxt); n += n1; n1 = 0; std::swap(cur, nxt); }
            }
            final_ptr = cur; final_n = n;
        };
        std::printf("\n16 insert batches of 1M into %d keys\n  %-56s %10s %8s\n", N, "Strategy", "ms", "sorted");
        std::printf("  %s\n", std::string(78, '-').c_str());
        for (int k = 0; k < 2; ++k) {
            const std::function<void()> run = k == 0 ? std::function<void()>(eager) : std::function<void()>(lsm);
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<unsigned> g(final_n);
            CUDA_CHECK(cudaMemcpy(g.data(), final_ptr, final_n * 4ull, cudaMemcpyDeviceToHost));
            const bool ok = g == all;
            all_ok = all_ok && ok;
            std::printf("  %-56s %10.3f %8s\n", k == 0 ? "3a. Merge every batch into the base (16 big merges)" : "3b. LSM: level-1 run, base merge every 4M keys (4 big)",
                        benchmark(run), ok ? "yes" : "NO");
        }
        CUDA_CHECK(cudaFree(d_batches));
    }

    // ---------------- 4: delete one batch ----------------
    {
        const int M = 1 << 20;
        std::vector<unsigned> del(M);
        for (auto& x : del) x = base[rnd() % N];                  // keys that exist
        std::sort(del.begin(), del.end());
        std::vector<unsigned> ref;                                // every copy of a deleted key is removed
        for (unsigned x : base) if (!std::binary_search(del.begin(), del.end(), x)) ref.push_back(x);
        CUDA_CHECK(cudaMemcpy(d_bs, del.data(), M * 4ull, cudaMemcpyHostToDevice));
        auto run = [&]() {
            d_flags<<<N / BLOCK, BLOCK>>>(d_base, N, d_bs, M, d_keep);
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::Flagged(d_tmp, b, d_base, d_keep, d_out, d_num, N));
        };
        run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        int cnt = 0;
        CUDA_CHECK(cudaMemcpy(&cnt, d_num, 4, cudaMemcpyDeviceToHost));
        bool ok = cnt == static_cast<int>(ref.size());
        if (ok) { std::vector<unsigned> g(cnt); CUDA_CHECK(cudaMemcpy(g.data(), d_out, cnt * 4ull, cudaMemcpyDeviceToHost)); ok = g == ref; }
        all_ok = all_ok && ok;
        std::printf("\nDelete a batch of %d existing keys\n  %-56s %10.3f %8s\n", M, "4. Search + flags + ordered compaction (CUB Flagged)", benchmark(run), ok ? "yes" : "NO");
    }
    std::printf("\n5. Batch-size sweep = the first table. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_base), static_cast<void*>(d_batch), static_cast<void*>(d_bs), static_cast<void*>(d_cat), static_cast<void*>(d_out),
                    static_cast<void*>(d_x), static_cast<void*>(d_y), static_cast<void*>(d_l1), static_cast<void*>(d_l1b), static_cast<void*>(d_keep),
                    static_cast<void*>(d_num), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SORTED INSERT / DELETE
// ============================================================================
//
//  #   | Strategy                        | Cost per batch             | Use when
//  ----+---------------------------------+----------------------------+-------------------------------------
//  1   | re-sort N + M                   | ~4 radix passes of N + M   | batch comparable to the base
//  2   | sort batch + merge              | sort M + 1 pass of N + M   | DEFAULT single insert
//  3a  | merge every batch               | 1 pass of N per batch      | few batches, reads must see one run
//  3b  | LSM level-1 buffer              | amortized N / (L1 / M)     | streams of inserts (queries check 2 runs)
//  4   | search + flags + compaction     | N log M + 1 compaction     | DEFAULT batch delete
//
//  THE LESSONS:
//    1. Never re-sort what is already sorted: sort the batch, then merge.
//    2. A merge costs a pass over the base: buffer small updates and merge them in bulk (LSM trees).
//    3. Deletion is a set difference: flags from a sorted search + an ordered compaction.
// ============================================================================
