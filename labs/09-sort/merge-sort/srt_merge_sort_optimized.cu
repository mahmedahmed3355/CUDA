// ============================================================================
//  DEVICE-WIDE MERGE SORT — OPTIMIZATION STRATEGIES
// ============================================================================
//  Merge sort works with ANY comparator (radix sort needs keys that can be
//  turned into bits): structs, multi-key orders, strings, user lambdas.
//  Plan: sort tiles of 2,048 keys on chip (block sort), then log2(N / 2048)
//  merge passes, each merging pairs of sorted runs of width w into runs of
//  width 2w. 16M uint32 keys; plus a struct sort with a custom comparator.
//
//  The question is how to parallelize ONE merge of two long runs:
//    - one thread per merge: the last pass is a single thread merging 16M keys
//    - one thread per OUTPUT element using binary search (rank merge)
//    - MERGE PATH: split the output into equal chunks with a diagonal binary
//      search; each block/thread merges an equal share sequentially
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo srt_merge_sort_optimized.cu -o srt_merge
//  Run:     ./srt_merge
//
//  Strategy list (all start from tiles sorted with cub::BlockMergeSort):
//   BASIC
//     1. Merge passes with one thread per pair of runs (parallelism halves every pass)
//   ADVANCED
//     2. Rank merge: thread per element, final position = own index + binary-search rank in the
//        other run (lower_bound for the left run, upper_bound for the right: stable)
//     3. Merge path: block per 2,048 outputs, diagonal binary search for the block's input
//        ranges, both ranges staged in shared memory, 8 outputs per thread, coalesced store
//     4. CUB DeviceMergeSort::SortKeys
//     5. CUB DeviceRadixSort on the same keys (what merge sort competes with for integers)
//   COMBINED
//     6. Custom comparator: records {float score, int id} by score descending then id ascending
//        with CUB DeviceMergeSort (no key encoding needed)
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

constexpr int N = 1 << 24;
constexpr int BLOCK = 256, ITEMS = 8, TILE = BLOCK * ITEMS;

struct LessU { __host__ __device__ bool operator()(const unsigned& a, const unsigned& b) const { return a < b; } };
struct Rec { float score; int id; };
struct ByScoreDesc {
    __host__ __device__ bool operator()(const Rec& a, const Rec& b) const { return a.score > b.score || (a.score == b.score && a.id < b.id); }
};


// ============================================================
// TILE SORT (shared by strategies 1-3)
// ============================================================

__global__ void __launch_bounds__(BLOCK)
m_tile_sort(unsigned* __restrict__ data)
{
    using Sort = cub::BlockMergeSort<unsigned, BLOCK, ITEMS>;
    __shared__ typename Sort::TempStorage tmp;
    unsigned* a = data + static_cast<size_t>(blockIdx.x) * TILE;
    unsigned r[ITEMS];
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) r[q] = a[threadIdx.x * ITEMS + q];
    Sort(tmp).Sort(r, LessU());
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) a[threadIdx.x * ITEMS + q] = r[q];
}


// ============================================================
// 1. ONE THREAD PER MERGE
// ============================================================
// Definition: pass with run width w: thread p merges runs [2pw, 2pw+w) and
//   [2pw+w, 2pw+2w) sequentially.
// Disadvantages: N / 2w threads -> the last pass has ONE thread doing N
//   sequential steps; early passes are fine, late passes serialize.

__global__ void m_thread_per_merge(const unsigned* __restrict__ in, unsigned* __restrict__ out, int w)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t base = static_cast<size_t>(p) * 2 * w;
    if (base >= static_cast<size_t>(N)) return;
    const unsigned *A = in + base, *B = in + base + w;
    unsigned* o = out + base;
    int i = 0, j = 0, k = 0;
    while (i < w && j < w) o[k++] = (A[i] <= B[j]) ? A[i++] : B[j++];
    while (i < w) o[k++] = A[i++];
    while (j < w) o[k++] = B[j++];
}


// ============================================================
// 2. RANK MERGE (thread per element)
// ============================================================
// Definition: element x at index i of run A goes to i + lower_bound(B, x);
//   element y at index j of run B goes to j + upper_bound(A, y). Equal keys
//   from A land before those from B -> stable.
// Advantages: N threads every pass, no load imbalance.
// Disadvantages: log2(w) dependent global loads per element per pass:
//   O(N log N) memory accesses per pass instead of O(N).

__device__ __forceinline__ int lower_bound_u(const unsigned* a, int n, unsigned x)
{
    int lo = 0, hi = n;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (a[mid] < x) lo = mid + 1; else hi = mid; }
    return lo;
}
__device__ __forceinline__ int upper_bound_u(const unsigned* a, int n, unsigned x)
{
    int lo = 0, hi = n;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (a[mid] <= x) lo = mid + 1; else hi = mid; }
    return lo;
}

__global__ void __launch_bounds__(BLOCK)
m_rank_merge(const unsigned* __restrict__ in, unsigned* __restrict__ out, int w)
{
    const int g = blockIdx.x * BLOCK + threadIdx.x;
    if (g >= N) return;
    const int pair = g / (2 * w), off = g % (2 * w);
    const unsigned* A = in + static_cast<size_t>(pair) * 2 * w;
    const unsigned* B = A + w;
    const unsigned x = in[g];
    const int pos = off < w ? off + lower_bound_u(B, w, x) : (off - w) + upper_bound_u(A, w, x);
    out[static_cast<size_t>(pair) * 2 * w + pos] = x;
}


// ============================================================
// 3. MERGE PATH
// ============================================================
// Definition: output positions of a merged pair, split into chunks of 2,048
//   (one per block). For an output diagonal d, the number i of elements
//   taken from A is found by binary search: the largest i with
//   A[i-1] <= B[d-i] (A wins ties: stable). The block's chunk [d0, d1)
//   needs A[i0, i1) and B[d0-i0, d1-i1): both are staged in shared memory,
//   then every thread finds ITS diagonal inside the tile (8 outputs per
//   thread) and merges sequentially; results go through shared memory to a
//   coalesced store.
// Advantages: perfectly balanced, O(N) data movement per pass, coalesced.
// Disadvantages: two levels of binary search; more code.

__device__ __forceinline__ int merge_path(const unsigned* A, int alen, const unsigned* B, int blen, int diag)
{
    int lo = max(0, diag - blen), hi = min(diag, alen);
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (A[mid] <= B[diag - 1 - mid]) lo = mid + 1; else hi = mid;
    }
    return lo;
}

__global__ void __launch_bounds__(BLOCK)
m_merge_path(const unsigned* __restrict__ in, unsigned* __restrict__ out, int w)
{
    __shared__ unsigned s_in[TILE];
    __shared__ unsigned s_out[TILE];
    __shared__ int range[2];
    const size_t gstart = static_cast<size_t>(blockIdx.x) * TILE;
    const int pair = static_cast<int>(gstart / (2 * static_cast<size_t>(w)));
    const unsigned* A = in + static_cast<size_t>(pair) * 2 * w;
    const unsigned* B = A + w;
    const int d0 = static_cast<int>(gstart - static_cast<size_t>(pair) * 2 * w), d1 = d0 + TILE;
    if (threadIdx.x == 0) { range[0] = merge_path(A, w, B, w, d0); range[1] = merge_path(A, w, B, w, d1); }
    __syncthreads();
    const int a0 = range[0], a1 = range[1], b0 = d0 - a0, b1 = d1 - a1;
    const int alen = a1 - a0, blen = b1 - b0;                     // alen + blen = TILE
    for (int k = threadIdx.x; k < TILE; k += BLOCK) s_in[k] = k < alen ? A[a0 + k] : B[b0 + (k - alen)];
    __syncthreads();
    const unsigned* sA = s_in;
    const unsigned* sB = s_in + alen;
    const int diag = threadIdx.x * ITEMS;
    int i = merge_path(sA, alen, sB, blen, diag), j = diag - i;
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) {
        const bool takeA = j >= blen || (i < alen && sA[i] <= sB[j]);
        s_out[diag + q] = takeA ? sA[i++] : sB[j++];
    }
    __syncthreads();
    for (int k = threadIdx.x; k < TILE; k += BLOCK) out[gstart + k] = s_out[k];
}


// ============================================================
// HOST
// ============================================================

static float time_with_reset(const std::function<void()>& run, const std::function<void()>& reset)
{
    cudaEvent_t a{}, b{};
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    auto t = [&](const std::function<void()>& f, int it) {
        f(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(a));
        for (int i = 0; i < it; ++i) f();
        CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b)); CUDA_CHECK(cudaGetLastError());
        float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b)); return ms / it;
    };
    const float both = t([&]() { reset(); run(); }, 3), r = t(reset, 3);
    CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
    return std::max(0.0f, both - r);
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s. N = %d uint32 keys, tiles of %d, %d merge passes. Times exclude restoring the input.\n\n",
                prop.name, N, TILE, 24 - 11);

    std::vector<unsigned> h(N);
    uint32_t s = 4u;
    for (auto& x : h) { s = s * 1664525u + 1013904223u; x = s >> 4; }      // 28-bit keys: duplicates exist
    std::vector<unsigned> ref(h);
    std::sort(ref.begin(), ref.end());
    unsigned *d_orig, *d_a, *d_b;
    CUDA_CHECK(cudaMalloc(&d_orig, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_a, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_b, N * 4ull));
    CUDA_CHECK(cudaMemcpy(d_orig, h.data(), N * 4ull, cudaMemcpyHostToDevice));
    size_t b1 = 0, b2 = 0;
    CUDA_CHECK(cub::DeviceMergeSort::SortKeys(nullptr, b1, d_a, N, LessU()));
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, b2, d_a, d_b, N));
    const size_t tmp_bytes = std::max(b1, b2);
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    unsigned* result = nullptr;
    auto reset = [&]() { CUDA_CHECK(cudaMemcpyAsync(d_a, d_orig, N * 4ull, cudaMemcpyDeviceToDevice)); };
    auto passes = [&](int kind) {
        m_tile_sort<<<N / TILE, BLOCK>>>(d_a);
        unsigned *src = d_a, *dst = d_b;
        for (int w = TILE; w < N; w *= 2) {
            if (kind == 1) { const int pairs = N / (2 * w); m_thread_per_merge<<<(pairs + 63) / 64, 64>>>(src, dst, w); }
            else if (kind == 2) m_rank_merge<<<N / BLOCK, BLOCK>>>(src, dst, w);
            else m_merge_path<<<N / TILE, BLOCK>>>(src, dst, w);
            std::swap(src, dst);
        }
        result = src;
    };
    const std::vector<std::pair<const char*, std::function<void()>>> st = {
        {"1. Thread per merge (parallelism halves)", [&]() { passes(1); }},
        {"2. Rank merge (thread per element)",       [&]() { passes(2); }},
        {"3. Merge path (balanced blocks)",          [&]() { passes(3); }},
        {"4. CUB DeviceMergeSort::SortKeys",         [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceMergeSort::SortKeys(d_tmp, b, d_a, N, LessU())); result = d_a; }},
        {"5. CUB DeviceRadixSort::SortKeys",         [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, d_a, d_b, N)); result = d_b; }},
    };
    bool all_ok = true;
    std::vector<unsigned> got(N);
    std::printf("  %-46s %10s %12s %8s\n", "Strategy", "ms", "Mkeys/s", "sorted");
    std::printf("  %s\n", std::string(80, '-').c_str());
    for (const auto& [name, run] : st) {
        reset(); run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), result, N * 4ull, cudaMemcpyDeviceToHost));
        const bool ok = got == ref;
        all_ok = all_ok && ok;
        const float ms = time_with_reset(run, reset);
        std::printf("  %-46s %10.3f %12.0f %8s\n", name, ms, N / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
    }

    // ---------------- 6. custom comparator on records ----------------
    {
        const int NR = 1 << 22;
        std::vector<Rec> rec(NR);
        for (int i = 0; i < NR; ++i) { s = s * 1664525u + 1013904223u; rec[i] = {static_cast<float>((s >> 20) % 1000) * 0.001f, i}; }
        std::vector<Rec> rref(rec);
        std::sort(rref.begin(), rref.end(), ByScoreDesc());
        Rec *d_rorig, *d_r;
        CUDA_CHECK(cudaMalloc(&d_rorig, NR * 8ull)); CUDA_CHECK(cudaMalloc(&d_r, NR * 8ull));
        CUDA_CHECK(cudaMemcpy(d_rorig, rec.data(), NR * 8ull, cudaMemcpyHostToDevice));
        size_t rb = 0;
        CUDA_CHECK(cub::DeviceMergeSort::SortKeys(nullptr, rb, d_r, NR, ByScoreDesc()));
        void* d_rt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rt, rb));
        auto rreset = [&]() { CUDA_CHECK(cudaMemcpyAsync(d_r, d_rorig, NR * 8ull, cudaMemcpyDeviceToDevice)); };
        auto rrun = [&]() { size_t b = rb; CUDA_CHECK(cub::DeviceMergeSort::SortKeys(d_rt, b, d_r, NR, ByScoreDesc())); };
        rreset(); rrun(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<Rec> rgot(NR);
        CUDA_CHECK(cudaMemcpy(rgot.data(), d_r, NR * 8ull, cudaMemcpyDeviceToHost));
        const bool ok = std::memcmp(rgot.data(), rref.data(), NR * 8ull) == 0;
        all_ok = all_ok && ok;
        const float ms = time_with_reset(rrun, rreset);
        std::printf("\n  6. %d records {score, id}, score desc then id asc (CUB merge sort): %.3f ms, %.0f Mrec/s, %s\n",
                    NR, ms, NR / (ms * 1e-3) / 1e6, ok ? "sorted" : "NOT SORTED");
        CUDA_CHECK(cudaFree(d_rorig)); CUDA_CHECK(cudaFree(d_r)); CUDA_CHECK(cudaFree(d_rt));
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_orig), static_cast<void*>(d_a), static_cast<void*>(d_b), d_tmp}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — MERGE SORT
// ============================================================================
//
//  #  | Strategy                     | Threads per pass  | Memory per pass   | Balanced | Use when
//  ---+------------------------------+-------------------+-------------------+----------+---------------------------
//  1  | thread per merge             | N / 2w (-> 1)     | O(N), serial      | no       | never (last passes serial)
//  2  | rank merge                   | N                 | O(N log w)        | yes      | simple, short runs
//  3  | merge path                   | N / 8             | O(N), coalesced   | yes      | DEFAULT hand-written merge
//  4  | CUB DeviceMergeSort          | library           | library           | yes      | any comparator, production
//  5  | CUB DeviceRadixSort          | —                 | 4 digit passes    | yes      | integer/float keys (faster)
//  6  | custom comparator (records)  | library           | —                 | yes      | multi-key / struct orders
//
//  THE LESSONS:
//    1. Parallelize a merge by splitting the OUTPUT (merge path), not the inputs.
//    2. Rank-by-binary-search is correct and simple but does log(w) times more memory work.
//    3. Merge sort wins on generality (comparators); radix sort wins on integer speed.
// ============================================================================
