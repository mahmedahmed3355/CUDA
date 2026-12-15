// ============================================================================
//  SET OPERATIONS ON SORTED SETS — OPTIMIZATION STRATEGIES
// ============================================================================
//  A and B are sorted sets (unique keys). Compute, as sorted outputs,
//    A n B (intersection), A u B (union), A - B (difference), A ^ B (symmetric difference).
//  Used by: database joins/semijoins, inverted-index query processing
//  (posting-list intersection in search engines), graph analytics (common
//  neighbours, triangle counting), sparse-matrix structure computations.
//  A set operation is a MERGE whose output is FILTERED: walk A and B in
//  merged order and emit according to whether a key appears in one or
//  both sets -> merge path (balanced partitions) + compaction (variable
//  output per partition).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_set_operations_optimized.cu -o mrg_sets
//  Run:     ./mrg_sets
//
//  Strategy list:
//   BASIC
//     1. Search-and-flag: for every element of A, binary search in B -> flags -> ordered
//        compaction (CUB Flagged): intersection and difference
//   ADVANCED
//     2. Merge-path set operation, two passes: tiles count their outputs, scan of the tile counts,
//        tiles write their outputs (block scan for per-thread offsets); all four operations
//     3. thrust::set_intersection / set_union / set_difference / set_symmetric_difference
//     4. Unbalanced sizes: binary search of every element of the SMALL set in the large one
//        (|B| log |A| instead of |A| + |B|)
//     5. Dense key domain: bitmap of A, test B's keys, ordered compaction (intersection)
//   COMBINED
//     6. Size sweep: balanced (16M and 16M) vs unbalanced (16M and 67K)
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/execution_policy.h>
#include <thrust/set_operations.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iterator>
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

constexpr int DOMAIN_BITS = 26;
constexpr int BLOCK = 256, ITEMS = 8, TILE = BLOCK * ITEMS;

enum Op { OP_I = 0, OP_U = 1, OP_D = 2, OP_S = 3 };
static const char* op_name(int op) { return op == OP_I ? "intersection" : op == OP_U ? "union" : op == OP_D ? "difference A-B" : "symmetric diff"; }

__host__ __device__ __forceinline__ int merge_path(const unsigned* A, int na, const unsigned* B, int nb, int diag)
{
    int lo = diag - nb > 0 ? diag - nb : 0, hi = diag < na ? diag : na;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (A[mid] <= B[diag - 1 - mid]) lo = mid + 1; else hi = mid; }
    return lo;
}
__device__ __forceinline__ bool binary_search_u(const unsigned* a, int n, unsigned x)
{
    int lo = 0, hi = n;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (a[mid] < x) lo = mid + 1; else hi = mid; }
    return lo < n && a[lo] == x;
}


// ============================================================
// 1 / 4. SEARCH AND FLAG
// ============================================================
// Definition: flag[i] = (X[i] found in Y by binary search) (or its negation
//   for a difference); then CUB DeviceSelect::Flagged keeps X's flagged
//   elements in order. With X = A, Y = B: A n B and A - B.
//   Strategy 4 uses X = the SMALL set: O(|small| log |large|) work.
// Advantages: trivially parallel, ordered output for free.
// Disadvantages: log |Y| random reads per element; O(|X| log |Y|).

template <bool KEEP_FOUND>
__global__ void __launch_bounds__(BLOCK)
s_search_flags(const unsigned* __restrict__ X, int nx, const unsigned* __restrict__ Y, int ny, uint8_t* __restrict__ flag)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < nx) flag[i] = binary_search_u(Y, ny, X[i]) == KEEP_FOUND;
}


// ============================================================
// 2. MERGE-PATH SET OPERATION (count pass + write pass)
// ============================================================
// Walk the stable merge (A wins ties). Because A and B are sets, a key in
// both appears as A[i] immediately followed by B[j] in merged order. Rules:
//   taking A[i]: inB = (B[j] == A[i]) with j the current B position
//                (read from global memory: B[j] may lie in the next tile)
//                n: emit if inB      u: emit      -: emit if !inB   ^: emit if !inB
//   taking B[j]: inA = (A[i-1] == B[j])  (A[i-1] may lie in the previous tile)
//                n: -                u: emit if !inA  -: -          ^: emit if !inA
// Every element is examined by exactly one thread, so equal pairs split
// across tiles are still handled once.
// Pass 1 counts outputs per tile; a device scan gives tile offsets; pass 2
// recomputes, block-scans the per-thread counts and writes in order.

using BlockScanI = cub::BlockScan<int, BLOCK>;

template <int OP, bool WRITE>
__global__ void __launch_bounds__(BLOCK)
s_merge_setop(const unsigned* __restrict__ A, int na, const unsigned* __restrict__ B, int nb,
              int* __restrict__ tile_count, const int* __restrict__ tile_off, unsigned* __restrict__ out)
{
    __shared__ unsigned s_in[TILE];
    __shared__ int range[2];
    __shared__ typename BlockScanI::TempStorage scan;
    __shared__ typename cub::BlockReduce<int, BLOCK>::TempStorage red;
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
    const int i_start = merge_path(sA, alen, sB, blen, diag);
    unsigned emit[ITEMS];
    int cnt = 0;
    {
        int i = i_start, j = diag - i_start;
        for (int q = 0; q < ITEMS && diag + q < n; ++q) {
            const int ig = a0 + i, jg = b0 + j;
            if (j >= blen || (i < alen && sA[i] <= sB[j])) {
                const unsigned a = sA[i];
                const bool inB = jg < nb && __ldg(&B[jg]) == a;
                const bool e = OP == OP_I ? inB : (OP == OP_U ? true : !inB);
                if (e) emit[cnt++] = a;
                ++i;
            } else {
                const unsigned b = sB[j];
                const bool inA = ig > 0 && __ldg(&A[ig - 1]) == b;
                const bool e = (OP == OP_U || OP == OP_S) && !inA;
                if (e) emit[cnt++] = b;
                ++j;
            }
        }
    }
    if (!WRITE) {
        const int t = cub::BlockReduce<int, BLOCK>(red).Sum(cnt);
        if (threadIdx.x == 0) tile_count[blockIdx.x] = t;
        return;
    }
    int off = 0;
    BlockScanI(scan).ExclusiveSum(cnt, off);
    const int base = tile_off[blockIdx.x] + off;
    for (int q = 0; q < ITEMS; ++q) if (q < cnt) out[base + q] = emit[q];
}


// ============================================================
// 5. BITMAP (dense key domain)
// ============================================================
// Definition: set bit A[i] in a 2^26-bit (8 MB) bitmap; flag B[j] if its
//   bit is set; ordered compaction of B (sorted) by the flags.
// Advantages: O(|A| + |B|) with no searching; the bitmap stays in L2.
// Disadvantages: needs a bounded key domain; clearing the bitmap.

__global__ void __launch_bounds__(BLOCK)
s_bitmap_set(const unsigned* __restrict__ A, int na, unsigned* __restrict__ bits)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < na) atomicOr(&bits[A[i] >> 5], 1u << (A[i] & 31));
}

__global__ void __launch_bounds__(BLOCK)
s_bitmap_test(const unsigned* __restrict__ B, int nb, const unsigned* __restrict__ bits, uint8_t* __restrict__ flag)
{
    const int j = blockIdx.x * BLOCK + threadIdx.x;
    if (j < nb) flag[j] = (bits[B[j] >> 5] >> (B[j] & 31)) & 1u;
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
    std::printf("GPU: %s. Sorted unique sets from a 2^%d domain.\n\n", prop.name, DOMAIN_BITS);
    const unsigned D = 1u << DOMAIN_BITS;
    unsigned *d_A, *d_B, *d_out, *d_bits;
    uint8_t* d_flag;
    int *d_cnt, *d_tc, *d_to, *d_num;
    CUDA_CHECK(cudaMalloc(&d_A, D * 4ull / 2)); CUDA_CHECK(cudaMalloc(&d_B, D * 4ull / 2)); CUDA_CHECK(cudaMalloc(&d_out, D * 4ull));
    CUDA_CHECK(cudaMalloc(&d_bits, D / 8)); CUDA_CHECK(cudaMalloc(&d_flag, D / 2)); CUDA_CHECK(cudaMalloc(&d_num, 4));
    CUDA_CHECK(cudaMalloc(&d_cnt, 4)); CUDA_CHECK(cudaMalloc(&d_tc, (D / TILE + 2) * 4)); CUDA_CHECK(cudaMalloc(&d_to, (D / TILE + 2) * 4));
    size_t b1 = 0, b2 = 0;
    CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, b1, d_A, d_flag, d_out, d_num, static_cast<int>(D / 2)));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b2, d_tc, d_to, static_cast<int>(D / TILE + 2)));
    const size_t tmp_bytes = std::max(b1, b2);
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    bool all_ok = true;
    uint32_t s = 4u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    for (int c = 0; c < 2; ++c) {
        std::vector<unsigned> A, B;
        for (unsigned x = 0; x < D; ++x) { if (rnd() % 4 == 0) A.push_back(x); if (c == 0 ? rnd() % 4 == 0 : rnd() % 1000 == 0) B.push_back(x); }
        const int na = static_cast<int>(A.size()), nb = static_cast<int>(B.size());
        CUDA_CHECK(cudaMemcpy(d_A, A.data(), na * 4ull, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, B.data(), nb * 4ull, cudaMemcpyHostToDevice));
        std::vector<unsigned> ref[4];
        std::set_intersection(A.begin(), A.end(), B.begin(), B.end(), std::back_inserter(ref[OP_I]));
        std::set_union(A.begin(), A.end(), B.begin(), B.end(), std::back_inserter(ref[OP_U]));
        std::set_difference(A.begin(), A.end(), B.begin(), B.end(), std::back_inserter(ref[OP_D]));
        std::set_symmetric_difference(A.begin(), A.end(), B.begin(), B.end(), std::back_inserter(ref[OP_S]));
        const int tiles = (na + nb + TILE - 1) / TILE;
        int count = 0;
        auto merge_op = [&](auto op_tag) {
            constexpr int OP = decltype(op_tag)::value;
            s_merge_setop<OP, false><<<tiles, BLOCK>>>(d_A, na, d_B, nb, d_tc, d_to, d_out);
            CUDA_CHECK(cudaMemsetAsync(d_tc + tiles, 0, 4));
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_tc, d_to, tiles + 1));
            s_merge_setop<OP, true><<<tiles, BLOCK>>>(d_A, na, d_B, nb, d_tc, d_to, d_out);
            CUDA_CHECK(cudaMemcpy(&count, d_to + tiles, 4, cudaMemcpyDeviceToHost));
        };
        auto flagged = [&](const unsigned* X, int nx) {
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::Flagged(d_tmp, b, X, d_flag, d_out, d_num, nx));
            CUDA_CHECK(cudaMemcpy(&count, d_num, 4, cudaMemcpyDeviceToHost));
        };
        struct S { const char* name; int op; std::function<void()> run; };
        std::vector<S> st = {
            {"1. Search A in B + flags + Flagged", OP_I, [&]() { s_search_flags<true><<<(na + BLOCK - 1) / BLOCK, BLOCK>>>(d_A, na, d_B, nb, d_flag); flagged(d_A, na); }},
            {"1. Search A in B + flags + Flagged", OP_D, [&]() { s_search_flags<false><<<(na + BLOCK - 1) / BLOCK, BLOCK>>>(d_A, na, d_B, nb, d_flag); flagged(d_A, na); }},
            {"2. Merge-path set op (count + write)", OP_I, [&]() { merge_op(std::integral_constant<int, OP_I>()); }},
            {"2. Merge-path set op (count + write)", OP_U, [&]() { merge_op(std::integral_constant<int, OP_U>()); }},
            {"2. Merge-path set op (count + write)", OP_D, [&]() { merge_op(std::integral_constant<int, OP_D>()); }},
            {"2. Merge-path set op (count + write)", OP_S, [&]() { merge_op(std::integral_constant<int, OP_S>()); }},
            {"3. thrust set operation", OP_I, [&]() { count = static_cast<int>(thrust::set_intersection(thrust::device, d_A, d_A + na, d_B, d_B + nb, d_out) - d_out); }},
            {"3. thrust set operation", OP_U, [&]() { count = static_cast<int>(thrust::set_union(thrust::device, d_A, d_A + na, d_B, d_B + nb, d_out) - d_out); }},
            {"3. thrust set operation", OP_D, [&]() { count = static_cast<int>(thrust::set_difference(thrust::device, d_A, d_A + na, d_B, d_B + nb, d_out) - d_out); }},
            {"3. thrust set operation", OP_S, [&]() { count = static_cast<int>(thrust::set_symmetric_difference(thrust::device, d_A, d_A + na, d_B, d_B + nb, d_out) - d_out); }},
            {"4. Search SMALL (B) in large (A)", OP_I, [&]() { s_search_flags<true><<<(nb + BLOCK - 1) / BLOCK, BLOCK>>>(d_B, nb, d_A, na, d_flag); flagged(d_B, nb); }},
            {"5. Bitmap of A, test B, Flagged", OP_I, [&]() {
                CUDA_CHECK(cudaMemsetAsync(d_bits, 0, D / 8));
                s_bitmap_set<<<(na + BLOCK - 1) / BLOCK, BLOCK>>>(d_A, na, d_bits);
                s_bitmap_test<<<(nb + BLOCK - 1) / BLOCK, BLOCK>>>(d_B, nb, d_bits, d_flag);
                flagged(d_B, nb); }},
        };
        std::printf("%s: |A| = %d, |B| = %d, |A n B| = %zu\n", c == 0 ? "BALANCED" : "UNBALANCED", na, nb, ref[OP_I].size());
        std::printf("  %-40s %-16s %10s %12s %8s\n", "Strategy", "operation", "ms", "Mkeys/s in", "exact");
        std::printf("  %s\n", std::string(92, '-').c_str());
        std::vector<unsigned> got;
        for (const S& x : st) {
            x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            bool ok = count == static_cast<int>(ref[x.op].size());
            if (ok) { got.resize(count); CUDA_CHECK(cudaMemcpy(got.data(), d_out, count * 4ull, cudaMemcpyDeviceToHost)); ok = got == ref[x.op]; }
            all_ok = all_ok && ok;
            const float ms = benchmark(x.run);
            std::printf("  %-40s %-16s %10.3f %12.0f %8s\n", x.name, op_name(x.op), ms, (na + nb) / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
        }
        std::printf("\n");
    }
    std::printf("6. Size sweep = the two tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_A), static_cast<void*>(d_B), static_cast<void*>(d_out), static_cast<void*>(d_bits), static_cast<void*>(d_flag),
                    static_cast<void*>(d_cnt), static_cast<void*>(d_tc), static_cast<void*>(d_to), static_cast<void*>(d_num), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SET OPERATIONS
// ============================================================================
//
//  #  | Strategy                         | Work                  | Operations        | Use when
//  ---+----------------------------------+-----------------------+-------------------+-------------------------------
//  1  | search + flags + Flagged         | |A| log |B|           | n, -              | simple, A small-ish
//  2  | merge-path, count + write        | |A| + |B|, 2 passes   | n, u, -, ^        | DEFAULT balanced sizes
//  3  | thrust set operations            | library               | n, u, -, ^        | production
//  4  | search the small set             | |small| log |large|   | n                 | very unbalanced sizes
//  5  | bitmap + test + Flagged          | |A| + |B| + domain/32 | n (and -, u)      | bounded key domain
//
//  THE LESSONS:
//    1. A set operation is a merge followed by a filter: merge path + compaction.
//    2. Handle equal keys that straddle partition boundaries by looking at the neighbour in global memory.
//    3. Pick by sizes: linear merge for balanced inputs, binary search for very unbalanced ones.
// ============================================================================
