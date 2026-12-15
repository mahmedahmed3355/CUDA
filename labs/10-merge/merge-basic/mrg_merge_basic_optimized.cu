// ============================================================================
//  MERGE TWO SORTED ARRAYS — OPTIMIZATION STRATEGIES
// ============================================================================
//  Given sorted A (|A| = n) and sorted B (|B| = m), produce the sorted
//  union C (|C| = n + m), STABLE: on equal keys, elements of A come first.
//  The sequential algorithm is a single loop with a data-dependent branch
//  per element. The parallel algorithms decide WHO produces WHICH output.
//
//  Key fact (MERGE PATH, Odeh et al. / Green et al.): for any output
//  position d, the number of elements taken from A among the first d
//  outputs can be found by a binary search along the cross diagonal d:
//      i = max{ i : A[i-1] <= B[d-i] }   (A wins ties -> stable)
//  So the output can be cut into equal pieces, each merged independently.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_merge_basic_optimized.cu -o mrg_basic
//  Run:     ./mrg_basic
//
//  Strategy list:
//   BASIC
//     1. One thread, sequential merge
//     2. Rank merge: thread per INPUT element, output position = own index + binary-search rank
//        in the other array (lower_bound for A, upper_bound for B)
//   ADVANCED
//     3. Merge path: block per 2,048 outputs, diagonal search for the block's A/B ranges, both
//        staged in shared memory, per-thread diagonal search, 8 serial outputs per thread,
//        coalesced store
//     4. Merge path with 16 outputs per thread (4,096-output tiles): fewer partitions and searches
//     5. thrust::merge (library)
//   COMBINED
//     6. Input sweep: balanced random / unbalanced (60M + 4M) / disjoint ranges / heavy duplicates
// ============================================================================

#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/merge.h>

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


// ============================================================
// SHARED HELPERS
// ============================================================

// number of elements of A among the first `diag` outputs of a stable merge (A wins ties)
__host__ __device__ __forceinline__ int merge_path(const unsigned* A, int na, const unsigned* B, int nb, int diag)
{
    int lo = diag - nb > 0 ? diag - nb : 0, hi = diag < na ? diag : na;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (A[mid] <= B[diag - 1 - mid]) lo = mid + 1; else hi = mid;
    }
    return lo;
}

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


// ============================================================
// 1. SEQUENTIAL
// ============================================================

__global__ void m_sequential(const unsigned* __restrict__ A, int na, const unsigned* __restrict__ B, int nb, unsigned* __restrict__ C)
{
    int i = 0, j = 0, k = 0;
    while (i < na && j < nb) C[k++] = (A[i] <= B[j]) ? A[i++] : B[j++];
    while (i < na) C[k++] = A[i++];
    while (j < nb) C[k++] = B[j++];
}


// ============================================================
// 2. RANK MERGE
// ============================================================
// Definition: A[i] goes to i + lower_bound(B, A[i]); B[j] goes to
//   j + upper_bound(A, B[j]). Equal keys: all of A's before B's -> stable.
// Advantages: n + m independent threads, trivial code.
// Disadvantages: log2(other size) dependent global loads per element
//   (~25 for 32M): far more memory traffic than the merge itself; writes
//   are scattered when the arrays interleave.

__global__ void __launch_bounds__(BLOCK)
m_rank(const unsigned* __restrict__ A, int na, const unsigned* __restrict__ B, int nb, unsigned* __restrict__ C)
{
    const int t = blockIdx.x * BLOCK + threadIdx.x;
    if (t < na) { const unsigned x = A[t]; C[t + lower_bound_u(B, nb, x)] = x; }
    else if (t < na + nb) { const int j = t - na; const unsigned y = B[j]; C[j + upper_bound_u(A, na, y)] = y; }
}


// ============================================================
// 3 / 4. MERGE PATH
// ============================================================
// Definition: block b owns outputs [b*TILE, b*TILE + TILE). Thread 0 finds
//   the A-range [a0, a1) by merge_path at both diagonals; the block loads
//   A[a0, a1) and B[d0-a0, d1-a1) (together exactly TILE keys) into shared
//   memory with coalesced loads; thread t searches its own diagonal t*ITEMS
//   inside the tile and merges ITEMS outputs sequentially in registers;
//   results go through shared memory to a coalesced store.
// Idea: every block and every thread produce the same number of outputs,
//   whatever the data: perfect load balance; global traffic = read once,
//   write once (+ 2 short searches per block).
// Advantages: O(n + m) work, coalesced, balanced.
// Disadvantages: two levels of binary search; ITEMS-way serial merge has
//   a data-dependent branch per output (cheap in registers).

template <int ITEMS>
__global__ void __launch_bounds__(BLOCK)
m_merge_path(const unsigned* __restrict__ A, int na, const unsigned* __restrict__ B, int nb, unsigned* __restrict__ C)
{
    constexpr int TILE = BLOCK * ITEMS;
    __shared__ unsigned s_in[TILE];
    __shared__ unsigned s_out[TILE];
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
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) {
        if (diag + q >= n) break;
        const bool takeA = j >= blen || (i < alen && sA[i] <= sB[j]);
        s_out[diag + q] = takeA ? sA[i++] : sB[j++];
    }
    __syncthreads();
    for (int k = threadIdx.x; k < n; k += BLOCK) C[d0 + k] = s_out[k];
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
    std::printf("GPU: %s. Inputs are never modified (no reset needed). GB/s = (read A + B + write C) / time.\n\n", prop.name);

    const int TOTAL = 1 << 26;
    unsigned *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, TOTAL * 4ull)); CUDA_CHECK(cudaMalloc(&d_B, TOTAL * 4ull)); CUDA_CHECK(cudaMalloc(&d_C, TOTAL * 4ull));
    bool all_ok = true;
    uint32_t s = 1u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    const char* names[4] = {"BALANCED random (32M + 32M)", "UNBALANCED (60M + 4M)", "DISJOINT ranges (all A < all B)", "HEAVY DUPLICATES (keys 0..1023)"};
    for (int c = 0; c < 4; ++c) {
        const int na = c == 1 ? 60 * (1 << 20) : TOTAL / 2, nb = TOTAL - na;
        std::vector<unsigned> A(na), B(nb);
        for (auto& x : A) x = c == 3 ? rnd() % 1024 : (c == 2 ? rnd() >> 1 : rnd());
        for (auto& x : B) x = c == 3 ? rnd() % 1024 : (c == 2 ? (rnd() >> 1) | 0x80000000u : rnd());
        std::sort(A.begin(), A.end()); std::sort(B.begin(), B.end());
        std::vector<unsigned> ref(TOTAL);
        std::merge(A.begin(), A.end(), B.begin(), B.end(), ref.begin());
        CUDA_CHECK(cudaMemcpy(d_A, A.data(), na * 4ull, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, B.data(), nb * 4ull, cudaMemcpyHostToDevice));
        const std::vector<std::pair<const char*, std::function<void()>>> st = {
            {"1. One thread, sequential",          [&]() { m_sequential<<<1, 1>>>(d_A, na, d_B, nb, d_C); }},
            {"2. Rank merge (thread per input)",   [&]() { m_rank<<<(TOTAL + BLOCK - 1) / BLOCK, BLOCK>>>(d_A, na, d_B, nb, d_C); }},
            {"3. Merge path, 8 outputs/thread",    [&]() { m_merge_path<8><<<(TOTAL + BLOCK * 8 - 1) / (BLOCK * 8), BLOCK>>>(d_A, na, d_B, nb, d_C); }},
            {"4. Merge path, 16 outputs/thread",   [&]() { m_merge_path<16><<<(TOTAL + BLOCK * 16 - 1) / (BLOCK * 16), BLOCK>>>(d_A, na, d_B, nb, d_C); }},
            {"5. thrust::merge",                   [&]() { thrust::merge(thrust::device, d_A, d_A + na, d_B, d_B + nb, d_C); }},
        };
        std::printf("%s\n", names[c]);
        std::printf("  %-40s %10s %10s %8s\n", "Strategy", "ms", "GB/s", "exact");
        std::printf("  %s\n", std::string(72, '-').c_str());
        std::vector<unsigned> got(TOTAL);
        for (const auto& [name, run] : st) {
            if (name[0] == '1' && c != 0) { std::printf("  %-40s %10s\n", name, "skipped (slow)"); continue; }
            CUDA_CHECK(cudaMemset(d_C, 0, TOTAL * 4ull));
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_C, TOTAL * 4ull, cudaMemcpyDeviceToHost));
            const bool ok = got == ref;
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-40s %10.3f %10.1f %8s\n", name, ms, 8.0 * TOTAL / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
        }
        std::printf("\n");
    }
    std::printf("6. Input sweep = the four tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_A), static_cast<void*>(d_B), static_cast<void*>(d_C)}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — MERGE TWO SORTED ARRAYS
// ============================================================================
//
//  #  | Strategy                       | Work                  | Balanced | Coalesced writes | Use when
//  ---+--------------------------------+-----------------------+----------+------------------+-------------------------
//  1  | sequential                     | n + m, one thread     | —        | —                | reference
//  2  | rank merge                     | (n + m) log           | yes      | no (interleaved) | tiny inputs, simplicity
//  3  | merge path, 8 / thread         | n + m + small searches| yes      | yes              | DEFAULT hand-written merge
//  4  | merge path, 16 / thread        | fewer searches        | yes      | yes              | large merges
//  5  | thrust::merge                  | library               | yes      | yes              | production
//
//  THE LESSONS:
//    1. Partition the OUTPUT along cross diagonals: every worker gets equal work for any data.
//    2. Stage each partition's inputs in shared memory; merge in registers; store coalesced.
//    3. Test unbalanced, disjoint and duplicate-heavy inputs: merges are data-dependent.
// ============================================================================
