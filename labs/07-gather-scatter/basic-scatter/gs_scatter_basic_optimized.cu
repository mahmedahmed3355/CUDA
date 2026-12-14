// ============================================================================
//  BASIC SCATTER  out[dst[i]] = in[i] — OPTIMIZATION STRATEGIES
// ============================================================================
//  SCATTER: every input element WRITES to a data-dependent location.
//      out[dst[i]] = in[i]           (reads contiguous, writes irregular)
//  It is the dual of gather. It appears in permutations, the final pass of
//  every radix / counting sort, stream compaction, bucketing, histogram-like
//  updates, and "push"-style graph algorithms.
//
//  Two cases:
//    PERMUTATION: dst is one-to-one -> no conflicts, any order is correct.
//    COLLISIONS : several i write the same dst -> a RACE. The result is one
//                 of the candidates, chosen by the hardware: NON-DETERMINISTIC.
//                 (When the values must be COMBINED, it is a scatter-REDUCE:
//                 see ../scatter-reduce.)
//
//  Scatter vs gather: an irregular WRITE does not stall the thread (stores
//  are fire-and-forget) but a partially written 32-byte sector forces the L2
//  to merge bytes (read-modify-write in DRAM for partial sectors). A
//  permutation can always be done as a GATHER with the inverse permutation.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo gs_scatter_basic_optimized.cu -o gs_scatter
//  Run:     ./gs_scatter
//
//  Strategy list:
//   BASIC
//     1. Contiguous copy (roofline reference)
//     2. Naive scatter, one element per thread
//     3. Gather with the inverse permutation (the dual formulation)
//   ADVANCED
//     4. ILP: 4 elements per thread (int4 dst + int4 values, 4 independent stores)
//     5. Block-local sort by destination (cub::BlockRadixSort, striped output) -> coalesced writes
//        when the destinations of a block fall in a limited range (radix-sort / bucketing scatters)
//   COLLISIONS
//     6. Racy scatter with duplicate destinations: a valid but NON-deterministic winner
//     7. Deterministic winner: pass 1 atomicMax(owner[d], i), pass 2 only the owner writes
//   COMBINED
//     8. Locality sweep: shifted / window-random (4096) / fully random permutations
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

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

constexpr int BLOCK = 256;
constexpr int ITEMS = 4;                        // per thread in the block-sort strategy
constexpr int TILE = BLOCK * ITEMS;             // 1024 elements per block

__global__ void __launch_bounds__(BLOCK)
s_copy(const int* __restrict__ in, int* __restrict__ out, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) out[i] = in[i];
}


// ============================================================
// 2. NAIVE SCATTER
// ============================================================
// Definition: thread i reads in[i] and dst[i] (both coalesced) and writes
//   out[dst[i]].
// Idea: parallel over INPUTS; reads are perfect, writes are irregular.
// Advantages: simple; stores do not stall the warp.
// Disadvantages: every 4-byte store touches its own 32-byte sector ->
//   partial-sector writes; random permutations run far below copy speed.

__global__ void __launch_bounds__(BLOCK)
s_naive(const int* __restrict__ in, const int* __restrict__ dst, int* __restrict__ out, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) out[dst[i]] = in[i];
}


// ============================================================
// 3. GATHER WITH THE INVERSE PERMUTATION
// ============================================================
// Definition: inv[dst[i]] = i (computed once; itself a scatter), then
//   out[j] = in[inv[j]].
// Idea: move the irregularity from the write side to the read side.
//   Reads go through the cache hierarchy (__ldg, L1, sectors reused by
//   neighbours); full-line contiguous writes avoid partial-sector merges.
// Advantages: when the permutation is applied many times (fixed shuffles,
//   reorderings), the gather is often faster.
// Disadvantages: needs the inverse (an extra scatter + 4 B/elem); only for
//   one-to-one mappings.

__global__ void __launch_bounds__(BLOCK)
s_invert(const int* __restrict__ dst, int* __restrict__ inv, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) inv[dst[i]] = i;
}

__global__ void __launch_bounds__(BLOCK)
s_gather_inverse(const int* __restrict__ in, const int* __restrict__ inv, int* __restrict__ out, int n)
{
    const int j = blockIdx.x * BLOCK + threadIdx.x;
    if (j < n) out[j] = __ldg(&in[__ldg(&inv[j])]);
}


// ============================================================
// 4. ILP: 4 ELEMENTS PER THREAD
// ============================================================
// Definition: int4 load of 4 destinations and 4 values, 4 independent stores.
// Idea: fewer instructions per element; the loads are fully vectorized.
// Advantages: cheap improvement. Disadvantages: n % 4 == 0 here.

__global__ void __launch_bounds__(BLOCK)
s_ilp4(const int4* __restrict__ in4, const int4* __restrict__ dst4, int* __restrict__ out, int n4)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n4) return;
    const int4 v = in4[i], d = dst4[i];
    out[d.x] = v.x; out[d.y] = v.y; out[d.z] = v.z; out[d.w] = v.w;
}


// ============================================================
// 5. BLOCK-LOCAL SORT BY DESTINATION
// ============================================================
// Definition: a block loads 1024 (dst, value) pairs, sorts them by dst with
//   cub::BlockRadixSort::SortBlockedToStriped, and writes them out: in the
//   STRIPED arrangement lane k of a warp holds the k-th smallest of its 32
//   consecutive sorted items, so a warp's 32 stores go to increasing
//   addresses.
// Idea: this is what every GPU radix sort does in its scatter step: when a
//   block's destinations fall into a limited range (a few buckets, or a
//   window), local sorting turns scattered 4-byte stores into runs of
//   contiguous stores -> full sectors.
// Advantages: big win for window-local / bucketed destinations.
// Disadvantages: sort cost (shared memory, ~log passes); useless for fully
//   random destinations (sorted 1024 of 32M are still 32K apart).

using BlockSortPairs = cub::BlockRadixSort<int, BLOCK, ITEMS, int>;

__global__ void __launch_bounds__(BLOCK)
s_block_sorted(const int* __restrict__ in, const int* __restrict__ dst, int* __restrict__ out, int n, int dst_bits)
{
    __shared__ typename BlockSortPairs::TempStorage tmp;
    int keys[ITEMS], vals[ITEMS];
    const int base = blockIdx.x * TILE;
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const int i = base + threadIdx.x * ITEMS + k;              // blocked arrangement
        keys[k] = i < n ? dst[i] : 0x7fffffff;                     // padding sorts last
        vals[k] = i < n ? in[i] : 0;
    }
    BlockSortPairs(tmp).SortBlockedToStriped(keys, vals, 0, dst_bits + 1);
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k)
        if (keys[k] != 0x7fffffff) out[keys[k]] = vals[k];
}


// ============================================================
// 6 / 7. SCATTER WITH COLLISIONS
// ============================================================
// 6 (RACY): several threads store to the same address; the hardware keeps
//   ONE of the values (no torn words for aligned 4-byte stores), but which
//   one depends on scheduling: different runs can give different results.
// 7 (DETERMINISTIC): define the winner (here: the largest source index).
//   Pass 1: atomicMax(&owner[d], i). Pass 2: thread i writes only if
//   owner[d] == i. Exactly one writer per destination -> reproducible.
// Advantages (7): reproducible output (tests, training data pipelines).
// Disadvantages (7): an extra pass + an owner array + atomics on hot dsts.

__global__ void __launch_bounds__(BLOCK)
s_claim(const int* __restrict__ dst, int* __restrict__ owner, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) atomicMax(&owner[dst[i]], i);
}

__global__ void __launch_bounds__(BLOCK)
s_owner_write(const int* __restrict__ in, const int* __restrict__ dst, const int* __restrict__ owner, int* __restrict__ out, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n && owner[dst[i]] == i) out[dst[i]] = in[i];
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

static void shuffle_range(std::vector<int>& v, size_t lo, size_t hi, uint32_t& s)
{
    for (size_t i = hi - 1; i > lo; --i) {
        s = s * 1664525u + 1013904223u;
        const size_t j = lo + (s >> 1) % (i - lo + 1);
        std::swap(v[i], v[j]);
    }
}

int main()
{
    const int N = 1 << 25;
    int bits = 0;
    while ((1 << bits) < N) ++bits;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s. N = %d int elements. Effective GB/s counts in + dst + out = 12 B per element.\n\n", prop.name, N);

    std::vector<int> hin(N);
    for (int i = 0; i < N; ++i) hin[i] = i * 7 + 3;               // value encodes its source index
    int *d_in, *d_dst, *d_out, *d_inv, *d_owner;
    CUDA_CHECK(cudaMalloc(&d_in, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_dst, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_out, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_inv, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_owner, N * 4ull));
    CUDA_CHECK(cudaMemcpy(d_in, hin.data(), N * 4ull, cudaMemcpyHostToDevice));

    const unsigned g = (N + BLOCK - 1) / BLOCK, g4 = (N / 4 + BLOCK - 1) / BLOCK, gT = (N + TILE - 1) / TILE;
    bool all_ok = true;
    std::vector<int> hdst(N), got(N), ref(N);

    {
        const float ms = benchmark([&]() { s_copy<<<g, BLOCK>>>(d_in, d_out, N); });
        std::printf("1. Contiguous copy (roofline, 8 B/elem): %.3f ms, %.1f GB/s\n\n", ms, 8.0 * N / (ms * 1e-3) / 1e9);
    }

    for (int p = 0; p < 3; ++p) {
        std::iota(hdst.begin(), hdst.end(), 0);
        uint32_t s = 11u + p;
        if (p == 0) std::rotate(hdst.begin(), hdst.begin() + 12345, hdst.end());            // shifted: coalesced but misaligned
        else if (p == 1) for (size_t b = 0; b < hdst.size(); b += 4096) shuffle_range(hdst, b, std::min(hdst.size(), b + 4096), s);
        else shuffle_range(hdst, 0, hdst.size(), s);
        for (int i = 0; i < N; ++i) ref[hdst[i]] = hin[i];
        CUDA_CHECK(cudaMemcpy(d_dst, hdst.data(), N * 4ull, cudaMemcpyHostToDevice));
        s_invert<<<g, BLOCK>>>(d_dst, d_inv, N);
        CUDA_KERNEL_CHECK();

        const std::vector<std::pair<const char*, std::function<void()>>> st = {
            {"2. Naive scatter",                         [&]() { s_naive<<<g, BLOCK>>>(d_in, d_dst, d_out, N); }},
            {"3a. Gather with inverse (inverse reused)", [&]() { s_gather_inverse<<<g, BLOCK>>>(d_in, d_inv, d_out, N); }},
            {"3b. Invert + gather",                      [&]() { s_invert<<<g, BLOCK>>>(d_dst, d_inv, N); s_gather_inverse<<<g, BLOCK>>>(d_in, d_inv, d_out, N); }},
            {"4. ILP x4 scatter",                        [&]() { s_ilp4<<<g4, BLOCK>>>(reinterpret_cast<const int4*>(d_in), reinterpret_cast<const int4*>(d_dst), d_out, N / 4); }},
            {"5. Block-local sort by destination",       [&]() { s_block_sorted<<<gT, BLOCK>>>(d_in, d_dst, d_out, N, bits); }},
        };
        std::printf("Permutation: %s\n", p == 0 ? "shifted (rotate by 12345)" : p == 1 ? "window-random (4096)" : "fully random");
        std::printf("  %-42s %10s %12s %8s\n", "Strategy", "ms", "eff. GB/s", "exact");
        std::printf("  %s\n", std::string(76, '-').c_str());
        for (const auto& [name, run] : st) {
            CUDA_CHECK(cudaMemset(d_out, 0, N * 4ull));
            run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, N * 4ull, cudaMemcpyDeviceToHost));
            const bool ok = got == ref;
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-42s %10.3f %12.1f %8s\n", name, ms, 12.0 * N / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
        }
        std::printf("\n");
    }

    // ---------------- 6 / 7. collisions: random destinations with replacement ----------------
    {
        uint32_t s = 77u;
        const int M = N / 4;                                      // 4 writers per destination on average
        for (int i = 0; i < N; ++i) { s = s * 1664525u + 1013904223u; hdst[i] = static_cast<int>((s >> 1) % static_cast<unsigned>(M)); }
        std::vector<int> refmax(M, -1);
        for (int i = 0; i < N; ++i) refmax[hdst[i]] = std::max(refmax[hdst[i]], i);
        CUDA_CHECK(cudaMemcpy(d_dst, hdst.data(), N * 4ull, cudaMemcpyHostToDevice));
        auto racy = [&]() { s_naive<<<g, BLOCK>>>(d_in, d_dst, d_out, N); };
        auto det = [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_owner, 0xff, M * 4ull));  // -1
            s_claim<<<g, BLOCK>>>(d_dst, d_owner, N);
            s_owner_write<<<g, BLOCK>>>(d_in, d_dst, d_owner, d_out, N);
        };
        // racy: each written value must be one of the candidates
        CUDA_CHECK(cudaMemset(d_out, 0xff, N * 4ull));
        racy();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, M * 4ull, cudaMemcpyDeviceToHost));
        bool okR = true;
        size_t diff_from_max = 0;
        for (int d = 0; d < M && okR; ++d) {
            if (refmax[d] < 0) { okR = got[d] == -1; continue; }
            const int src = (got[d] - 3) / 7;
            okR = src >= 0 && src < N && hdst[src] == d && hin[src] == got[d];
            diff_from_max += src != refmax[d];
        }
        CUDA_CHECK(cudaMemset(d_out, 0xff, N * 4ull));
        det();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, M * 4ull, cudaMemcpyDeviceToHost));
        bool okD = true;
        for (int d = 0; d < M && okD; ++d) okD = got[d] == (refmax[d] < 0 ? -1 : hin[refmax[d]]);
        all_ok = all_ok && okR && okD;
        std::printf("Collisions (%d writes into %d destinations)\n", N, M);
        std::printf("  %-42s %10.3f ms  valid winner: %s (%zu destinations not won by the last writer)\n",
                    "6. Racy scatter", benchmark(racy), okR ? "yes" : "NO", diff_from_max);
        std::printf("  %-42s %10.3f ms  deterministic (max index wins): %s\n", "7. atomicMax owner + owner writes", benchmark(det), okD ? "yes" : "NO");
    }

    std::printf("\n8. Locality sweep = the three permutation tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_in), static_cast<void*>(d_dst), static_cast<void*>(d_out), static_cast<void*>(d_inv), static_cast<void*>(d_owner)})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — BASIC SCATTER
// ============================================================================
//
//  #  | Strategy                     | Irregular side | Extra work            | Deterministic | Use when
//  ---+------------------------------+----------------+-----------------------+---------------+--------------------------
//  1  | contiguous copy              | none           | —                     | yes           | roofline
//  2  | naive scatter                | write          | —                     | yes (perm.)   | one-off permutations
//  3  | gather with inverse          | read           | inverse (once)        | yes           | permutation applied often
//  4  | ILP x4 scatter               | write          | —                     | yes           | DEFAULT simple scatter
//  5  | block-local sort by dst      | write (runs)   | block sort            | yes           | bucketed / window-local dsts
//  6  | racy scatter (collisions)    | write          | —                     | NO            | any winner is acceptable
//  7  | atomicMax owner + write      | write          | 1 pass + owner array  | YES           | reproducible "last writer"
//
//  THE LESSONS:
//    1. Scatter and gather are duals; pick the side where irregularity is cheaper.
//    2. Make writes contiguous by sorting locally (the radix-sort scatter trick).
//    3. Colliding writes are a race: define the winner explicitly if it matters.
// ============================================================================
