// ============================================================================
//  LOAD-BALANCED SEARCH (EXPAND CSR WORK TO ITEMS) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Irregular work is often described by a CSR: R "rows" (vertices, tokens,
//  segments, queries) with c[r] work items each, row_offsets = exclusive
//  scan of the counts. Kernels then need, for every work ITEM w, the row it
//  belongs to (and its rank inside the row): CSR -> COO conversion, edge-
//  parallel graph kernels, nonzero-parallel SpMV, expanding join results,
//  segment-id assignment.
//  Doing the work row by row is imbalanced (power-law rows); doing it item
//  by item needs "which row owns item w?" = a search in row_offsets.
//  LOAD-BALANCED SEARCH (ModernGPU) answers it for all items at once with a
//  MERGE of the item indices 0..W-1 with the row end offsets.
//  R = 4M rows, W ~ 64M items; uniform rows vs power-law rows.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_load_balanced_search_optimized.cu -o mrg_lbs -lcusparse
//  Run:     ./mrg_lbs
//
//  Strategy list (output: row id of every item):
//   BASIC
//     1. Thread per row: loops over its items (imbalanced on long rows)
//     2. Warp per row: lanes share the row's items (idle lanes on short rows)
//   ADVANCED
//     3. Thread per item: binary search in row_offsets (log2 R dependent loads per item)
//     4. Merge-path load-balanced search: merge items with row ends; tiles of 2,048 (items + row
//        ends), shared-memory row ends, per-thread walk; empty rows cost one merge step each
//     5. cuSPARSE Xcsr2coo (library)
//   COMBINED
//     6. Row-length sweep: uniform (16 items per row) vs power-law (most rows 0-4, hubs up to 1M)
// ============================================================================

#include <cuda_runtime.h>
#include <cusparse.h>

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
#define CUSPARSE_CHECK(call)                                                 \
    do {                                                                     \
        cusparseStatus_t st__ = (call);                                      \
        if (st__ != CUSPARSE_STATUS_SUCCESS) {                               \
            std::fprintf(stderr, "cuSPARSE error %d (%s:%d)\n",              \
                         static_cast<int>(st__), __FILE__, __LINE__);         \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

constexpr int R = 1 << 22;
constexpr int BLOCK = 256, WPB = BLOCK / 32, ITEMS = 8, TILE = BLOCK * ITEMS;


// ============================================================
// 1 / 2. ROW-PARALLEL
// ============================================================

__global__ void __launch_bounds__(BLOCK)
l_thread_per_row(const int* __restrict__ off, int* __restrict__ row)
{
    const int r = blockIdx.x * BLOCK + threadIdx.x;
    if (r >= R) return;
    for (int w = off[r]; w < off[r + 1]; ++w) row[w] = r;
}

__global__ void __launch_bounds__(BLOCK)
l_warp_per_row(const int* __restrict__ off, int* __restrict__ row)
{
    const int r = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= R) return;
    for (int w = off[r] + lane; w < off[r + 1]; w += 32) row[w] = r;
}


// ============================================================
// 3. THREAD PER ITEM + BINARY SEARCH
// ============================================================
// Definition: row(w) = last r with off[r] <= w (upper_bound - 1).
// Advantages: balanced (one item per thread), coalesced writes.
// Disadvantages: 22 dependent loads per item (L2 helps: neighbouring items
//   follow the same path).

__global__ void __launch_bounds__(BLOCK)
l_binary(const int* __restrict__ off, int W, int* __restrict__ row)
{
    const int w = blockIdx.x * BLOCK + threadIdx.x;
    if (w >= W) return;
    int lo = 0, hi = R;
    while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (__ldg(&off[mid]) <= w) lo = mid; else hi = mid; }
    row[w] = lo;
}


// ============================================================
// 4. MERGE-PATH LOAD-BALANCED SEARCH
// ============================================================
// Merge A = item indices (A[i] = i, implicit) with B = row ends
// (off[1..R]): item i precedes row end e iff i < e (row ends win ties: an
// item equal to an end belongs to the next row). While walking the merged
// sequence, the number of row ends passed IS the row of the next item.
// Tile = 2,048 merged elements (items + row ends): its row-end range is
// staged in shared memory; each thread finds its diagonal by a search in
// shared memory and walks 8 elements. Work per tile is bounded whatever
// the row lengths: long rows are split across tiles, runs of empty rows
// cost one step each.

__device__ __forceinline__ int lbs_path(int na, const int* B, int nb, int diag, int a_base)
{
    int lo = diag - nb > 0 ? diag - nb : 0, hi = diag < na ? diag : na;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (a_base + mid < B[diag - 1 - mid]) lo = mid + 1; else hi = mid; }
    return lo;
}

__global__ void __launch_bounds__(BLOCK)
l_merge_path(const int* __restrict__ off, int W, int* __restrict__ row)
{
    __shared__ int s_end[TILE];
    __shared__ int range[2];
    const int* ends = off + 1;
    const int total = W + R;
    const int d0 = blockIdx.x * TILE, d1 = min(d0 + TILE, total);
    if (threadIdx.x == 0) { range[0] = lbs_path(W, ends, R, d0, 0); range[1] = lbs_path(W, ends, R, d1, 0); }
    __syncthreads();
    const int a0 = range[0], a1 = range[1], b0 = d0 - a0, b1 = d1 - a1;
    const int alen = a1 - a0, blen = b1 - b0, n = d1 - d0;
    for (int k = threadIdx.x; k < blen; k += BLOCK) s_end[k] = ends[b0 + k];
    __syncthreads();
    const int diag = min(static_cast<int>(threadIdx.x) * ITEMS, n);
    int i = lbs_path(alen, s_end, blen, diag, a0), j = diag - i;
    for (int q = 0; q < ITEMS && diag + q < n; ++q) {
        if (j >= blen || (i < alen && a0 + i < s_end[j])) { row[a0 + i] = b0 + j; ++i; }
        else ++j;
    }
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
    std::printf("GPU: %s. R = %d rows. Gitems/s = work items labelled per second.\n\n", prop.name, R);
    cusparseHandle_t handle;
    CUSPARSE_CHECK(cusparseCreate(&handle));
    bool all_ok = true;
    uint32_t s = 31u;
    auto u01 = [&]() { s = s * 1664525u + 1013904223u; return ((s >> 8) + 0.5) / 16777216.0; };

    for (int dist = 0; dist < 2; ++dist) {
        std::vector<int> off(R + 1, 0);
        for (int r = 0; r < R; ++r) {
            int c;
            if (dist == 0) c = 16;
            else { const double u = u01(); c = u < 0.999995 ? static_cast<int>(5 * u01()) : 100000 + static_cast<int>(900000 * u01()); }
            off[r + 1] = off[r] + c;
        }
        const int W = off[R];
        int max_len = 0, empty = 0;
        for (int r = 0; r < R; ++r) { max_len = std::max(max_len, off[r + 1] - off[r]); empty += off[r + 1] == off[r]; }
        std::vector<int> ref(W);
        for (int r = 0; r < R; ++r) for (int w = off[r]; w < off[r + 1]; ++w) ref[w] = r;
        int *d_off, *d_row;
        CUDA_CHECK(cudaMalloc(&d_off, (R + 1) * 4ull)); CUDA_CHECK(cudaMalloc(&d_row, static_cast<size_t>(W) * 4));
        CUDA_CHECK(cudaMemcpy(d_off, off.data(), (R + 1) * 4ull, cudaMemcpyHostToDevice));
        const std::vector<std::pair<const char*, std::function<void()>>> st = {
            {"1. Thread per row",                       [&]() { l_thread_per_row<<<R / BLOCK, BLOCK>>>(d_off, d_row); }},
            {"2. Warp per row",                         [&]() { l_warp_per_row<<<R / WPB, BLOCK>>>(d_off, d_row); }},
            {"3. Thread per item + binary search",      [&]() { l_binary<<<(W + BLOCK - 1) / BLOCK, BLOCK>>>(d_off, W, d_row); }},
            {"4. Merge-path load-balanced search",      [&]() { l_merge_path<<<(W + R + TILE - 1) / TILE, BLOCK>>>(d_off, W, d_row); }},
            {"5. cuSPARSE Xcsr2coo",                    [&]() { CUSPARSE_CHECK(cusparseXcsr2coo(handle, d_off, W, R, d_row, CUSPARSE_INDEX_BASE_ZERO)); }},
        };
        std::printf("%s: W = %d items, longest row %d, %d empty rows\n", dist == 0 ? "UNIFORM rows (16 items)" : "POWER-LAW rows", W, max_len, empty);
        std::printf("  %-44s %10s %12s %8s\n", "Strategy", "ms", "Gitems/s", "exact");
        std::printf("  %s\n", std::string(78, '-').c_str());
        std::vector<int> got(W);
        for (const auto& [name, run] : st) {
            CUDA_CHECK(cudaMemset(d_row, 0xff, static_cast<size_t>(W) * 4));
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_row, static_cast<size_t>(W) * 4, cudaMemcpyDeviceToHost));
            const bool ok = got == ref;
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-44s %10.3f %12.2f %8s\n", name, ms, W / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
        }
        std::printf("\n");
        CUDA_CHECK(cudaFree(d_off)); CUDA_CHECK(cudaFree(d_row));
    }
    CUSPARSE_CHECK(cusparseDestroy(handle));
    std::printf("6. Row-length sweep = the two tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — LOAD-BALANCED SEARCH
// ============================================================================
//
//  #  | Strategy                       | Balance                 | Per-item cost            | Use when
//  ---+--------------------------------+-------------------------+--------------------------+---------------------------
//  1  | thread per row                 | by rows (bad on hubs)   | 1 store                  | uniform short rows
//  2  | warp per row                   | by rows, 32 lanes       | 1 store, idle lanes      | uniform long rows
//  3  | thread per item + bsearch      | perfect                 | log2 R loads (cached)    | simple and robust
//  4  | merge-path LBS                 | perfect (items + rows)  | ~1 smem step             | DEFAULT irregular work
//  5  | cuSPARSE Xcsr2coo              | library                 | library                  | plain CSR -> COO
//
//  THE LESSONS:
//    1. Parallelize over WORK ITEMS, not over owners, when owner sizes vary.
//    2. "Which owner has item w?" for all w at once is a merge of item ids with owner boundaries.
//    3. Count empty owners too: merge path gives each one a step, so tiles stay bounded.
// ============================================================================
