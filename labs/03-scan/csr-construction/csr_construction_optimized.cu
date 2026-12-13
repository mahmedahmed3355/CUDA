// ============================================================================
//  CSR CONSTRUCTION (COO -> CSR) — OPTIMIZATION STRATEGIES (Scan pattern)
// ============================================================================
//  Input : an UNSORTED list of non-zeros (COO):  (row[i], col[i], val[i]), i < nnz
//  Output: CSR
//      row_ptr[M + 1] : row r owns entries row_ptr[r] .. row_ptr[r+1]-1
//      col[nnz], val[nnz] grouped by row
//  row_ptr = EXCLUSIVE SCAN of the per-row counts (+ the total at the end).
//
//      COO (unsorted)          counts   row_ptr     CSR col / val
//      (2,1,a) (0,3,b)         r0: 2    [0,         r0: 3 b | 0 d
//      (1,0,c) (0,0,d)         r1: 1     2,         r1: 0 c
//      (2,2,e)                 r2: 2     3,         r2: 1 a | 2 e
//                                        5]
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo csr_construction_optimized.cu -lcusparse -o csr
//  Run:     ./csr
//
//  Where it is used: every sparse pipeline (SpMV, SpMM, graph analytics, GNNs:
//  edge lists -> adjacency in CSR), finite elements (assembly), sparse
//  attention masks, recommender matrices. torch.sparse_coo_tensor(...).to_sparse_csr().
//
//  What is NEW (it combines Histogram + Scan + Radix Sort + Segmented ops):
//
//    1. TWO ROUTES:
//         count-based : histogram of rows -> scan -> scatter with a cursor
//                       (atomics: fast, but entries inside a row land in a
//                        random order; hot rows = atomic contention)
//         sort-based  : radix sort by row (stable) -> row_ptr from the
//                       segment starts (deterministic, cost independent of
//                       the row distribution)
//
//    2. CANONICAL CSR: libraries often require columns SORTED inside every
//       row and NO duplicate (row, col) entries. Sorting by the combined key
//       row * K + col gives the order; a reduce-by-key merges duplicates.
//
//    3. FEWER KEY BITS: rows < 2^15 -> sorting by row needs only 15 bits ->
//       2 radix passes instead of 4 (end_bit).
//
//    4. PACKED PAYLOADS: (col, val) packed into one 64-bit value travels with
//       the sort key — no gather kernel afterwards.
//
//  Strategy list:
//   BASIC
//     1. One thread, sequential                           (stable)
//     2. Atomic counting -> CUB scan -> atomic scatter    (rows' order random)
//   ADVANCED
//     3. Sort-based: CUB SortPairs by row (15 bits) + packed (col,val) payload,
//        row_ptr from segment starts
//     4. Canonical: sort by (row, col) combined key -> columns sorted per row
//     5. row_ptr by binary search (one thread per row) instead of segment starts
//     6. cuSPARSE cusparseXcoo2csr (library row_ptr from sorted rows)
//   COMBINED
//     7. Canonical CSR with DUPLICATES MERGED: sort (row, col) + ReduceByKey
//     8. Skew sweep: uniform rows vs power-law rows (hot rows): atomics vs sort
// ============================================================================

#include <cuda_runtime.h>
#include <cusparse.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

// ============================================================
// ERROR CHECKING
// ============================================================

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error: %s (%s:%d)\n",                 \
                         cudaGetErrorString(err__), __FILE__, __LINE__);      \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

#define CUSPARSE_CHECK(call)                                                 \
    do {                                                                     \
        cusparseStatus_t st__ = (call);                                      \
        if (st__ != CUSPARSE_STATUS_SUCCESS) {                               \
            std::fprintf(stderr, "cuSPARSE error %d (%s:%d)\n",              \
                         (int)st__, __FILE__, __LINE__);                     \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

#define CUDA_KERNEL_CHECK() CUDA_CHECK(cudaGetLastError())

constexpr int BLOCK = 256;
constexpr int ROW_BITS = 15;                    // M = K = 2^15 = 32768
constexpr int M = 1 << ROW_BITS;
constexpr int K = 1 << ROW_BITS;

// Pack (col, val) in one 64-bit payload so it travels with the sort key.
__host__ __device__ __forceinline__ unsigned long long pack(int col, float val)
{
    unsigned v;
    std::memcpy(&v, &val, 4);
    return (static_cast<unsigned long long>(static_cast<unsigned>(col)) << 32) | v;
}
__host__ __device__ __forceinline__ void unpack(unsigned long long p, int& col, float& val)
{
    col = static_cast<int>(p >> 32);
    const unsigned v = static_cast<unsigned>(p);
    std::memcpy(&val, &v, 4);
}


// ============================================================
// 1. ONE THREAD, SEQUENTIAL (stable)
// ============================================================
// How it works: count rows, exclusive scan, then scatter with a running
//   cursor per row (cursor[] = copy of row_ptr). Entries keep their input
//   order inside each row.
// Advantages: the definition of the result.  Disadvantages: one thread.

__global__ void csr_sequential(const int* __restrict__ row, const int* __restrict__ col, const float* __restrict__ val,
                               int nnz, int* __restrict__ row_ptr, int* __restrict__ cursor,
                               int* __restrict__ out_col, float* __restrict__ out_val)
{
    for (int r = 0; r <= M; ++r) row_ptr[r] = 0;
    for (int i = 0; i < nnz; ++i) row_ptr[row[i] + 1]++;
    for (int r = 0; r < M; ++r) row_ptr[r + 1] += row_ptr[r];          // inclusive on the shifted array
    for (int r = 0; r < M; ++r) cursor[r] = row_ptr[r];
    for (int i = 0; i < nnz; ++i) {
        const int p = cursor[row[i]]++;
        out_col[p] = col[i]; out_val[p] = val[i];
    }
}


// ============================================================
// 2. ATOMIC COUNTING -> CUB SCAN -> ATOMIC SCATTER
// ============================================================
// How it works:
//   (A) count: atomicAdd(&counts[row[i]], 1)                 (a histogram)
//   (B) CUB exclusive scan over M + 1 counts -> row_ptr
//   (C) cursor = row_ptr (copy); scatter: p = atomicAdd(&cursor[row[i]], 1)
// Advantages:
//   - Simple; each entry read twice, written once; no sort.
// Disadvantages:
//   - Entries inside a row land in RANDOM order (non-deterministic).
//   - HOT ROWS: with a power-law distribution thousands of threads hit the
//     same counter -> serialized atomics (strategy 8 shows it).
//   - Scattered writes (every entry goes to a different place).

__global__ void __launch_bounds__(BLOCK)
count_rows(const int* __restrict__ row, int* __restrict__ counts, int nnz)
{
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < nnz; i += BLOCK * gridDim.x)
        atomicAdd(&counts[row[i]], 1);
}

__global__ void __launch_bounds__(BLOCK)
scatter_atomic(const int* __restrict__ row, const int* __restrict__ col, const float* __restrict__ val, int nnz,
               int* __restrict__ cursor, int* __restrict__ out_col, float* __restrict__ out_val)
{
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < nnz; i += BLOCK * gridDim.x) {
        const int p = atomicAdd(&cursor[row[i]], 1);
        out_col[p] = col[i]; out_val[p] = val[i];
    }
}


// ============================================================
// 3. SORT-BASED: SortPairs BY ROW (15 bits) + PACKED PAYLOAD
// ============================================================
// How it works:
//   pack_payload: p[i] = (col[i] << 32) | bits(val[i])
//   CUB SortPairs(keys = row, values = p, begin_bit 0, end_bit 15): stable,
//     and only 15 key bits -> 2 radix passes of 8 bits instead of 4.
//   row_ptr from SEGMENT STARTS: entry i whose row differs from entry i-1
//     writes row_ptr[q] = i for every q in (row[i-1], row[i]] — this also
//     fills EMPTY rows (rows with no entry get the start of the next one).
//   unpack the sorted payload into col / val.
// Advantages:
//   - Deterministic and STABLE (input order inside a row); no atomics, so
//     the cost does not depend on hot rows.
// Disadvantages:
//   - Sorting moves 4 + 8 = 12 bytes per entry per pass (2 passes).

__global__ void __launch_bounds__(BLOCK)
pack_payload(const int* __restrict__ col, const float* __restrict__ val, unsigned long long* __restrict__ p, int nnz)
{
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < nnz; i += BLOCK * gridDim.x) p[i] = pack(col[i], val[i]);
}

__global__ void __launch_bounds__(BLOCK)
unpack_payload(const unsigned long long* __restrict__ p, int* __restrict__ col, float* __restrict__ val, int nnz)
{
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < nnz; i += BLOCK * gridDim.x) {
        int c; float v; unpack(p[i], c, v); col[i] = c; val[i] = v;
    }
}

// row_ptr from sorted row ids. 'rows_of' returns the row of sorted entry i
// (a plain array here; derived from a combined key in strategy 7).
// n is read from device memory when n_dev != nullptr (strategy 7: the number
// of unique entries is only known on the device).
template <bool FROM_KEY>
__global__ void __launch_bounds__(BLOCK)
row_ptr_from_starts(const unsigned* __restrict__ sorted, int n_host, const int* __restrict__ n_dev, int* __restrict__ row_ptr)
{
    const int n = n_dev ? *n_dev : n_host;
    auto row_of = [&](int i) { return FROM_KEY ? static_cast<int>(sorted[i] >> ROW_BITS) : static_cast<int>(sorted[i]); };
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i <= n; i += BLOCK * gridDim.x) {
        const int prev = (i == 0) ? -1 : row_of(i - 1);
        const int cur  = (i == n) ? M  : row_of(i);          // past the end: fill up to row M
        for (int q = prev + 1; q <= cur; ++q) row_ptr[q] = i;
    }
}


// ============================================================
// 4. CANONICAL: SORT BY THE COMBINED KEY (row, col)
// ============================================================
// How it works: key = row * K + col = (row << 15) | col  (30 bits);
//   CUB SortPairs(keys, values = val, end_bit 30): rows grouped AND columns
//   sorted inside each row (ties = duplicates keep input order). No packing:
//   row and col are both recovered from the key.
// Advantages:
//   - The CANONICAL CSR most sparse libraries require (sorted columns), in
//     one sort. 8 bytes per entry per pass (key + float value).
// Disadvantages:
//   - 30 key bits -> 4 radix passes (vs 2 for strategy 3).
//   - Duplicates are kept (see 7).

__global__ void __launch_bounds__(BLOCK)
make_combined_keys(const int* __restrict__ row, const int* __restrict__ col, unsigned* __restrict__ key, int nnz)
{
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < nnz; i += BLOCK * gridDim.x)
        key[i] = (static_cast<unsigned>(row[i]) << ROW_BITS) | static_cast<unsigned>(col[i]);
}

__global__ void __launch_bounds__(BLOCK)
cols_from_keys(const unsigned* __restrict__ key, int* __restrict__ out_col, int n_host, const int* __restrict__ n_dev)
{
    const int n = n_dev ? *n_dev : n_host;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += BLOCK * gridDim.x)
        out_col[i] = static_cast<int>(key[i] & (K - 1));
}


// ============================================================
// 5. row_ptr BY BINARY SEARCH (one thread per row)
// ============================================================
// How it works: row_ptr[r] = lower_bound(sorted_rows, r) for every r; the
//   last entry is nnz. Replaces the segment-start kernel of strategy 3.
// Advantages:
//   - Embarrassingly parallel over ROWS, no inner loop (the segment-start
//     kernel loops over gaps of empty rows); perfectly coalesced writes.
// Disadvantages:
//   - log2(nnz) = 24 dependent loads per row; for M << nnz it does much less
//     total work than one thread per entry, for M ~ nnz it does more.

__global__ void __launch_bounds__(BLOCK)
row_ptr_binary_search(const unsigned* __restrict__ sorted_rows, int nnz, int* __restrict__ row_ptr)
{
    for (int r = blockIdx.x * BLOCK + threadIdx.x; r <= M; r += BLOCK * gridDim.x) {
        int lo = 0, hi = nnz;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (static_cast<int>(sorted_rows[mid]) < r) lo = mid + 1; else hi = mid;
        }
        row_ptr[r] = lo;
    }
}


// ============================================================
// 6. cuSPARSE cusparseXcoo2csr
// ============================================================
// How it works: given SORTED row indices, cuSPARSE compresses them into
//   row_ptr. (Sorting is still yours: strategy 3's sort, then this call.)
// Advantages: library, one call. Disadvantages: needs -lcusparse; it is only
//   the compression step — the sort is the expensive part.


// ============================================================
// 7. CANONICAL + DUPLICATES MERGED: sort (row, col) + ReduceByKey
// ============================================================
// How it works: strategy 4's sort, then CUB ReduceByKey sums the values of
//   equal consecutive keys (= duplicate (row, col) entries): a SEGMENTED
//   REDUCE where the segments are runs of equal keys. The number of unique
//   entries stays on the DEVICE; the row_ptr and col kernels read it from a
//   device pointer (no host sync).
// Advantages:
//   - Produces exactly what assembly (finite elements, graph edge lists with
//     repeated edges) needs: unique, sorted entries with summed values.
// Disadvantages:
//   - One more pass over the sorted data; the final nnz is only known on the
//     device (read it back if the host needs it).

struct AddF { __host__ __device__ float operator()(float a, float b) const { return a + b; } };


// ============================================================
// 8. SKEW SWEEP — see the host code
// ============================================================
// Uniform rows (512 entries per row on average) vs power-law rows
// (row = M * u^3: a few rows hold most entries). Atomic counting/scatter
// (strategy 2) slows down on hot rows; the sort (3) costs about the same.


// ============================================================
// HOST HELPERS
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
    const int iterations = one_ms > 50.0f ? 2 : (one_ms > 5.0f ? 10 : 50);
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

struct Coo { std::vector<int> row, col; std::vector<float> val; };

static void make_coo(Coo& c, int nnz, bool power_law, uint32_t seed)
{
    c.row.resize(nnz); c.col.resize(nnz); c.val.resize(nnz);
    uint32_t s = seed;
    auto u01 = [&]() { s = s * 1664525u + 1013904223u; return (s >> 8) * (1.0f / 16777216.0f); };
    for (int i = 0; i < nnz; ++i) {
        const float u = u01();
        c.row[i] = power_law ? std::min(M - 1, static_cast<int>(M * u * u * u)) : std::min(M - 1, static_cast<int>(M * u));
        c.col[i] = std::min(K - 1, static_cast<int>(K * u01()));
        c.val[i] = u01();
    }
}

// CPU references: stable by row; stable by (row, col); merged duplicates.
struct Csr { std::vector<int> row_ptr, col; std::vector<float> val; };

static void cpu_csr(const Coo& c, bool by_col, bool merge, Csr& out)
{
    const int nnz = static_cast<int>(c.row.size());
    std::vector<int> idx(nnz);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        if (c.row[a] != c.row[b]) return c.row[a] < c.row[b];
        return by_col ? c.col[a] < c.col[b] : false;
    });
    out.row_ptr.assign(M + 1, 0); out.col.clear(); out.val.clear();
    for (int k = 0; k < nnz; ++k) {
        const int i = idx[k];
        if (merge && !out.col.empty() && k > 0 && c.row[idx[k - 1]] == c.row[i] && out.col.back() == c.col[i]) {
            out.val.back() += c.val[i];
            continue;
        }
        out.col.push_back(c.col[i]); out.val.push_back(c.val[i]); out.row_ptr[c.row[i] + 1]++;
    }
    for (int r = 0; r < M; ++r) out.row_ptr[r + 1] += out.row_ptr[r];
}


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int NNZ = 1 << 24;

    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s, %d SMs\n", prop.name, numSMs);
    std::printf("Matrix %d x %d, nnz = %d (COO, unsorted)\n\n", M, K, NNZ);

    // ---------------- Data + references ----------------
    Coo uni, pw;
    make_coo(uni, NNZ, false, 12345u);
    make_coo(pw,  NNZ, true,  777u);
    Csr ref_row_uni, ref_rc_uni, ref_merge_uni, ref_row_pw;
    cpu_csr(uni, false, false, ref_row_uni);
    cpu_csr(uni, true,  false, ref_rc_uni);
    cpu_csr(uni, true,  true,  ref_merge_uni);
    cpu_csr(pw,  false, false, ref_row_pw);
    std::printf("Duplicates merged (uniform): %d -> %zu unique entries\n", NNZ, ref_merge_uni.col.size());
    std::printf("Power-law: hottest row holds %d entries\n\n",
                [&]() { int mx = 0; for (int r = 0; r < M; ++r) mx = std::max(mx, ref_row_pw.row_ptr[r + 1] - ref_row_pw.row_ptr[r]); return mx; }());

    // ---------------- Device buffers ----------------
    int *d_row, *d_col, *d_rowptr, *d_counts, *d_cursor, *d_ocol, *d_nuniq;
    float *d_val, *d_oval, *d_vtmp;
    unsigned *d_keys, *d_keys2;
    unsigned long long *d_p, *d_p2;
    CUDA_CHECK(cudaMalloc(&d_row, NNZ * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col, NNZ * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_val, NNZ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rowptr, (M + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_counts, (M + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cursor, (M + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_ocol, NNZ * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_oval, NNZ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vtmp, NNZ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_keys,  NNZ * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&d_keys2, NNZ * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&d_p,  NNZ * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_p2, NNZ * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_nuniq, sizeof(int)));

    auto upload = [&](const Coo& c) {
        CUDA_CHECK(cudaMemcpy(d_row, c.row.data(), NNZ * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_col, c.col.data(), NNZ * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_val, c.val.data(), NNZ * sizeof(float), cudaMemcpyHostToDevice));
    };

    // CUB temp storage (max of everything used below)
    size_t b1 = 0, b2 = 0, b3 = 0, b4 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b1, d_counts, d_rowptr, M + 1));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, b2, reinterpret_cast<const unsigned*>(d_row), d_keys, d_p, d_p2, NNZ, 0, ROW_BITS));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, b3, d_keys, d_keys2, d_val, d_vtmp, NNZ, 0, 2 * ROW_BITS));
    CUDA_CHECK(cub::DeviceReduce::ReduceByKey(nullptr, b4, d_keys2, d_keys, d_vtmp, d_oval, d_nuniq, AddF(), NNZ));
    const size_t cub_bytes = std::max({b1, b2, b3, b4});
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    cusparseHandle_t sp;
    CUSPARSE_CHECK(cusparseCreate(&sp));

    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, scatter_atomic, BLOCK, 0));
    const int G = std::max(1, numSMs * perSM);

    // ---------------- Strategies (each fills d_rowptr, d_ocol, d_oval) ----------------
    auto s1 = [&]() { csr_sequential<<<1, 1>>>(d_row, d_col, d_val, NNZ, d_rowptr, d_cursor, d_ocol, d_oval); };
    auto s2 = [&]() {
        CUDA_CHECK(cudaMemsetAsync(d_counts, 0, (M + 1) * sizeof(int)));
        count_rows<<<G, BLOCK>>>(d_row, d_counts, NNZ);
        size_t b = cub_bytes;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub, b, d_counts, d_rowptr, M + 1));   // last = nnz
        CUDA_CHECK(cudaMemcpyAsync(d_cursor, d_rowptr, M * sizeof(int), cudaMemcpyDeviceToDevice));
        scatter_atomic<<<G, BLOCK>>>(d_row, d_col, d_val, NNZ, d_cursor, d_ocol, d_oval);
    };
    // sort by row (15 bits) with packed (col, val); 'rowptr_kind': 0 = segment starts, 1 = binary search, 2 = cuSPARSE
    auto sort_by_row = [&](int rowptr_kind) {
        pack_payload<<<G, BLOCK>>>(d_col, d_val, d_p, NNZ);
        size_t b = cub_bytes;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_cub, b, reinterpret_cast<const unsigned*>(d_row), d_keys,
                                                   d_p, d_p2, NNZ, 0, ROW_BITS));
        if (rowptr_kind == 0) row_ptr_from_starts<false><<<G, BLOCK>>>(d_keys, NNZ, nullptr, d_rowptr);
        if (rowptr_kind == 1) row_ptr_binary_search<<<(M + 1 + BLOCK - 1) / BLOCK, BLOCK>>>(d_keys, NNZ, d_rowptr);
        if (rowptr_kind == 2)
            CUSPARSE_CHECK(cusparseXcoo2csr(sp, reinterpret_cast<const int*>(d_keys), NNZ, M, d_rowptr, CUSPARSE_INDEX_BASE_ZERO));
        unpack_payload<<<G, BLOCK>>>(d_p2, d_ocol, d_oval, NNZ);
    };
    auto s4 = [&]() {
        make_combined_keys<<<G, BLOCK>>>(d_row, d_col, d_keys, NNZ);
        size_t b = cub_bytes;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_cub, b, d_keys, d_keys2, d_val, d_oval, NNZ, 0, 2 * ROW_BITS));
        row_ptr_from_starts<true><<<G, BLOCK>>>(d_keys2, NNZ, nullptr, d_rowptr);
        cols_from_keys<<<G, BLOCK>>>(d_keys2, d_ocol, NNZ, nullptr);
    };
    auto s7 = [&]() {
        make_combined_keys<<<G, BLOCK>>>(d_row, d_col, d_keys, NNZ);
        size_t b = cub_bytes;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_cub, b, d_keys, d_keys2, d_val, d_vtmp, NNZ, 0, 2 * ROW_BITS));
        b = cub_bytes;
        CUDA_CHECK(cub::DeviceReduce::ReduceByKey(d_cub, b, d_keys2, d_keys, d_vtmp, d_oval, d_nuniq, AddF(), NNZ));
        row_ptr_from_starts<true><<<G, BLOCK>>>(d_keys, 0, d_nuniq, d_rowptr);          // unique count from the device
        cols_from_keys<<<G, BLOCK>>>(d_keys, d_ocol, 0, d_nuniq);
    };

    // ---------------- Validation ----------------
    std::vector<int> h_rp(M + 1), h_col(NNZ);
    std::vector<float> h_val(NNZ);
    // exact: same row_ptr, col, val in the same order;  per_row_set: order inside rows may differ
    auto check = [&](const Csr& ref, bool per_row_set, bool approx_val) {
        CUDA_CHECK(cudaMemcpy(h_rp.data(), d_rowptr, (M + 1) * sizeof(int), cudaMemcpyDeviceToHost));
        if (h_rp != ref.row_ptr) return false;
        const int n = ref.row_ptr[M];
        CUDA_CHECK(cudaMemcpy(h_col.data(), d_ocol, n * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_val.data(), d_oval, n * sizeof(float), cudaMemcpyDeviceToHost));
        if (!per_row_set) {
            for (int i = 0; i < n; ++i) {
                if (h_col[i] != ref.col[i]) return false;
                if (approx_val ? std::fabs(h_val[i] - ref.val[i]) > 1e-5f * std::max(1.0f, std::fabs(ref.val[i]))
                               : h_val[i] != ref.val[i]) return false;
            }
            return true;
        }
        for (int r = 0; r < M; ++r) {                       // compare each row as a multiset
            std::vector<std::pair<int, float>> a, b;
            for (int i = ref.row_ptr[r]; i < ref.row_ptr[r + 1]; ++i) { a.push_back({h_col[i], h_val[i]}); b.push_back({ref.col[i], ref.val[i]}); }
            std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
            if (a != b) return false;
        }
        return true;
    };

    struct Result { std::string name; float ms_uni; float ms_pw; std::string order; bool ok; };
    std::vector<Result> results;
    auto add = [&](const char* name, const std::function<void()>& run, const char* order,
                   const Csr* ref_uni_p, bool per_row_set, bool approx, bool also_pw) {
        upload(uni);
        CUDA_CHECK(cudaMemset(d_rowptr, 0xFF, (M + 1) * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_ocol, 0xFF, NNZ * sizeof(int)));
        run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        bool ok = check(*ref_uni_p, per_row_set, approx);
        const float t_uni = benchmark(run);
        float t_pw = 0.0f;
        if (also_pw) {
            upload(pw);
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            ok = ok && check(ref_row_pw, per_row_set, approx);
            t_pw = benchmark(run);
        }
        results.push_back({name, t_uni, t_pw, order, ok});
    };

    add("1. One thread, sequential",                s1,                           "stable",      &ref_row_uni,   false, false, false);
    add("2. Atomic count | scan | atomic scatter",  s2,                           "random/row",  &ref_row_uni,   true,  false, true);
    add("3. Sort by row (15 bits) + packed payload",[&]() { sort_by_row(0); },    "stable",      &ref_row_uni,   false, false, true);
    add("4. Canonical: sort by (row, col)",         s4,                           "cols sorted", &ref_rc_uni,    false, false, false);
    add("5. Sort by row + row_ptr binary search",   [&]() { sort_by_row(1); },    "stable",      &ref_row_uni,   false, false, false);
    add("6. Sort by row + cuSPARSE coo2csr",        [&]() { sort_by_row(2); },    "stable",      &ref_row_uni,   false, false, false);
    add("7. Canonical + duplicates merged",         s7,                           "unique",      &ref_merge_uni, false, true,  false);

    // ---------------- Results table ----------------
    std::printf("%-46s %12s %14s %10s %13s  %s\n", "Strategy", "uniform ms", "power-law ms", "skew x", "order", "check");
    std::printf("%s\n", std::string(110, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        if (r.ms_pw > 0.0f)
            std::printf("%-46s %12.3f %14.3f %9.2fx %13s  %s\n", r.name.c_str(), r.ms_uni, r.ms_pw, r.ms_pw / r.ms_uni,
                        r.order.c_str(), r.ok ? "OK" : "FAIL");
        else
            std::printf("%-46s %12.3f %14s %10s %13s  %s\n", r.name.c_str(), r.ms_uni, "-", "-", r.order.c_str(), r.ok ? "OK" : "FAIL");
        all_ok = all_ok && r.ok;
    }
    std::printf("\nskew x = power-law time / uniform time (strategy 8): atomics suffer on hot rows, the sort does not.\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUSPARSE_CHECK(cusparseDestroy(sp));
    CUDA_CHECK(cudaFree(d_row)); CUDA_CHECK(cudaFree(d_col)); CUDA_CHECK(cudaFree(d_val));
    CUDA_CHECK(cudaFree(d_rowptr)); CUDA_CHECK(cudaFree(d_counts)); CUDA_CHECK(cudaFree(d_cursor));
    CUDA_CHECK(cudaFree(d_ocol)); CUDA_CHECK(cudaFree(d_oval)); CUDA_CHECK(cudaFree(d_vtmp));
    CUDA_CHECK(cudaFree(d_keys)); CUDA_CHECK(cudaFree(d_keys2)); CUDA_CHECK(cudaFree(d_p)); CUDA_CHECK(cudaFree(d_p2));
    CUDA_CHECK(cudaFree(d_nuniq)); CUDA_CHECK(cudaFree(d_cub));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — CSR CONSTRUCTION
// ============================================================================
//
//  #  | Strategy                    | Route        | Order inside rows  | Duplicates | Hot rows    | Use when
//  ---+-----------------------------+--------------+--------------------+------------+-------------+------------------------------
//  1  | sequential                  | count        | input order        | kept       | —           | reference
//  2  | atomic count + scatter      | count        | RANDOM             | kept       | SLOW        | order irrelevant, uniform rows
//  3  | sort by row + packed values | sort (2 pas) | input order        | kept       | unaffected  | deterministic CSR, fast
//  4  | sort by (row, col)          | sort (4 pas) | columns sorted     | kept       | unaffected  | canonical CSR for libraries
//  5  | row_ptr by binary search    | sort + search| input order        | kept       | unaffected  | M << nnz, many empty rows
//  6  | cuSPARSE coo2csr            | sort + lib   | input order        | kept       | unaffected  | library compression step
//  7  | sort + ReduceByKey          | sort + red.  | columns sorted     | MERGED     | unaffected  | assembly / repeated edges
//  8  | skew sweep                  | —            | —                  | —          | measured    | choosing count vs sort
//
//  THE LESSONS (what CSR construction adds):
//    1. row_ptr = exclusive scan of the row histogram: Histogram + Scan.
//    2. Count-based is fast but unordered and suffers on hot rows; sort-based
//       is deterministic and indifferent to the row distribution.
//    3. Sort only the bits you need (rows < 2^15 -> 2 passes) and pack the
//       payload so it travels with the key (no gather afterwards).
//    4. Canonical CSR = sort by the combined key; duplicates = a reduce by key
//       (segmented reduce on runs of equal keys).
//    5. Keep data-dependent sizes (unique count) on the device: kernels read
//       them through a pointer, the host never waits.
// ============================================================================
