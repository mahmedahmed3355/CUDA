// ============================================================================
//  DENSE -> SPARSE CONVERSION (PRUNED WEIGHTS -> CSR, and 2:4) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Converting a dense matrix with many zeros into CSR (row pointers, column
//  indices, values) is a 2D compaction: every row compacts its nonzeros,
//  and the row pointer is the prefix sum of the per-row counts. Used after
//  magnitude PRUNING of neural-network weights, when building sparse
//  attention masks, and before cuSPARSE SpMV/SpMM.
//  Matrix 8192 x 8192 fp32 (256 MB), sparsity 50% / 90% / 99%.
//
//  Also: STRUCTURED 2:4 sparsity (Ampere+ sparse tensor cores): in every
//  group of 4 consecutive weights keep the 2 largest |w|. Every row keeps
//  exactly half -> output offsets are KNOWN in advance: no count, no scan.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_dense_to_sparse_optimized.cu -o cmp_dense2sparse -lcusparse
//  Run:     ./cmp_dense2sparse
//
//  Strategy list (CSR from the pruned matrix):
//   BASIC
//     1. Thread per row: serial count pass, scan, serial fill pass (8,192 threads, uncoalesced)
//   ADVANCED
//     2. Warp per row: float4 loads + ballots to count, CUB scan, warp per row ordered fill
//     3. Block per row: block reduce to count, CUB scan, BlockScan ordered fill
//     4. cuSPARSE DenseToSparse (analysis + convert) — library baseline
//   STRUCTURED
//     5. 2:4 compression of the unpruned matrix: thread per group of 4, fixed output positions,
//        values + 4-bit metadata per group (two 2-bit indices) — no count, no scan
//   COMBINED
//     6. Sparsity sweep 50% / 90% / 99%
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cusparse.h>

#include <algorithm>
#include <cmath>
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
#define CUSPARSE_CHECK(call)                                                 \
    do {                                                                     \
        cusparseStatus_t st__ = (call);                                      \
        if (st__ != CUSPARSE_STATUS_SUCCESS) {                               \
            std::fprintf(stderr, "cuSPARSE error %d (%s:%d)\n",              \
                         static_cast<int>(st__), __FILE__, __LINE__);         \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

constexpr int M = 8192, K = 8192;
constexpr int K4 = K / 4;
constexpr int BLOCK = 256, WPB = BLOCK / 32;
constexpr int PER_THREAD = K / BLOCK;           // 32 elements per thread in block-per-row
constexpr unsigned FULL_MASK = 0xffffffffu;


// ============================================================
// 1. THREAD PER ROW
// ============================================================
// Definition: thread r loops over its row twice (count, then fill at
//   rowptr[r]).
// Disadvantages: only 8,192 threads; neighbouring threads read addresses
//   32 KB apart (no coalescing). The baseline of "obvious" code.

__global__ void s_thread_count(const float* __restrict__ A, int* __restrict__ cnt)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;
    int c = 0;
    for (int k = 0; k < K; ++k) c += A[static_cast<size_t>(r) * K + k] != 0.0f;
    cnt[r] = c;
}

__global__ void s_thread_fill(const float* __restrict__ A, const int* __restrict__ rowptr, int* __restrict__ col, float* __restrict__ val)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;
    int p = rowptr[r];
    for (int k = 0; k < K; ++k) {
        const float v = A[static_cast<size_t>(r) * K + k];
        if (v != 0.0f) { col[p] = k; val[p] = v; ++p; }
    }
}


// ============================================================
// 2. WARP PER ROW
// ============================================================
// Count: lanes read float4 (a warp covers 128 consecutive floats), 4
//   ballots, popc -> warp total; lane 0 writes cnt[r].
// Fill: same loads; per component k a ballot; lane's position = running
//   base + popc of earlier components' masks + popc(mask_k & lanes below).
//   Order inside a 128-float step: element 4*lane + k... so to emit in
//   COLUMN order the position must count all elements before (lane, k):
//   elements of lower lanes (all 4 components) + earlier components of
//   this lane. We compute per-lane counts (0..4) and a warp exclusive scan.
// Advantages: coalesced 16-byte loads, ordered, no atomics.

__device__ __forceinline__ int warp_excl_scan(int v, int lane, int& total)
{
    int inc = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL_MASK, inc, o); if (lane >= o) inc += t; }
    total = __shfl_sync(FULL_MASK, inc, 31);
    return inc - v;
}

__global__ void __launch_bounds__(BLOCK)
s_warp_count(const float4* __restrict__ A4, int* __restrict__ cnt)
{
    const int r = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= M) return;
    int c = 0;
    for (int k = lane; k < K4; k += 32) {
        const float4 v = __ldg(&A4[static_cast<size_t>(r) * K4 + k]);
        c += (v.x != 0.f) + (v.y != 0.f) + (v.z != 0.f) + (v.w != 0.f);
    }
    for (int o = 16; o > 0; o >>= 1) c += __shfl_down_sync(FULL_MASK, c, o);
    if (lane == 0) cnt[r] = c;
}

__global__ void __launch_bounds__(BLOCK)
s_warp_fill(const float4* __restrict__ A4, const int* __restrict__ rowptr, int* __restrict__ col, float* __restrict__ val)
{
    const int r = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= M) return;
    int base = rowptr[r];
    for (int k0 = 0; k0 < K4; k0 += 32) {
        const int k = k0 + lane;
        const float4 v = __ldg(&A4[static_cast<size_t>(r) * K4 + k]);
        const float c[4] = {v.x, v.y, v.z, v.w};
        const int mine = (c[0] != 0.f) + (c[1] != 0.f) + (c[2] != 0.f) + (c[3] != 0.f);
        int total = 0;
        int p = base + warp_excl_scan(mine, lane, total);
        #pragma unroll
        for (int q = 0; q < 4; ++q)
            if (c[q] != 0.f) { col[p] = 4 * k + q; val[p] = c[q]; ++p; }
        base += total;
    }
}


// ============================================================
// 3. BLOCK PER ROW
// ============================================================
// Count: 256 threads x 32 elements (8 float4 each, BLOCKED: thread t owns
//   columns 32t .. 32t+31), cub::BlockReduce.
// Fill: cub::BlockScan of the per-thread counts gives each thread its
//   output position; the thread writes its nonzeros in column order.
// Advantages: one block covers the whole 8,192-wide row in one step.
// Disadvantages: per-thread 32-element runs -> a warp's loads span 4 KB
//   (still full 128-byte lines per lane pair); block syncs.

using BlockReduceI = cub::BlockReduce<int, BLOCK>;
using BlockScanI = cub::BlockScan<int, BLOCK>;

__global__ void __launch_bounds__(BLOCK)
s_block_count(const float4* __restrict__ A4, int* __restrict__ cnt)
{
    __shared__ typename BlockReduceI::TempStorage red;
    const int r = blockIdx.x;
    const float4* row = A4 + static_cast<size_t>(r) * K4 + threadIdx.x * (PER_THREAD / 4);
    int c = 0;
    #pragma unroll
    for (int j = 0; j < PER_THREAD / 4; ++j) {
        const float4 v = __ldg(&row[j]);
        c += (v.x != 0.f) + (v.y != 0.f) + (v.z != 0.f) + (v.w != 0.f);
    }
    const int t = BlockReduceI(red).Sum(c);
    if (threadIdx.x == 0) cnt[r] = t;
}

__global__ void __launch_bounds__(BLOCK)
s_block_fill(const float4* __restrict__ A4, const int* __restrict__ rowptr, int* __restrict__ col, float* __restrict__ val)
{
    __shared__ typename BlockScanI::TempStorage scan;
    const int r = blockIdx.x;
    const float4* row = A4 + static_cast<size_t>(r) * K4 + threadIdx.x * (PER_THREAD / 4);
    float v[PER_THREAD];
    int c = 0;
    #pragma unroll
    for (int j = 0; j < PER_THREAD / 4; ++j) {
        const float4 q = __ldg(&row[j]);
        v[4 * j] = q.x; v[4 * j + 1] = q.y; v[4 * j + 2] = q.z; v[4 * j + 3] = q.w;
    }
    #pragma unroll
    for (int j = 0; j < PER_THREAD; ++j) c += v[j] != 0.f;
    int off = 0;
    BlockScanI(scan).ExclusiveSum(c, off);
    int p = rowptr[r] + off;
    #pragma unroll
    for (int j = 0; j < PER_THREAD; ++j)
        if (v[j] != 0.f) { col[p] = threadIdx.x * PER_THREAD + j; val[p] = v[j]; ++p; }
}


// ============================================================
// 5. STRUCTURED 2:4 COMPRESSION
// ============================================================
// Definition: group g = 4 consecutive weights of a row; keep the 2 with the
//   largest |w| (ties -> lower index); store them at val[2g], val[2g+1]
//   in column order and their positions (2 bits each) in meta[g].
// Idea: the number kept per group is CONSTANT -> every output position is
//   2g: compaction without a count pass or a scan; perfectly parallel and
//   coalesced (float4 in, float2 out).
// Advantages: the fastest "compaction" possible; hardware-supported format
//   (sparse tensor cores use exactly this, with 2-bit indices).
// Disadvantages: a constraint on the model (fine-tuning needed to recover
//   accuracy); always 50%.

__host__ __device__ __forceinline__ void top2_of4(const float (&w)[4], int& i0, int& i1)
{
    // indices of the two largest |w|, ties resolved to the lower index, returned in increasing order
    int a = 0;
    for (int j = 1; j < 4; ++j) if (fabsf(w[j]) > fabsf(w[a])) a = j;
    int b = a == 0 ? 1 : 0;
    for (int j = 0; j < 4; ++j) if (j != a && fabsf(w[j]) > fabsf(w[b])) b = j;
    i0 = a < b ? a : b; i1 = a < b ? b : a;
}

__global__ void __launch_bounds__(BLOCK)
s_24_compress(const float4* __restrict__ W4, float2* __restrict__ val2, uint8_t* __restrict__ meta, size_t groups)
{
    const size_t g = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (g >= groups) return;
    const float4 q = __ldg(&W4[g]);
    const float w[4] = {q.x, q.y, q.z, q.w};
    int i0, i1;
    top2_of4(w, i0, i1);
    val2[g] = make_float2(w[i0], w[i1]);
    meta[g] = static_cast<uint8_t>(i0 | (i1 << 2));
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
    const int iterations = one_ms > 100.0f ? 2 : (one_ms > 5.0f ? 10 : 30);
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

int main()
{
    const size_t NE = static_cast<size_t>(M) * K;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s. Matrix %d x %d fp32 (%.0f MB). GB/s = dense bytes read / time.\n\n", prop.name, M, K, NE * 4 / 1e6);

    std::vector<float> W(NE), P(NE);
    uint32_t s = 7u;
    for (auto& x : W) { s = s * 1664525u + 1013904223u; x = static_cast<float>((s >> 8) / 16777216.0 * 2.0 - 1.0); }
    float *d_W, *d_P, *d_val;
    int *d_cnt, *d_rowptr, *d_col;
    CUDA_CHECK(cudaMalloc(&d_W, NE * 4)); CUDA_CHECK(cudaMalloc(&d_P, NE * 4));
    CUDA_CHECK(cudaMalloc(&d_val, NE * 6 / 10 * 4)); CUDA_CHECK(cudaMalloc(&d_col, NE * 6 / 10 * 4));   // 50% + margin
    CUDA_CHECK(cudaMalloc(&d_cnt, (M + 1) * 4)); CUDA_CHECK(cudaMalloc(&d_rowptr, (M + 1) * 4));
    CUDA_CHECK(cudaMemcpy(d_W, W.data(), NE * 4, cudaMemcpyHostToDevice));
    size_t scan_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, d_cnt, d_rowptr, M + 1));
    void* d_scan = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scan, scan_bytes));
    auto scan = [&]() {                                           // cnt[M] = 0 -> rowptr[M] = nnz
        size_t b = scan_bytes;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_scan, b, d_cnt, d_rowptr, M + 1));
    };

    cusparseHandle_t handle;
    CUSPARSE_CHECK(cusparseCreate(&handle));
    bool all_ok = true;
    std::vector<int> rp(M + 1), cg;
    std::vector<float> vg;
    for (double sparsity : {0.5, 0.9, 0.99}) {
        const float thr = static_cast<float>(sparsity);           // |w| uniform in [0, 1): prune |w| <= sparsity
        std::vector<int> rref(M + 1, 0), cref;
        std::vector<float> vref;
        for (int r = 0; r < M; ++r) {
            for (int k = 0; k < K; ++k) {
                const float w = W[static_cast<size_t>(r) * K + k];
                const float p = std::fabs(w) > thr ? w : 0.0f;
                P[static_cast<size_t>(r) * K + k] = p;
                if (p != 0.0f) { cref.push_back(k); vref.push_back(p); }
            }
            rref[r + 1] = static_cast<int>(cref.size());
        }
        const int nnz = rref[M];
        CUDA_CHECK(cudaMemcpy(d_P, P.data(), NE * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_cnt, 0, (M + 1) * 4));
        const float4* P4 = reinterpret_cast<const float4*>(d_P);

        // cuSPARSE descriptors (the CSR arrays are our buffers)
        cusparseDnMatDescr_t dense;
        cusparseSpMatDescr_t sp;
        CUSPARSE_CHECK(cusparseCreateDnMat(&dense, M, K, K, d_P, CUDA_R_32F, CUSPARSE_ORDER_ROW));
        CUSPARSE_CHECK(cusparseCreateCsr(&sp, M, K, 0, d_rowptr, nullptr, nullptr, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                         CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
        size_t sp_bytes = 0;
        CUSPARSE_CHECK(cusparseDenseToSparse_bufferSize(handle, dense, sp, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, &sp_bytes));
        void* d_sp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sp, std::max<size_t>(sp_bytes, 1)));
        CUSPARSE_CHECK(cusparseDenseToSparse_analysis(handle, dense, sp, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, d_sp));   // fills rowptr, nnz
        CUSPARSE_CHECK(cusparseCsrSetPointers(sp, d_rowptr, d_col, d_val));

        struct S { const char* name; std::function<void()> run; };
        const std::vector<S> st = {
            {"1. Thread per row (count, scan, fill)", [&]() { s_thread_count<<<M / 128, 128>>>(d_P, d_cnt); scan(); s_thread_fill<<<M / 128, 128>>>(d_P, d_rowptr, d_col, d_val); }},
            {"2. Warp per row (float4, warp scan)",   [&]() { s_warp_count<<<M / WPB, BLOCK>>>(P4, d_cnt); scan(); s_warp_fill<<<M / WPB, BLOCK>>>(P4, d_rowptr, d_col, d_val); }},
            {"3. Block per row (BlockScan)",          [&]() { s_block_count<<<M, BLOCK>>>(P4, d_cnt); scan(); s_block_fill<<<M, BLOCK>>>(P4, d_rowptr, d_col, d_val); }},
            {"4. cuSPARSE DenseToSparse",             [&]() {
                CUSPARSE_CHECK(cusparseDenseToSparse_analysis(handle, dense, sp, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, d_sp));
                CUSPARSE_CHECK(cusparseDenseToSparse_convert(handle, dense, sp, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, d_sp)); }},
        };
        std::printf("Sparsity %.0f%% (nnz = %d)\n", sparsity * 100, nnz);
        std::printf("  %-42s %10s %10s %8s\n", "Strategy", "ms", "GB/s", "exact");
        std::printf("  %s\n", std::string(74, '-').c_str());
        cg.resize(nnz); vg.resize(nnz);
        for (const S& x : st) {
            CUDA_CHECK(cudaMemset(d_col, 0xff, nnz * 4ull + 4));
            x.run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(rp.data(), d_rowptr, (M + 1) * 4, cudaMemcpyDeviceToHost));
            bool ok = rp == rref;
            if (ok) {
                CUDA_CHECK(cudaMemcpy(cg.data(), d_col, nnz * 4ull, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(vg.data(), d_val, nnz * 4ull, cudaMemcpyDeviceToHost));
                ok = cg == cref && std::memcmp(vg.data(), vref.data(), nnz * 4ull) == 0;
            }
            all_ok = all_ok && ok;
            const float ms = benchmark(x.run);
            std::printf("  %-42s %10.3f %10.1f %8s\n", x.name, ms, NE * 4.0 / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
        }
        std::printf("\n");
        CUSPARSE_CHECK(cusparseDestroyDnMat(dense));
        CUSPARSE_CHECK(cusparseDestroySpMat(sp));
        CUDA_CHECK(cudaFree(d_sp));
    }

    // ---------------- 5. structured 2:4 ----------------
    {
        const size_t groups = NE / 4;
        float2* d_v2 = reinterpret_cast<float2*>(d_val);         // NE/2 floats = groups float2
        uint8_t* d_meta = nullptr;
        CUDA_CHECK(cudaMalloc(&d_meta, groups));
        auto run = [&]() { s_24_compress<<<static_cast<unsigned>((groups + BLOCK - 1) / BLOCK), BLOCK>>>(reinterpret_cast<const float4*>(d_W), d_v2, d_meta, groups); };
        run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> v2(NE / 2);
        std::vector<uint8_t> meta(groups);
        CUDA_CHECK(cudaMemcpy(v2.data(), d_val, NE / 2 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(meta.data(), d_meta, groups, cudaMemcpyDeviceToHost));
        bool ok = true;
        for (size_t g = 0; g < groups && ok; ++g) {
            const float w[4] = {W[4 * g], W[4 * g + 1], W[4 * g + 2], W[4 * g + 3]};
            int i0, i1;
            top2_of4(w, i0, i1);
            ok = meta[g] == (i0 | (i1 << 2)) && v2[2 * g] == w[i0] && v2[2 * g + 1] == w[i1];
        }
        all_ok = all_ok && ok;
        const float ms = benchmark(run);
        std::printf("Structured 2:4 (unpruned matrix, always 50%%)\n");
        std::printf("  %-42s %10.3f %10.1f %8s\n", "5. 2:4 compress (fixed positions, no scan)", ms, NE * 4.0 / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
        CUDA_CHECK(cudaFree(d_meta));
    }
    std::printf("\n6. Sparsity sweep = the three CSR tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUSPARSE_CHECK(cusparseDestroy(handle));
    for (void* p : {static_cast<void*>(d_W), static_cast<void*>(d_P), static_cast<void*>(d_val), static_cast<void*>(d_col),
                    static_cast<void*>(d_cnt), static_cast<void*>(d_rowptr), d_scan})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — DENSE -> SPARSE
// ============================================================================
//
//  #  | Strategy                   | Parallelism       | Loads            | Passes          | Use when
//  ---+----------------------------+-------------------+------------------+-----------------+---------------------------
//  1  | thread per row             | 8K threads        | uncoalesced      | 2 + scan        | never
//  2  | warp per row               | 8K warps          | float4 coalesced | 2 + scan        | DEFAULT (any width)
//  3  | block per row              | 8K blocks         | float4 runs      | 2 + scan        | very wide rows, few rows
//  4  | cuSPARSE DenseToSparse     | library           | library          | analysis + conv | production
//  5  | structured 2:4             | thread per group  | float4 -> float2 | 1, no scan      | sparse tensor cores
//
//  THE LESSONS:
//    1. CSR conversion = per-row compaction + a scan of row counts.
//    2. Map a row to a warp/block so loads are coalesced and the ordered fill is a local scan.
//    3. Structured sparsity removes the data-dependent part: fixed output positions, no scan.
// ============================================================================
