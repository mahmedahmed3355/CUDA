// ============================================================================
//  OPTIMIZED FP16 TENSOR-CORE GEMM (HGEMM) — OPTIMIZATION STRATEGIES
// ============================================================================
//  C[M x N] fp32 = A[M x K] fp16 x B[K x N] fp16, row-major, 4096^3.
//  Step by step from a tiled WMMA kernel towards cuBLAS:
//    - bigger block tiles (128 x 128) and warp tiles (64 x 32 = 4 x 2
//      fragments per warp): more reuse per byte loaded
//    - shared-memory PADDING: WMMA reads columns of 16-byte rows; without
//      padding consecutive rows hit the same banks
//    - DOUBLE BUFFERING: load the next K-tile while the tensor cores work on
//      the current one (register prefetch on any GPU; cp.async on sm_80+,
//      which copies global -> shared without passing through registers)
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo tc_hgemm_optimized.cu -o tc_hgemm -lcublas
//  Run:     ./tc_hgemm
//
//  Strategy list (block 128 x 128 x 32, 8 warps, warp tile 64 x 32):
//   BASIC
//     1. Single-buffered shared memory, NO padding (bank conflicts in fragment loads)
//     2. Single-buffered, padded rows (+8 halves)
//   ADVANCED
//     3. Padded + register-prefetch double buffering (next tile loaded into registers during the math)
//     4. Padded + cp.async double buffering (sm_80+; skipped on older GPUs)
//     5. cuBLAS cublasGemmEx (tensor op) — the target
//   COMBINED
//     6. Accuracy check on 4,096 sampled outputs for every strategy
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

using namespace nvcuda;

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
#define CUBLAS_CHECK(call)                                                   \
    do {                                                                     \
        cublasStatus_t st__ = (call);                                        \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                 \
            std::fprintf(stderr, "cuBLAS error %d (%s:%d)\n",                \
                         static_cast<int>(st__), __FILE__, __LINE__);         \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

constexpr int M = 4096, N = 4096, K = 4096;
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int THREADS = 256;                    // 8 warps: 2 (rows) x 4 (cols)
constexpr int WM = 64, WN = 32;                 // warp tile -> 4 x 2 fragments of 16 x 16
constexpr int FM = WM / 16, FN = WN / 16;

enum Mode { SINGLE = 0, REG_PREFETCH = 1, CP_ASYNC = 2 };


// ============================================================
// cp.async helpers (sm_80+)
// ============================================================
// cp.async.cg copies 16 bytes global -> shared asynchronously (bypasses L1
// and registers); commit_group closes a batch; wait_group n waits until at
// most n batches are still in flight.

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
#else
    *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#endif
}
__device__ __forceinline__ void cp_async_commit()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int NPENDING>
__device__ __forceinline__ void cp_async_wait()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(NPENDING));
#endif
}


// ============================================================
// THE KERNEL (template: padding and buffering mode)
// ============================================================
// Tile loads: A tile 128 x 32 halves = 512 x 16 B, B tile 32 x 128 halves =
// 512 x 16 B; 256 threads move 2 + 2 vectors each.
// Math per K-tile: 2 k-steps of 16; per k-step each warp loads 4 A and 2 B
// fragments and issues 4 x 2 = 8 mma_sync.
// SINGLE      : load tile -> sync -> math -> sync (memory and math serialize)
// REG_PREFETCH: global loads of tile t+1 into registers are issued BEFORE
//               the math on tile t, stored to the other buffer after it
// CP_ASYNC    : tile t+1 copied into the other buffer by cp.async while the
//               math runs; wait_group(1) makes tile t visible

template <int PAD, int MODE>
__global__ void __launch_bounds__(THREADS)
hgemm(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C)
{
    constexpr int NBUF = MODE == SINGLE ? 1 : 2;
    constexpr int LDA = BK + PAD, LDB = BN + PAD;
    __shared__ __align__(128) __half As[NBUF][BM * LDA];
    __shared__ __align__(128) __half Bs[NBUF][BK * LDB];
    const int tid = threadIdx.x, warp = tid / 32, wy = warp / 4, wx = warp % 4;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;

    // per-thread vector coordinates (2 vectors of A, 2 of B)
    int ar[2], ac[2], br[2], bc[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int v = tid + r * THREADS;
        ar[r] = v / (BK / 8); ac[r] = (v % (BK / 8)) * 8;
        br[r] = v / (BN / 8); bc[r] = (v % (BN / 8)) * 8;
    }
    auto gA = [&](int r, int k0) { return A + static_cast<size_t>(row0 + ar[r]) * K + k0 + ac[r]; };
    auto gB = [&](int r, int k0) { return B + static_cast<size_t>(k0 + br[r]) * N + col0 + bc[r]; };
    auto sA = [&](int buf, int r) { return &As[buf][ar[r] * LDA + ac[r]]; };
    auto sB = [&](int buf, int r) { return &Bs[buf][br[r] * LDB + bc[r]]; };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][FN];
    #pragma unroll
    for (int i = 0; i < FM; ++i)
        #pragma unroll
        for (int j = 0; j < FN; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    auto math = [&](int buf) {
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[FM];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[FN];
            #pragma unroll
            for (int i = 0; i < FM; ++i) wmma::load_matrix_sync(a[i], &As[buf][(wy * WM + i * 16) * LDA + kk], LDA);
            #pragma unroll
            for (int j = 0; j < FN; ++j) wmma::load_matrix_sync(b[j], &Bs[buf][kk * LDB + wx * WN + j * 16], LDB);
            #pragma unroll
            for (int i = 0; i < FM; ++i)
                #pragma unroll
                for (int j = 0; j < FN; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
    };

    if (MODE == SINGLE) {
        for (int k0 = 0; k0 < K; k0 += BK) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                *reinterpret_cast<uint4*>(sA(0, r)) = *reinterpret_cast<const uint4*>(gA(r, k0));
                *reinterpret_cast<uint4*>(sB(0, r)) = *reinterpret_cast<const uint4*>(gB(r, k0));
            }
            __syncthreads();
            math(0);
            __syncthreads();
        }
    } else if (MODE == REG_PREFETCH) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            *reinterpret_cast<uint4*>(sA(0, r)) = *reinterpret_cast<const uint4*>(gA(r, 0));
            *reinterpret_cast<uint4*>(sB(0, r)) = *reinterpret_cast<const uint4*>(gB(r, 0));
        }
        __syncthreads();
        int cur = 0;
        for (int k0 = 0; k0 < K; k0 += BK) {
            uint4 ra[2], rb[2];
            const bool more = k0 + BK < K;
            if (more) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) { ra[r] = *reinterpret_cast<const uint4*>(gA(r, k0 + BK)); rb[r] = *reinterpret_cast<const uint4*>(gB(r, k0 + BK)); }
            }
            math(cur);                                            // global loads above are in flight meanwhile
            if (more) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) { *reinterpret_cast<uint4*>(sA(cur ^ 1, r)) = ra[r]; *reinterpret_cast<uint4*>(sB(cur ^ 1, r)) = rb[r]; }
            }
            __syncthreads();
            cur ^= 1;
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 2; ++r) { cp_async16(sA(0, r), gA(r, 0)); cp_async16(sB(0, r), gB(r, 0)); }
        cp_async_commit();
        int cur = 0;
        for (int k0 = 0; k0 < K; k0 += BK) {
            if (k0 + BK < K) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) { cp_async16(sA(cur ^ 1, r), gA(r, k0 + BK)); cp_async16(sB(cur ^ 1, r), gB(r, k0 + BK)); }
                cp_async_commit();
                cp_async_wait<1>();                               // tile k0 has landed, tile k0 + BK may be in flight
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            math(cur);
            __syncthreads();                                      // everyone done with buffer cur before it is refilled
            cur ^= 1;
        }
    }
    #pragma unroll
    for (int i = 0; i < FM; ++i)
        #pragma unroll
        for (int j = 0; j < FN; ++j)
            wmma::store_matrix_sync(C + static_cast<size_t>(row0 + wy * WM + i * 16) * N + col0 + wx * WN + j * 16, acc[i][j], N, wmma::mem_row_major);
}


// ============================================================
// HOST
// ============================================================

template <typename Launcher>
static float benchmark(Launcher launch)
{
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
    launch(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < 20; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop)); CUDA_CHECK(cudaEventSynchronize(stop)); CUDA_CHECK(cudaGetLastError());
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    return ms / 20;
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    if (prop.major < 7) { std::printf("Tensor cores need sm_70+.\n"); return EXIT_SUCCESS; }
    const bool has_cp_async = prop.major >= 8;
    std::printf("GPU: %s (sm_%d%d). HGEMM %d^3, block %dx%dx%d, warp tile %dx%d. cp.async: %s\n\n",
                prop.name, prop.major, prop.minor, M, BM, BN, BK, WM, WN, has_cp_async ? "yes" : "no (sm_80+)");

    std::vector<__half> hA(static_cast<size_t>(M) * K), hB(static_cast<size_t>(K) * N);
    uint32_t s = 3u;
    auto u = [&]() { s = s * 1664525u + 1013904223u; return static_cast<float>((s >> 8) / 16777216.0 * 2.0 - 1.0); };
    for (auto& x : hA) x = __float2half(u());
    for (auto& x : hB) x = __float2half(u());
    std::vector<std::pair<int, int>> samples(4096);
    std::vector<double> sref(samples.size());
    for (size_t t = 0; t < samples.size(); ++t) {
        s = s * 1664525u + 1013904223u; const int r = (s >> 8) % M; s = s * 1664525u + 1013904223u; const int c = (s >> 8) % N;
        samples[t] = {r, c};
        double acc = 0;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(__half2float(hA[static_cast<size_t>(r) * K + k])) * __half2float(hB[static_cast<size_t>(k) * N + c]);
        sref[t] = acc;
    }
    __half *d_A, *d_B;
    float* d_C;
    CUDA_CHECK(cudaMalloc(&d_A, hA.size() * 2)); CUDA_CHECK(cudaMalloc(&d_B, hB.size() * 2)); CUDA_CHECK(cudaMalloc(&d_C, static_cast<size_t>(M) * N * 4));
    CUDA_CHECK(cudaMemcpy(d_A, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_B, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float one = 1.0f, zero = 0.0f;
    const dim3 grid(N / BN, M / BM);
    struct S { const char* name; bool enabled; std::function<void()> run; };
    const std::vector<S> st = {
        {"1. Single buffer, no padding",          true,         [&]() { hgemm<0, SINGLE><<<grid, THREADS>>>(d_A, d_B, d_C); }},
        {"2. Single buffer, padded (+8)",         true,         [&]() { hgemm<8, SINGLE><<<grid, THREADS>>>(d_A, d_B, d_C); }},
        {"3. Padded + register-prefetch 2-buffer", true,        [&]() { hgemm<8, REG_PREFETCH><<<grid, THREADS>>>(d_A, d_B, d_C); }},
        {"4. Padded + cp.async 2-buffer (sm_80+)", has_cp_async, [&]() { hgemm<8, CP_ASYNC><<<grid, THREADS>>>(d_A, d_B, d_C); }},
        {"5. cuBLAS GemmEx (tensor op)",          true,         [&]() { CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, d_B, CUDA_R_16F, N,
                                                                                              d_A, CUDA_R_16F, K, &zero, d_C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)); }},
    };
    bool all_ok = true;
    float cublas_ms = 0;
    std::vector<float> got(static_cast<size_t>(M) * N);
    std::vector<float> times;
    std::printf("  %-44s %10s %10s %12s %8s\n", "Strategy", "ms", "TFLOP/s", "max rel err", "ok");
    std::printf("  %s\n", std::string(90, '-').c_str());
    for (const S& x : st) {
        if (!x.enabled) { std::printf("  %-44s %10s\n", x.name, "skipped"); continue; }
        CUDA_CHECK(cudaMemset(d_C, 0, got.size() * 4));
        x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_C, got.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0;
        for (size_t t = 0; t < samples.size(); ++t)
            err = std::max(err, std::fabs(got[static_cast<size_t>(samples[t].first) * N + samples[t].second] - sref[t]) / (1.0 + std::fabs(sref[t])));
        const bool ok = err < 1e-3;
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        if (x.name[0] == '5') cublas_ms = ms;
        std::printf("  %-44s %10.3f %10.2f %12.2e %8s\n", x.name, ms, 2.0 * M * N * K / (ms * 1e-3) / 1e12, err, ok ? "yes" : "NO");
    }
    std::printf("\n  (cuBLAS: %.3f ms. Next steps towards it: swizzled smem layouts, ldmatrix + mma.sync, 3-4 stage pipelines,\n"
                "   larger warp tiles, a fp16 or fused epilogue — see mma-ptx and gemm-epilogue-fusion.)\n", cublas_ms);
    std::printf("6. Accuracy checked for every strategy. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUBLAS_CHECK(cublasDestroy(handle));
    for (void* p : {static_cast<void*>(d_A), static_cast<void*>(d_B), static_cast<void*>(d_C)}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — OPTIMIZED HGEMM
// ============================================================================
//
//  #  | Strategy                          | Smem layout | Overlap of load and math     | Use when
//  ---+-----------------------------------+-------------+------------------------------+------------------------------
//  1  | single buffer, no padding         | conflicts   | none                         | baseline
//  2  | single buffer, padded             | +8 halves   | none                         | always pad (or swizzle)
//  3  | register-prefetch double buffer   | padded      | global loads hidden          | DEFAULT before sm_80
//  4  | cp.async double buffer            | padded      | async copies, no registers   | DEFAULT sm_80+ (3-4 stages)
//  5  | cuBLAS                            | swizzled    | multi-stage, tuned per GPU   | production
//
//  THE LESSONS:
//    1. Reuse: block tile 128 x 128 and 8 fragments per warp keep tensor cores fed.
//    2. Fragment loads read columns of rows: pad or swizzle shared memory.
//    3. Overlap the next tile's loads with the current tile's math (registers or cp.async).
// ============================================================================
