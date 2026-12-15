// ============================================================================
//  TENSOR CORES WITH WMMA: FP16 GEMM BASICS — OPTIMIZATION STRATEGIES
// ============================================================================
//  C[M x N] (fp32) = A[M x K] (fp16) x B[K x N] (fp16), row-major, M = N = K = 4096
//  (137 GFLOP). Tensor cores execute a whole small matrix product per
//  instruction (a warp computes 16 x 16 x 16 in a few cycles), with fp16
//  inputs and fp32 accumulation. The CUDA C++ entry point is WMMA
//  (nvcuda::wmma): a warp loads FRAGMENTS (opaque register tiles), calls
//  mma_sync, and stores the accumulator fragment.
//  Tensor cores raise the compute roof ~8-16x over CUDA cores; the
//  remaining problem is feeding them: the same tiling / reuse story as
//  SGEMM (labs/05-gemm), now with 16 x 16 tiles per warp instruction.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo tc_wmma_basics_optimized.cu -o tc_wmma -lcublas
//           (needs sm_70+; T4 = sm_75)
//  Run:     ./tc_wmma
//
//  Strategy list:
//   BASIC (CUDA cores)
//     1. Naive: thread per output element, fp16 -> fp32 multiply-add loop over K
//     2. Shared-memory tiled 32 x 32 (CUDA cores)
//   TENSOR CORES
//     3. WMMA, one warp per 16 x 16 output tile, fragments loaded straight from global memory
//     4. WMMA with block tiling: 4 warps compute 64 x 64, A/B tiles staged in padded shared memory,
//        each warp holds 2 x 2 accumulator fragments (reuse of every loaded fragment)
//   LIBRARIES
//     5. cuBLAS cublasGemmEx (fp16 in, fp32 compute, tensor-op algorithm)
//     6. cuBLAS SGEMM on fp32 copies (CUDA-core roof for comparison)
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


// ============================================================
// 1. NAIVE (CUDA cores)
// ============================================================

__global__ void g_naive(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc = fmaf(__half2float(A[static_cast<size_t>(row) * K + k]), __half2float(B[static_cast<size_t>(k) * N + col]), acc);
    C[static_cast<size_t>(row) * N + col] = acc;
}


// ============================================================
// 2. SHARED-MEMORY TILED (CUDA cores)
// ============================================================
// 32 x 32 tiles of A and B in shared memory; each element loaded once per
// tile and reused 32 times. Still CUDA-core FMAs.

__global__ void g_tiled(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C)
{
    __shared__ float As[32][33], Bs[32][33];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * 32 + ty, col = blockIdx.x * 32 + tx;
    float acc = 0.f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        As[ty][tx] = __half2float(A[static_cast<size_t>(row) * K + k0 + tx]);
        Bs[ty][tx] = __half2float(B[static_cast<size_t>(k0 + ty) * N + col]);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) acc = fmaf(As[ty][k], Bs[k][tx], acc);
        __syncthreads();
    }
    C[static_cast<size_t>(row) * N + col] = acc;
}


// ============================================================
// 3. WMMA, WARP PER 16 x 16 TILE, GLOBAL LOADS
// ============================================================
// Definition: warp (i, j) owns C[16i .. 16i+16, 16j .. 16j+16]; for every
//   k-step of 16 it loads an A fragment (16 x 16, row-major, ld = K) and a
//   B fragment (ld = N) from global memory and calls mma_sync.
// Advantages: tensor-core math, 20 lines of code.
// Disadvantages: every fragment is loaded from global memory by exactly one
//   warp and used once -> bandwidth-bound far below the tensor-core roof.

__global__ void g_wmma_naive(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int tiles_n = N / 16;
    const int ti = warp / tiles_n, tj = warp % tiles_n;
    if (ti >= M / 16) return;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.0f);
    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a, A + static_cast<size_t>(ti) * 16 * K + k, K);
        wmma::load_matrix_sync(b, B + static_cast<size_t>(k) * N + tj * 16, N);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(C + static_cast<size_t>(ti) * 16 * N + tj * 16, c, N, wmma::mem_row_major);
}


// ============================================================
// 4. WMMA WITH BLOCK + WARP TILING IN SHARED MEMORY
// ============================================================
// Definition: block of 4 warps computes a 64 x 64 tile of C. Per k-step of
//   32: the block loads A[64 x 32] and B[32 x 64] into shared memory with
//   16-byte vector loads (rows padded by 8 halves: fewer bank conflicts,
//   still 32-byte aligned rows for WMMA); warp (wy, wx) owns a 32 x 32
//   sub-tile = 2 x 2 accumulator fragments; each A fragment is used for 2
//   mma_sync and each B fragment for 2.
// Idea: global data reused 64/16 = 4x per block, fragments reused 2x per
//   warp -> arithmetic intensity high enough to approach the roof.
// Disadvantages: no double buffering (loads and math alternate); see the
//   hgemm-optimized lab for the full kernel.

constexpr int BM = 64, BN = 64, BK = 32, APAD = 8, BPAD = 8;

__global__ void __launch_bounds__(128)
g_wmma_tiled(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C)
{
    __shared__ __align__(32) __half As[BM][BK + APAD];
    __shared__ __align__(32) __half Bs[BK][BN + BPAD];
    const int warp = threadIdx.x / 32, wy = warp / 2, wx = warp % 2;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(c[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        // 64 x 32 halves of A = 256 uint4; 32 x 64 halves of B = 256 uint4; 128 threads x 2 each
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int v = threadIdx.x + r * 128;
            const int ar = v / (BK / 8), ac = (v % (BK / 8)) * 8;
            *reinterpret_cast<uint4*>(&As[ar][ac]) = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(row0 + ar) * K + k0 + ac);
            const int br = v / (BN / 8), bc = (v % (BN / 8)) * 8;
            *reinterpret_cast<uint4*>(&Bs[br][bc]) = *reinterpret_cast<const uint4*>(B + static_cast<size_t>(k0 + br) * N + col0 + bc);
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], &As[wy * 32 + i * 16][kk], BK + APAD);
            #pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &Bs[kk][wx * 32 + j * 16], BN + BPAD);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(C + static_cast<size_t>(row0 + wy * 32 + i * 16) * N + col0 + wx * 32 + j * 16, c[i][j], N, wmma::mem_row_major);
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
    CUDA_CHECK(cudaEventRecord(start)); launch(); CUDA_CHECK(cudaEventRecord(stop)); CUDA_CHECK(cudaEventSynchronize(stop));
    float one = 0; CUDA_CHECK(cudaEventElapsedTime(&one, start, stop));
    const int it = one > 100.f ? 2 : (one > 5.f ? 10 : 50);
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < it; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop)); CUDA_CHECK(cudaEventSynchronize(stop)); CUDA_CHECK(cudaGetLastError());
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    return ms / it;
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    if (prop.major < 7) { std::printf("Tensor cores need sm_70+; this GPU is sm_%d%d.\n", prop.major, prop.minor); return EXIT_SUCCESS; }
    std::printf("GPU: %s (sm_%d%d). C = A x B, M = N = K = %d, fp16 inputs, fp32 accumulation.\n\n", prop.name, prop.major, prop.minor, M);

    std::vector<__half> hA(static_cast<size_t>(M) * K), hB(static_cast<size_t>(K) * N);
    std::vector<float> fA(hA.size()), fB(hB.size());
    uint32_t s = 1u;
    auto u = [&]() { s = s * 1664525u + 1013904223u; return static_cast<float>((s >> 8) / 16777216.0 * 2.0 - 1.0); };
    for (size_t i = 0; i < hA.size(); ++i) { hA[i] = __float2half(u()); fA[i] = __half2float(hA[i]); }
    for (size_t i = 0; i < hB.size(); ++i) { hB[i] = __float2half(u()); fB[i] = __half2float(hB[i]); }
    // reference on 4,096 sampled entries (double accumulation of the fp16-rounded inputs)
    std::vector<std::pair<int, int>> samples(4096);
    std::vector<double> sref(samples.size());
    for (size_t t = 0; t < samples.size(); ++t) {
        s = s * 1664525u + 1013904223u; const int r = (s >> 8) % M; s = s * 1664525u + 1013904223u; const int c = (s >> 8) % N;
        samples[t] = {r, c};
        double acc = 0;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(fA[static_cast<size_t>(r) * K + k]) * fB[static_cast<size_t>(k) * N + c];
        sref[t] = acc;
    }

    __half *d_A, *d_B;
    float *d_C, *d_fA, *d_fB;
    CUDA_CHECK(cudaMalloc(&d_A, hA.size() * 2)); CUDA_CHECK(cudaMalloc(&d_B, hB.size() * 2)); CUDA_CHECK(cudaMalloc(&d_C, static_cast<size_t>(M) * N * 4));
    CUDA_CHECK(cudaMalloc(&d_fA, fA.size() * 4)); CUDA_CHECK(cudaMalloc(&d_fB, fB.size() * 4));
    CUDA_CHECK(cudaMemcpy(d_A, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_B, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fA, fA.data(), fA.size() * 4, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_fB, fB.data(), fB.size() * 4, cudaMemcpyHostToDevice));
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float one = 1.0f, zero = 0.0f;

    const std::vector<std::pair<const char*, std::function<void()>>> st = {
        {"1. Naive, CUDA cores",                     [&]() { g_naive<<<dim3(N / 16, M / 16), dim3(16, 16)>>>(d_A, d_B, d_C); }},
        {"2. Smem tiled 32x32, CUDA cores",          [&]() { g_tiled<<<dim3(N / 32, M / 32), dim3(32, 32)>>>(d_A, d_B, d_C); }},
        {"3. WMMA, warp per 16x16, global loads",    [&]() { g_wmma_naive<<<(M / 16) * (N / 16) / 4, 128>>>(d_A, d_B, d_C); }},
        {"4. WMMA, 64x64 block tiles in smem",       [&]() { g_wmma_tiled<<<dim3(N / BN, M / BM), 128>>>(d_A, d_B, d_C); }},
        // row-major C = A B  <=>  column-major C^T = B^T A^T
        {"5. cuBLAS GemmEx fp16 -> fp32 (tensor op)", [&]() { CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, d_B, CUDA_R_16F, N, d_A, CUDA_R_16F, K,
                                                                                    &zero, d_C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)); }},
        {"6. cuBLAS SGEMM fp32 (CUDA cores)",        [&]() { CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, d_fB, N, d_fA, K, &zero, d_C, N)); }},
    };
    bool all_ok = true;
    std::vector<float> got(static_cast<size_t>(M) * N);
    const double flops = 2.0 * M * N * K;
    std::printf("  %-44s %10s %10s %12s %8s\n", "Strategy", "ms", "TFLOP/s", "max rel err", "ok");
    std::printf("  %s\n", std::string(90, '-').c_str());
    for (const auto& [name, run] : st) {
        CUDA_CHECK(cudaMemset(d_C, 0, got.size() * 4));
        run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_C, got.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0;
        for (size_t t = 0; t < samples.size(); ++t)
            err = std::max(err, std::fabs(got[static_cast<size_t>(samples[t].first) * N + samples[t].second] - sref[t]) / (1.0 + std::fabs(sref[t])));
        const bool ok = err < 1e-3;
        all_ok = all_ok && ok;
        const float ms = benchmark(run);
        std::printf("  %-44s %10.3f %10.2f %12.2e %8s\n", name, ms, flops / (ms * 1e-3) / 1e12, err, ok ? "yes" : "NO");
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUBLAS_CHECK(cublasDestroy(handle));
    for (void* p : {static_cast<void*>(d_A), static_cast<void*>(d_B), static_cast<void*>(d_C), static_cast<void*>(d_fA), static_cast<void*>(d_fB)}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — WMMA BASICS
// ============================================================================
//
//  #  | Strategy                         | Math units   | Data reuse                     | Use when
//  ---+----------------------------------+--------------+--------------------------------+----------------------------
//  1  | naive                            | CUDA cores   | none (L1/L2 only)              | reference
//  2  | smem tiled 32 x 32               | CUDA cores   | 32x per element                | CUDA-core GEMM baseline
//  3  | WMMA, warp per tile, global      | tensor cores | none: bandwidth-bound          | learning the API
//  4  | WMMA, 64 x 64 smem tiles, 2x2/warp| tensor cores| 4x global, 2x fragment         | first useful TC kernel
//  5  | cuBLAS GemmEx (tensor op)        | tensor cores | full (double-buffered, swizzled)| production
//  6  | cuBLAS SGEMM                     | CUDA cores   | full                           | fp32 accuracy required
//
//  THE LESSONS:
//    1. Tensor cores multiply the compute roof; without reuse they just wait for memory.
//    2. Reuse comes from the same hierarchy as SGEMM: block tiles in smem, several fragments per warp.
//    3. fp16 inputs with fp32 accumulation keep errors ~1e-4 relative for K = 4096.
// ============================================================================
