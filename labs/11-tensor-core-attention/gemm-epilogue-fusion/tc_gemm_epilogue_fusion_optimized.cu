// ============================================================================
//  GEMM EPILOGUE FUSION — OPTIMIZATION STRATEGIES
// ============================================================================
//  A transformer MLP / projection layer is rarely just a GEMM:
//      Y = act(X W + bias) + residual,   stored as fp16
//  X [M x K] fp16, W [K x N] fp16, bias [N] fp16, residual [M x N] fp16,
//  act = GELU (tanh form) or ReLU. M = N = 4096, K = 1024.
//  The GEMM is compute-bound; every separate element-wise pass over the
//  M x N output is pure memory traffic (4096^2 x 4-8 bytes per pass). Fusing
//  the epilogue into the GEMM removes those passes.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo tc_gemm_epilogue_fusion_optimized.cu -o tc_epi -lcublas -lcublasLt
//  Run:     ./tc_epi
//
//  Strategy list:
//   BASIC
//     1. cuBLAS GEMM (fp32 C) + 4 kernels: bias, GELU, residual, cast to fp16
//     2. cuBLAS GEMM (fp32 C) + ONE fused element-wise kernel
//   ADVANCED
//     3. cuBLAS GEMM with fp16 C + one fused half-precision element-wise kernel (half the traffic)
//     4. cuBLASLt GEMM with BIAS + GELU epilogue (fp16 out) + residual kernel
//     5. Custom WMMA GEMM with the WHOLE epilogue fused (fragments -> smem -> bias, GELU, residual, fp16)
//   COMBINED
//     6. Same fused WMMA kernel with ReLU: the activation is free once fused
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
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

constexpr int M = 4096, N = 4096, K = 1024;
constexpr size_t MN = static_cast<size_t>(M) * N;
constexpr int TILE = 64, BK = 32, LDA = BK + 8, LDB = TILE + 8, LDC = TILE + 4;
enum Act { GELU = 0, RELU = 1 };

__host__ __device__ __forceinline__ float gelu_tanh(float x)
{
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}
template <int ACT>
__device__ __forceinline__ float act(float x) { return ACT == GELU ? gelu_tanh(x) : fmaxf(x, 0.0f); }


// ============================================================
// STRATEGY 1: FOUR SEPARATE ELEMENT-WISE KERNELS
// ============================================================
// Each pass reads and writes the whole fp32 C: ~4 x 2 x 64 MB of traffic.

__global__ void k_bias(float* C, const __half* bias)
{ const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; if (i < MN) C[i] += __half2float(bias[i % N]); }
__global__ void k_gelu(float* C)
{ const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; if (i < MN) C[i] = gelu_tanh(C[i]); }
__global__ void k_residual(float* C, const __half* R)
{ const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; if (i < MN) C[i] += __half2float(R[i]); }
__global__ void k_cast(const float* C, __half* Y)
{ const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; if (i < MN) Y[i] = __float2half(C[i]); }


// ============================================================
// STRATEGY 2: ONE FUSED ELEMENT-WISE KERNEL ON fp32 C (4 elements / thread)
// ============================================================

__global__ void k_fused_f32(const float* __restrict__ C, const __half* __restrict__ bias, const __half* __restrict__ R, __half* __restrict__ Y)
{
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i >= MN) return;
    const float4 c = *reinterpret_cast<const float4*>(C + i);
    const int n = static_cast<int>(i % N);
    const float v[4] = {c.x, c.y, c.z, c.w};
    __align__(8) __half out[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) out[q] = __float2half(gelu_tanh(v[q] + __half2float(bias[n + q])) + __half2float(R[i + q]));
    *reinterpret_cast<uint2*>(Y + i) = *reinterpret_cast<const uint2*>(out);
}


// ============================================================
// STRATEGY 3: fp16 C + FUSED HALF KERNEL (8 elements / thread, 16-byte accesses)
// ============================================================

__global__ void k_fused_f16(const __half* __restrict__ C, const __half* __restrict__ bias, const __half* __restrict__ R, __half* __restrict__ Y)
{
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (i >= MN) return;
    const int n = static_cast<int>(i % N);
    const uint4 cv = *reinterpret_cast<const uint4*>(C + i);
    const uint4 bv = *reinterpret_cast<const uint4*>(bias + n);
    const uint4 rv = *reinterpret_cast<const uint4*>(R + i);
    const __half* c = reinterpret_cast<const __half*>(&cv);
    const __half* b = reinterpret_cast<const __half*>(&bv);
    const __half* r = reinterpret_cast<const __half*>(&rv);
    __align__(16) __half out[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) out[q] = __float2half(gelu_tanh(__half2float(c[q]) + __half2float(b[q])) + __half2float(r[q]));
    *reinterpret_cast<uint4*>(Y + i) = *reinterpret_cast<const uint4*>(out);
}

// Strategy 4 helper: Y += residual (in place, fp16)
__global__ void k_add_residual_f16(__half* __restrict__ Y, const __half* __restrict__ R)
{
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (i >= MN) return;
    uint4 yv = *reinterpret_cast<const uint4*>(Y + i);
    const uint4 rv = *reinterpret_cast<const uint4*>(R + i);
    __half2* y = reinterpret_cast<__half2*>(&yv);
    const __half2* r = reinterpret_cast<const __half2*>(&rv);
    #pragma unroll
    for (int q = 0; q < 4; ++q) y[q] = __hadd2(y[q], r[q]);
    *reinterpret_cast<uint4*>(Y + i) = yv;
}


// ============================================================
// STRATEGIES 5 + 6: WMMA GEMM WITH FUSED EPILOGUE
// ============================================================
// Definition : 64 x 64 WMMA tile (4 warps x 2 x 2 fragments, BK = 32). The
//              accumulator element -> (row, col) mapping of WMMA is opaque,
//              so a column-dependent epilogue (bias) goes through shared
//              memory: store_matrix_sync -> Cs[64][68], then each thread
//              handles 8 consecutive columns: + bias, act, + residual, fp16,
//              one 16-byte store. (With mma.sync the layout is known and the
//              epilogue can run directly on registers — see mma-ptx.)
// Advantages : the fp32 C never touches DRAM; output is written once in fp16.
// Disadvantages: our own GEMM main loop is slower than cuBLAS; production
//              code uses CUTLASS / cuBLASLt epilogues to get both.

template <int ACT>
__global__ void __launch_bounds__(128)
g_wmma_fused(const __half* __restrict__ X, const __half* __restrict__ W, const __half* __restrict__ bias,
             const __half* __restrict__ R, __half* __restrict__ Y)
{
    __shared__ __align__(128) __half As[TILE][LDA];
    __shared__ __align__(128) __half Bs[BK][LDB];
    __shared__ __align__(128) float Cs[TILE][LDC];
    const int tid = threadIdx.x, warp = tid / 32, wy = warp / 2, wx = warp % 2;
    const int row0 = blockIdx.y * TILE, col0 = blockIdx.x * TILE;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[2][2];
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) wmma::fill_fragment(c[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int v = tid + q * 128;
            const int ar = v / (BK / 8), ac = (v % (BK / 8)) * 8;
            *reinterpret_cast<uint4*>(&As[ar][ac]) = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(row0 + ar) * K + k0 + ac);
            const int br = v / (TILE / 8), bc = (v % (TILE / 8)) * 8;
            *reinterpret_cast<uint4*>(&Bs[br][bc]) = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(k0 + br) * N + col0 + bc);
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], &As[wy * 32 + i * 16][kk], LDA);
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &Bs[kk][wx * 32 + j * 16], LDB);
            for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j)
        wmma::store_matrix_sync(&Cs[wy * 32 + i * 16][wx * 32 + j * 16], c[i][j], LDC, wmma::mem_row_major);
    __syncthreads();
    // epilogue: 64 rows x 8 groups of 8 columns = 512 groups, 4 per thread
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int g = tid + q * 128, r = g / 8, c8 = (g % 8) * 8;
        const size_t gi = static_cast<size_t>(row0 + r) * N + col0 + c8;
        const uint4 bv = *reinterpret_cast<const uint4*>(bias + col0 + c8);
        const uint4 rv = *reinterpret_cast<const uint4*>(R + gi);
        const __half* b = reinterpret_cast<const __half*>(&bv);
        const __half* rr = reinterpret_cast<const __half*>(&rv);
        __align__(16) __half out[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) out[e] = __float2half(act<ACT>(Cs[r][c8 + e] + __half2float(b[e])) + __half2float(rr[e]));
        *reinterpret_cast<uint4*>(Y + gi) = *reinterpret_cast<const uint4*>(out);
    }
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
    std::printf("GPU: %s (sm_%d%d). Y = act(X W + bias) + residual, M = N = %d, K = %d, fp16 output.\n\n", prop.name, prop.major, prop.minor, M, K);
    uint32_t s = 33u;
    auto u = [&]() { s = s * 1664525u + 1013904223u; return static_cast<float>((s >> 8) / 16777216.0 * 2.0 - 1.0); };
    std::vector<__half> hX(static_cast<size_t>(M) * K), hW(static_cast<size_t>(K) * N), hb(N), hR(MN);
    const float ws = 1.7f / std::sqrt(static_cast<float>(K));
    for (auto& x : hX) x = __float2half(u());
    for (auto& x : hW) x = __float2half(ws * u());
    for (auto& x : hb) x = __float2half(0.5f * u());
    for (auto& x : hR) x = __float2half(u());
    __half *d_X, *d_W, *d_b, *d_R, *d_Y, *d_Ch;
    float* d_C;
    CUDA_CHECK(cudaMalloc(&d_X, hX.size() * 2)); CUDA_CHECK(cudaMalloc(&d_W, hW.size() * 2)); CUDA_CHECK(cudaMalloc(&d_b, N * 2));
    CUDA_CHECK(cudaMalloc(&d_R, MN * 2)); CUDA_CHECK(cudaMalloc(&d_Y, MN * 2)); CUDA_CHECK(cudaMalloc(&d_Ch, MN * 2)); CUDA_CHECK(cudaMalloc(&d_C, MN * 4));
    CUDA_CHECK(cudaMemcpy(d_X, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_W, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, hb.data(), N * 2, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_R, hR.data(), MN * 2, cudaMemcpyHostToDevice));
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float one = 1.0f, zero = 0.0f;

    // ---- cuBLASLt setup: D (col-major N x M) = W (N x K) * X (K x M), epilogue GELU(+bias per row of D = per feature)
    cublasLtHandle_t lt;
    CUBLAS_CHECK(cublasLtCreate(&lt));
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t lW, lX, lD;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_GELU_BIAS;
    const void* bias_ptr = d_b;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lW, CUDA_R_16F, N, K, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lX, CUDA_R_16F, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lD, CUDA_R_16F, N, M, N));
    const size_t ws_bytes = 32u << 20;
    void* d_ws;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
    auto lt_matmul = [&]() { return cublasLtMatmul(lt, op, &one, d_W, lW, d_X, lX, &zero, d_Y, lD, d_Y, lD, nullptr, d_ws, ws_bytes, 0); };
    const cublasStatus_t lt_probe = lt_matmul();
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool lt_ok = lt_probe == CUBLAS_STATUS_SUCCESS;

    const int EB = 256;
    const int g1 = static_cast<int>((MN + EB - 1) / EB), g4 = static_cast<int>((MN / 4 + EB - 1) / EB), g8 = static_cast<int>((MN / 8 + EB - 1) / EB);
    auto gemm_f32 = [&]() { CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, d_W, CUDA_R_16F, N, d_X, CUDA_R_16F, K,
                                                      &zero, d_C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)); };
    auto gemm_f16 = [&]() { CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, d_W, CUDA_R_16F, N, d_X, CUDA_R_16F, K,
                                                      &zero, d_Ch, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)); };
    const dim3 tgrid(N / TILE, M / TILE);
    struct S { const char* name; bool enabled; int act; std::function<void()> run; };
    const std::vector<S> st = {
        {"1. cuBLAS fp32 C + 4 element-wise kernels", true,  GELU, [&]() { gemm_f32(); k_bias<<<g1, EB>>>(d_C, d_b); k_gelu<<<g1, EB>>>(d_C);
                                                                           k_residual<<<g1, EB>>>(d_C, d_R); k_cast<<<g1, EB>>>(d_C, d_Y); }},
        {"2. cuBLAS fp32 C + 1 fused kernel",         true,  GELU, [&]() { gemm_f32(); k_fused_f32<<<g4, EB>>>(d_C, d_b, d_R, d_Y); }},
        {"3. cuBLAS fp16 C + 1 fused half kernel",    true,  GELU, [&]() { gemm_f16(); k_fused_f16<<<g8, EB>>>(d_Ch, d_b, d_R, d_Y); }},
        {"4. cuBLASLt BIAS+GELU epilogue + residual", lt_ok, GELU, [&]() { CUBLAS_CHECK(lt_matmul()); k_add_residual_f16<<<g8, EB>>>(d_Y, d_R); }},
        {"5. WMMA GEMM + fully fused epilogue (GELU)", true, GELU, [&]() { g_wmma_fused<GELU><<<tgrid, 128>>>(d_X, d_W, d_b, d_R, d_Y); }},
        {"6. WMMA GEMM + fully fused epilogue (ReLU)", true, RELU, [&]() { g_wmma_fused<RELU><<<tgrid, 128>>>(d_X, d_W, d_b, d_R, d_Y); }},
    };
    // sampled double references (GELU and ReLU)
    std::vector<std::pair<int, int>> samples(2048);
    std::vector<double> ref_g(samples.size()), ref_r(samples.size());
    for (size_t t = 0; t < samples.size(); ++t) {
        s = s * 1664525u + 1013904223u; const int m = (s >> 8) % M; s = s * 1664525u + 1013904223u; const int n = (s >> 8) % N;
        samples[t] = {m, n};
        double acc = __half2float(hb[n]);
        for (int k = 0; k < K; ++k) acc += static_cast<double>(__half2float(hX[static_cast<size_t>(m) * K + k])) * __half2float(hW[static_cast<size_t>(k) * N + n]);
        const double res = __half2float(hR[static_cast<size_t>(m) * N + n]);
        ref_g[t] = 0.5 * acc * (1.0 + std::tanh(0.7978845608 * (acc + 0.044715 * acc * acc * acc))) + res;
        ref_r[t] = std::max(acc, 0.0) + res;
    }
    bool all_ok = true;
    std::vector<__half> got(MN);
    const double traffic_min = (static_cast<double>(M) * K + static_cast<double>(K) * N + 2.0 * MN) * 2.0;   // X, W, residual, Y once
    std::printf("  %-44s %10s %10s %12s %6s\n", "Strategy", "ms", "TFLOP/s", "max err", "ok");
    std::printf("  %s\n", std::string(88, '-').c_str());
    for (const S& x : st) {
        if (!x.enabled) { std::printf("  %-44s %10s\n", x.name, "skipped"); continue; }
        CUDA_CHECK(cudaMemset(d_Y, 0, MN * 2));
        x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_Y, MN * 2, cudaMemcpyDeviceToHost));
        double err = 0;
        for (size_t t = 0; t < samples.size(); ++t) {
            const double ref = x.act == GELU ? ref_g[t] : ref_r[t];
            err = std::max(err, std::fabs(__half2float(got[static_cast<size_t>(samples[t].first) * N + samples[t].second]) - ref) / (1.0 + std::fabs(ref)));
        }
        const bool ok = err < 1e-2;                       // fp16 output (and fp16 C in strategies 3/4)
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        std::printf("  %-44s %10.3f %10.2f %12.2e %6s\n", x.name, ms, 2.0 * M * N * K / (ms * 1e-3) / 1e12, err, ok ? "yes" : "NO");
    }
    if (!lt_ok) std::printf("  (cuBLASLt GELU_BIAS returned status %d here: skipped)\n", static_cast<int>(lt_probe));
    std::printf("\n  Minimum DRAM traffic (X, W, residual read + Y written once): %.0f MB; every extra fp32 pass over C adds %.0f MB.\n",
                traffic_min / 1e6, 2.0 * MN * 4 / 1e6);
    std::printf("6. Fused epilogue verified for GELU and ReLU. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lW)); CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lX)); CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(lD));
    CUBLAS_CHECK(cublasLtMatmulDescDestroy(op)); CUBLAS_CHECK(cublasLtDestroy(lt));
    CUBLAS_CHECK(cublasDestroy(handle));
    for (void* p : {static_cast<void*>(d_X), static_cast<void*>(d_W), static_cast<void*>(d_b), static_cast<void*>(d_R), static_cast<void*>(d_Y),
                    static_cast<void*>(d_Ch), static_cast<void*>(d_C), d_ws}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — GEMM EPILOGUE FUSION
// ============================================================================
//
//  #  | Strategy                         | Extra passes over M x N   | GEMM engine | Use when
//  ---+----------------------------------+---------------------------+-------------+---------------------------
//  1  | GEMM + 4 kernels                 | 4 (fp32 read + write)     | cuBLAS      | never (baseline)
//  2  | GEMM + 1 fused kernel            | 1 (fp32)                  | cuBLAS      | quick win, any library GEMM
//  3  | fp16 C + 1 fused half kernel     | 1 (fp16, half the bytes)  | cuBLAS      | fp16 intermediate acceptable
//  4  | cuBLASLt bias+GELU epilogue      | 1 (residual only)         | cuBLASLt    | DEFAULT with NVIDIA libraries
//  5  | custom WMMA + full epilogue      | 0                         | own kernel  | when the epilogue is custom (CUTLASS EVT)
//  6  | same with ReLU                   | 0                         | own kernel  | shows activations are free when fused
//
//  THE LESSONS:
//    1. The GEMM is compute-bound; every separate epilogue pass is pure memory traffic.
//    2. Fuse at least the element-wise chain into one kernel; better, into the GEMM.
//    3. cuBLASLt epilogues (BIAS, GELU, RELU, ...) and CUTLASS epilogue visitors do this in libraries.
// ============================================================================
