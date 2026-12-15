// ============================================================================
//  INT8 QUANTIZED GEMM (W8A8) — OPTIMIZATION STRATEGIES
// ============================================================================
//  LLM inference often quantizes activations A[M x K] per row (token) and
//  weights W[N x K] per output channel to int8:
//      A ~= sa[m] * qA[m][k],   W ~= sw[n] * qW[n][k]
//      Y[m][n] = sum_k A W  ~=  sa[m] * sw[n] * sum_k qA[m][k] * qW[n][k]
//  The sum is an exact int32 GEMM (int8 x int8 -> int32), followed by a
//  dequant epilogue (int32 -> float, times the two scales). int8 tensor
//  cores give 2x the fp16 throughput and the weights take half the memory.
//  W is stored like a linear layer, [N][K] (K contiguous): the "TN" layout
//  int8 GEMM libraries prefer. M = N = K = 4096.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo tc_int8_gemm_optimized.cu -o tc_int8 -lcublas
//  Run:     ./tc_int8
//
//  Strategy list:
//   BASIC
//     1. Naive: one thread per output, int8 loads, int32 multiply-add
//     2. __dp4a tiled (sm_61+): 4 int8 MACs per instruction on CUDA cores, 4 x 4 outputs per thread
//   ADVANCED
//     3. int8 WMMA tiled (sm_72+) -> int32 C, then a separate dequant kernel
//     4. int8 WMMA tiled with FUSED dequant epilogue (fragments -> smem -> scales -> float Y)
//     5. cuBLAS cublasGemmEx int8 TN (CUBLAS_COMPUTE_32I) + dequant kernel
//   COMBINED
//     6. Exactness of every int32 path on sampled outputs + quantization error vs the fp32 GEMM
// ============================================================================

#include <cuda_runtime.h>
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
// STRATEGY 1: NAIVE
// ============================================================
// Definition : thread (m, n) loops over k with byte loads.
// Advantages : obviously correct.
// Disadvantages: byte loads, no reuse, 1 MAC per instruction.

__global__ void g_naive(const int8_t* __restrict__ qA, const int8_t* __restrict__ qW, int* __restrict__ C)
{
    const int n = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    int acc = 0;
    for (int k = 0; k < K; ++k) acc += static_cast<int>(qA[static_cast<size_t>(m) * K + k]) * qW[static_cast<size_t>(n) * K + k];
    C[static_cast<size_t>(m) * N + n] = acc;
}


// ============================================================
// STRATEGY 2: __dp4a TILED (CUDA cores)
// ============================================================
// Definition : __dp4a(a, b, c) = c + dot of the 4 signed bytes of a and b.
//              Tile 64 x 64 outputs, 16 x 16 threads, each 4 x 4 outputs at
//              rows ty + 16 i, cols tx + 16 j (strided -> no bank conflicts
//              with the +1 padded rows). K step 64 bytes = 16 ints.
// Advantages : 4x the MACs per instruction of strategy 1, runs on sm_61+.
// Disadvantages: still CUDA cores: far below int8 tensor cores.

constexpr int DT = 64, DK = 16;          // tile, ints per k-step

__global__ void __launch_bounds__(256)
g_dp4a(const int8_t* __restrict__ qA, const int8_t* __restrict__ qW, int* __restrict__ C)
{
    __shared__ int As[DT][DK + 1];
    __shared__ int Ws[DT][DK + 1];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    const int row0 = blockIdx.y * DT, col0 = blockIdx.x * DT;
    const int* A4 = reinterpret_cast<const int*>(qA);
    const int* W4 = reinterpret_cast<const int*>(qW);
    int acc[4][4] = {};
    for (int k0 = 0; k0 < K / 4; k0 += DK) {
        const int r = tid / 4, c = (tid % 4) * 4;          // 64 rows x 16 ints = 256 x int4
        const int4 va = *reinterpret_cast<const int4*>(A4 + static_cast<size_t>(row0 + r) * (K / 4) + k0 + c);
        const int4 vw = *reinterpret_cast<const int4*>(W4 + static_cast<size_t>(col0 + r) * (K / 4) + k0 + c);
        As[r][c] = va.x; As[r][c + 1] = va.y; As[r][c + 2] = va.z; As[r][c + 3] = va.w;
        Ws[r][c] = vw.x; Ws[r][c + 1] = vw.y; Ws[r][c + 2] = vw.z; Ws[r][c + 3] = vw.w;
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < DK; ++kk) {
            int a[4], w[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { a[i] = As[ty + 16 * i][kk]; w[i] = Ws[tx + 16 * i][kk]; }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __dp4a(a[i], w[j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) C[static_cast<size_t>(row0 + ty + 16 * i) * N + col0 + tx + 16 * j] = acc[i][j];
}


// ============================================================
// STRATEGIES 3 + 4: int8 WMMA (sm_72+)
// ============================================================
// Definition : fragment<matrix_a, 16,16,16, signed char, row_major> times
//              fragment<matrix_b, ..., col_major> (= W[n][k] directly) into
//              int accumulators. 128 threads, block 64 x 64, BK = 64 bytes,
//              warp 32 x 32 = 2 x 2 fragments.
// Layout trick: WMMA needs 256-bit aligned fragment pointers, but for int8
//              one k-step of 16 is only 16 bytes. So shared memory is stored
//              as [k-chunk][row][16 + 16 pad]: every fragment starts on a
//              32-byte boundary, ldm = 32.
// FUSED      : the int accumulators go to a per-warp smem tile (store_matrix_sync),
//              each lane then handles one column: y = acc * sa[m] * sw[n],
//              written as coalesced floats. No int32 C round trip.

constexpr int TB = 64, TK = 64, KC = TK / 16, LDS = 32;

template <bool FUSED>
__global__ void __launch_bounds__(128)
g_wmma_int8(const int8_t* __restrict__ qA, const int8_t* __restrict__ qW, int* __restrict__ C,
            const float* __restrict__ sa, const float* __restrict__ sw, float* __restrict__ Y)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 720
    __shared__ __align__(128) signed char As[KC][TB][LDS];
    __shared__ __align__(128) signed char Ws[KC][TB][LDS];
    __shared__ __align__(128) int Cs[4][32][36];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, wy = warp / 2, wx = warp % 2;
    const int row0 = blockIdx.y * TB, col0 = blockIdx.x * TB;
    wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc[2][2];
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0);
    for (int k0 = 0; k0 < K; k0 += TK) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {                       // 64 rows x 4 chunks = 256 x 16 B per operand
            const int v = tid + q * 128, r = v / KC, kc = v % KC;
            *reinterpret_cast<uint4*>(&As[kc][r][0]) = *reinterpret_cast<const uint4*>(qA + static_cast<size_t>(row0 + r) * K + k0 + kc * 16);
            *reinterpret_cast<uint4*>(&Ws[kc][r][0]) = *reinterpret_cast<const uint4*>(qW + static_cast<size_t>(col0 + r) * K + k0 + kc * 16);
        }
        __syncthreads();
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> b[2];
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], &As[kc][wy * 32 + i * 16][0], LDS);
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &Ws[kc][wx * 32 + j * 16][0], LDS);
            for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    if (!FUSED) {
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(C + static_cast<size_t>(row0 + wy * 32 + i * 16) * N + col0 + wx * 32 + j * 16, acc[i][j], N, wmma::mem_row_major);
        return;
    }
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j)
        wmma::store_matrix_sync(&Cs[warp][i * 16][j * 16], acc[i][j], 36, wmma::mem_row_major);
    __syncwarp();
    const int n = col0 + wx * 32 + lane;
    const float swn = sw[n];
    for (int r = 0; r < 32; ++r) {
        const int m = row0 + wy * 32 + r;
        Y[static_cast<size_t>(m) * N + n] = static_cast<float>(Cs[warp][r][lane]) * sa[m] * swn;
    }
#endif
}

// Separate dequant (strategies 3 and 5): one more read of C (int32) and write of Y
__global__ void g_dequant(const int* __restrict__ C, const float* __restrict__ sa, const float* __restrict__ sw, float* __restrict__ Y)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(M) * N) return;
    Y[i] = static_cast<float>(C[i]) * sa[i / N] * sw[i % N];
}


// ============================================================
// HOST
// ============================================================

template <typename Launcher>
static float benchmark(Launcher launch, int reps)
{
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
    launch(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < reps; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop)); CUDA_CHECK(cudaEventSynchronize(stop)); CUDA_CHECK(cudaGetLastError());
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    return ms / reps;
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    const int sm = prop.major * 10 + prop.minor;
    if (sm < 61) { std::printf("__dp4a needs sm_61+.\n"); return EXIT_SUCCESS; }
    std::printf("GPU: %s (sm_%d). W8A8 GEMM %d x %d x %d, per-token x per-channel scales.\n\n", prop.name, sm, M, N, K);

    // ---------------- quantize on the host ----------------
    std::vector<float> A(static_cast<size_t>(M) * K), W(static_cast<size_t>(N) * K), sa(M), sw(N);
    std::vector<int8_t> qA(A.size()), qW(W.size());
    uint32_t s = 9u;
    auto u = [&]() { s = s * 1664525u + 1013904223u; return static_cast<float>((s >> 8) / 16777216.0 * 2.0 - 1.0); };
    for (int m = 0; m < M; ++m) { const float g = 0.5f + 2.0f * std::fabs(u()); for (int k = 0; k < K; ++k) A[static_cast<size_t>(m) * K + k] = g * u(); }
    for (int n = 0; n < N; ++n) { const float g = 0.02f + 0.1f * std::fabs(u()); for (int k = 0; k < K; ++k) W[static_cast<size_t>(n) * K + k] = g * u(); }
    auto quant_rows = [](const std::vector<float>& X, int rows, std::vector<int8_t>& q, std::vector<float>& sc) {
        for (int r = 0; r < rows; ++r) {
            float mx = 0;
            for (int k = 0; k < K; ++k) mx = std::max(mx, std::fabs(X[static_cast<size_t>(r) * K + k]));
            sc[r] = mx > 0 ? mx / 127.0f : 1.0f;
            for (int k = 0; k < K; ++k) {
                const long v = std::lround(X[static_cast<size_t>(r) * K + k] / sc[r]);
                q[static_cast<size_t>(r) * K + k] = static_cast<int8_t>(std::max(-127L, std::min(127L, v)));
            }
        }
    };
    quant_rows(A, M, qA, sa);
    quant_rows(W, N, qW, sw);
    std::vector<std::pair<int, int>> samples(2048);
    std::vector<long long> iref(samples.size());
    std::vector<double> fref(samples.size());
    double rms = 0;
    for (size_t t = 0; t < samples.size(); ++t) {
        s = s * 1664525u + 1013904223u; const int m = (s >> 8) % M; s = s * 1664525u + 1013904223u; const int n = (s >> 8) % N;
        samples[t] = {m, n};
        long long ia = 0; double fa = 0;
        for (int k = 0; k < K; ++k) {
            ia += static_cast<long long>(qA[static_cast<size_t>(m) * K + k]) * qW[static_cast<size_t>(n) * K + k];
            fa += static_cast<double>(A[static_cast<size_t>(m) * K + k]) * W[static_cast<size_t>(n) * K + k];
        }
        iref[t] = ia; fref[t] = fa; rms += fa * fa;
    }
    rms = std::sqrt(rms / samples.size());

    int8_t *d_qA, *d_qW;
    int* d_C;
    float *d_sa, *d_sw, *d_Y;
    CUDA_CHECK(cudaMalloc(&d_qA, qA.size())); CUDA_CHECK(cudaMalloc(&d_qW, qW.size()));
    CUDA_CHECK(cudaMalloc(&d_C, static_cast<size_t>(M) * N * 4)); CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * N * 4));
    CUDA_CHECK(cudaMalloc(&d_sa, M * 4)); CUDA_CHECK(cudaMalloc(&d_sw, N * 4));
    CUDA_CHECK(cudaMemcpy(d_qA, qA.data(), qA.size(), cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_qW, qW.data(), qW.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sa, sa.data(), M * 4, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_sw, sw.data(), N * 4, cudaMemcpyHostToDevice));
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const int ione = 1, izero = 0;
    const size_t MN = static_cast<size_t>(M) * N;
    const int dq_blocks = static_cast<int>((MN + 255) / 256);
    // cuBLAS probe: int8 GEMM may be unsupported on some GPU / layout combinations
    const cublasStatus_t probe = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &ione, d_qW, CUDA_R_8I, K,
                                              d_qA, CUDA_R_8I, K, &izero, d_C, CUDA_R_32I, N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool cublas_ok = probe == CUBLAS_STATUS_SUCCESS;

    struct S { const char* name; bool enabled; bool fused; int reps; std::function<void()> run; };
    const std::vector<S> st = {
        {"1. Naive (thread per output)",             true,      false, 2,  [&]() { g_naive<<<dim3(N / 16, M / 16), dim3(16, 16)>>>(d_qA, d_qW, d_C);
                                                                                 g_dequant<<<dq_blocks, 256>>>(d_C, d_sa, d_sw, d_Y); }},
        {"2. __dp4a tiled 64x64 + dequant",          true,      false, 10, [&]() { g_dp4a<<<dim3(N / DT, M / DT), dim3(16, 16)>>>(d_qA, d_qW, d_C);
                                                                                 g_dequant<<<dq_blocks, 256>>>(d_C, d_sa, d_sw, d_Y); }},
        {"3. int8 WMMA + separate dequant",          sm >= 72,  false, 10, [&]() { g_wmma_int8<false><<<dim3(N / TB, M / TB), 128>>>(d_qA, d_qW, d_C, d_sa, d_sw, d_Y);
                                                                                 g_dequant<<<dq_blocks, 256>>>(d_C, d_sa, d_sw, d_Y); }},
        {"4. int8 WMMA + FUSED dequant epilogue",    sm >= 72,  true,  10, [&]() { g_wmma_int8<true><<<dim3(N / TB, M / TB), 128>>>(d_qA, d_qW, d_C, d_sa, d_sw, d_Y); }},
        {"5. cuBLAS GemmEx int8 TN + dequant",       cublas_ok, false, 10, [&]() { CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &ione, d_qW, CUDA_R_8I, K,
                                                                                                         d_qA, CUDA_R_8I, K, &izero, d_C, CUDA_R_32I, N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
                                                                                 g_dequant<<<dq_blocks, 256>>>(d_C, d_sa, d_sw, d_Y); }},
    };
    bool all_ok = true;
    std::vector<int> gotC(MN);
    std::vector<float> gotY(MN);
    std::printf("  %-42s %10s %10s %10s %14s %8s\n", "Strategy", "ms", "TOPS", "int32 ok", "quant err/rms", "ok");
    std::printf("  %s\n", std::string(100, '-').c_str());
    for (const S& x : st) {
        if (!x.enabled) { std::printf("  %-42s %10s\n", x.name, "skipped"); continue; }
        CUDA_CHECK(cudaMemset(d_C, 0, MN * 4)); CUDA_CHECK(cudaMemset(d_Y, 0, MN * 4));
        x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(gotY.data(), d_Y, MN * 4, cudaMemcpyDeviceToHost));
        bool int_ok = true;
        if (!x.fused) {
            CUDA_CHECK(cudaMemcpy(gotC.data(), d_C, MN * 4, cudaMemcpyDeviceToHost));
            for (size_t t = 0; t < samples.size(); ++t) int_ok = int_ok && gotC[static_cast<size_t>(samples[t].first) * N + samples[t].second] == iref[t];
        }
        double qerr = 0, deq_err = 0;
        for (size_t t = 0; t < samples.size(); ++t) {
            const int m = samples[t].first, n = samples[t].second;
            const double y = gotY[static_cast<size_t>(m) * N + n];
            qerr = std::max(qerr, std::fabs(y - fref[t]) / rms);
            const double expect = static_cast<double>(iref[t]) * sa[m] * sw[n];
            deq_err = std::max(deq_err, std::fabs(y - expect) / (1e-6 + std::fabs(expect) + rms * 1e-3));
        }
        const bool ok = int_ok && deq_err < 1e-4 && qerr < 0.05;
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run, x.reps);
        std::printf("  %-42s %10.3f %10.2f %10s %14.2e %8s\n", x.name, ms, 2.0 * M * N * K / (ms * 1e-3) / 1e12,
                    x.fused ? "(fused)" : (int_ok ? "exact" : "WRONG"), qerr, ok ? "yes" : "NO");
    }
    if (!cublas_ok) std::printf("  (cuBLAS int8 returned status %d on this GPU/layout: skipped)\n", static_cast<int>(probe));
    std::printf("\n6. int32 results compared exactly; 'quant err/rms' = max |Y_int8 - Y_fp32| / rms(Y_fp32) (W8A8 rounding). %s\n",
                all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUBLAS_CHECK(cublasDestroy(handle));
    for (void* p : {static_cast<void*>(d_qA), static_cast<void*>(d_qW), static_cast<void*>(d_C), static_cast<void*>(d_Y),
                    static_cast<void*>(d_sa), static_cast<void*>(d_sw)}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — INT8 GEMM
// ============================================================================
//
//  #  | Strategy                 | Unit            | Epilogue                 | Arch    | Use when
//  ---+--------------------------+-----------------+--------------------------+---------+---------------------------
//  1  | naive                    | CUDA core, 1 MAC| separate                 | any     | reference only
//  2  | __dp4a tiled             | CUDA core, 4 MAC| separate                 | sm_61+  | no int8 tensor cores (Pascal)
//  3  | int8 WMMA                | tensor core     | separate (extra C pass)  | sm_72+  | int32 output needed
//  4  | int8 WMMA + fused dequant| tensor core     | in-kernel, float out     | sm_72+  | DEFAULT custom W8A8 kernel
//  5  | cuBLAS int8 TN           | tensor core     | separate                 | sm_72+  | production (or cuBLASLt with fused scales)
//
//  THE LESSONS:
//    1. Quantized GEMM = exact int32 GEMM + float epilogue with per-row x per-column scales.
//    2. Store weights [N][K] (TN): int8 libraries and col_major WMMA fragments want K contiguous.
//    3. WMMA needs 32-byte aligned fragment pointers: lay int8 tiles out in 16-byte k-chunks.
//    4. Fuse the dequant: the int32 C round trip costs 8 bytes per output.
// ============================================================================
