// ============================================================================
//  BATCHED AND GROUPED GEMM — OPTIMIZATION STRATEGIES
// ============================================================================
//  Many small GEMMs instead of one big one:
//   - BATCHED (uniform): same shape, e.g. per-head attention products.
//       64 GEMMs of 256 x 256 x 256 (fp16 in, fp32 out).
//   - GROUPED (variable): Mixture-of-Experts layer. Tokens are sorted by
//       expert; expert e multiplies its M_e tokens [M_e x K] by its weight
//       W_e [K x N]. M_e varies a lot (16 experts, 8,192 tokens, K = N = 1024).
//  One launch per GEMM leaves the GPU idle between small launches and
//  under-filled during them. Batched/grouped APIs and kernels fix that.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo tc_batched_grouped_gemm_optimized.cu -o tc_grouped -lcublas
//  Run:     ./tc_grouped
//
//  Strategy list:
//   BASIC (uniform batch)
//     1. Loop of cublasGemmEx, one call per GEMM
//     2. cublasGemmStridedBatchedEx (one call, fixed strides)
//   ADVANCED
//     3. cublasGemmBatchedEx (one call, pointer arrays: matrices anywhere in memory)
//     4. MoE grouped: loop of cublasGemmEx per expert (variable M)
//     5. MoE grouped: ONE custom WMMA kernel, block -> (expert, tile) via a tile prefix table
//   COMBINED
//     6. MoE padded: pad every expert to max M, strided batched GEMM, gather back (wasted FLOPs)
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

// uniform batch
constexpr int BATCH = 64, BMS = 256;                  // M = N = K = 256 per GEMM
// MoE
constexpr int E = 16, T = 8192, HK = 1024, HN = 1024;
constexpr int TILE = 64, BK = 32, LDA = BK + 8, LDB = TILE + 8, LDC = TILE + 4;


// ============================================================
// STRATEGY 5: GROUPED WMMA KERNEL
// ============================================================
// Definition : tiles_e = ceil(M_e / 64) * (N / 64); tile_start = exclusive
//              prefix of tiles_e (E + 1 entries). Block b finds its expert
//              with a scan of tile_start in shared memory, then runs a normal
//              64 x 64 WMMA tile on that expert's rows (zero-filled beyond
//              M_e) and stores through shared memory with a row guard.
// Advantages : one launch for all experts; every block does real work; the
//              small experts no longer leave the GPU idle.
// Disadvantages: the last tile of each expert is partly empty (< 64 rows).

__global__ void __launch_bounds__(128)
g_grouped(const __half* __restrict__ X, const __half* __restrict__ Wall, float* __restrict__ Y,
          const int* __restrict__ row_off, const int* __restrict__ tile_start)
{
    __shared__ int ts[E + 1];
    __shared__ __align__(128) __half As[TILE][LDA];
    __shared__ __align__(128) __half Bs[BK][LDB];
    __shared__ __align__(128) float Cs[TILE][LDC];
    const int tid = threadIdx.x, warp = tid / 32, wy = warp / 2, wx = warp % 2;
    if (tid <= E) ts[tid] = tile_start[tid];
    __syncthreads();
    int e = 0;
    while (e + 1 < E && ts[e + 1] <= static_cast<int>(blockIdx.x)) ++e;   // E is small: linear scan
    const int local = blockIdx.x - ts[e], ntn = HN / TILE;
    const int mt = local / ntn, nt = local % ntn;
    const int r_begin = row_off[e], Me = row_off[e + 1] - r_begin;
    const int m0 = mt * TILE, col0 = nt * TILE;
    const __half* W = Wall + static_cast<size_t>(e) * HK * HN;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[2][2];
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) wmma::fill_fragment(c[i][j], 0.0f);
    for (int k0 = 0; k0 < HK; k0 += BK) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int v = tid + q * 128;
            const int ar = v / (BK / 8), ac = (v % (BK / 8)) * 8;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (m0 + ar < Me) val = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(r_begin + m0 + ar) * HK + k0 + ac);
            *reinterpret_cast<uint4*>(&As[ar][ac]) = val;
            const int br = v / (TILE / 8), bc = (v % (TILE / 8)) * 8;
            *reinterpret_cast<uint4*>(&Bs[br][bc]) = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(k0 + br) * HN + col0 + bc);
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
    for (int idx = tid; idx < TILE * TILE; idx += 128) {
        const int r = idx / TILE, cc = idx % TILE;
        if (m0 + r < Me) Y[static_cast<size_t>(r_begin + m0 + r) * HN + col0 + cc] = Cs[r][cc];
    }
}

// Strategy 6 helpers: scatter tokens into [E][Mmax][K] (zero padded), gather results back
__global__ void g_pad_scatter(const __half* __restrict__ X, __half* __restrict__ Xp, const int* __restrict__ row_off, int Mmax)
{
    const int e = blockIdx.y, r = blockIdx.x;                // one block per padded row
    const int Me = row_off[e + 1] - row_off[e];
    uint4* dst = reinterpret_cast<uint4*>(Xp + (static_cast<size_t>(e) * Mmax + r) * HK);
    const uint4* src = reinterpret_cast<const uint4*>(X + static_cast<size_t>(row_off[e] + r) * HK);
    for (int i = threadIdx.x; i < HK / 8; i += blockDim.x) dst[i] = r < Me ? src[i] : make_uint4(0, 0, 0, 0);
}
__global__ void g_gather(const float* __restrict__ Yp, float* __restrict__ Y, const int* __restrict__ row_off, int Mmax)
{
    const int e = blockIdx.y, r = blockIdx.x;
    if (r >= row_off[e + 1] - row_off[e]) return;
    const float4* src = reinterpret_cast<const float4*>(Yp + (static_cast<size_t>(e) * Mmax + r) * HN);
    float4* dst = reinterpret_cast<float4*>(Y + static_cast<size_t>(row_off[e] + r) * HN);
    for (int i = threadIdx.x; i < HN / 4; i += blockDim.x) dst[i] = src[i];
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
    uint32_t s = 21u;
    auto u = [&]() { s = s * 1664525u + 1013904223u; return static_cast<float>((s >> 8) / 16777216.0 * 2.0 - 1.0); };
    auto fill = [&](std::vector<__half>& v) { for (auto& x : v) x = __float2half(u()); };
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float one = 1.0f, zero = 0.0f;
    bool all_ok = true;

    // ======================= uniform batch =======================
    const size_t per = static_cast<size_t>(BMS) * BMS;
    std::vector<__half> hA(per * BATCH), hB(per * BATCH);
    fill(hA); fill(hB);
    __half *d_A, *d_B;
    float* d_C;
    CUDA_CHECK(cudaMalloc(&d_A, hA.size() * 2)); CUDA_CHECK(cudaMalloc(&d_B, hB.size() * 2)); CUDA_CHECK(cudaMalloc(&d_C, per * BATCH * 4));
    CUDA_CHECK(cudaMemcpy(d_A, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_B, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
    // pointer arrays (strategy 3): here they point into the same buffers, but could point anywhere
    std::vector<const void*> pA(BATCH), pB(BATCH);
    std::vector<void*> pC(BATCH);
    for (int b = 0; b < BATCH; ++b) { pA[b] = d_A + b * per; pB[b] = d_B + b * per; pC[b] = d_C + b * per; }
    const void **d_pA, **d_pB;
    void** d_pC;
    CUDA_CHECK(cudaMalloc(&d_pA, BATCH * sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_pB, BATCH * sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_pC, BATCH * sizeof(void*)));
    CUDA_CHECK(cudaMemcpy(d_pA, pA.data(), BATCH * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pB, pB.data(), BATCH * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pC, pC.data(), BATCH * sizeof(void*), cudaMemcpyHostToDevice));
    const long long strd = static_cast<long long>(per);

    std::printf("GPU: %s (sm_%d%d)\n\nPART A — uniform batch: %d GEMMs of %d^3 (fp16 in, fp32 out)\n", prop.name, prop.major, prop.minor, BATCH, BMS);
    struct S { const char* name; std::function<void()> run; };
    const std::vector<S> uni = {
        {"1. Loop of cublasGemmEx (64 calls)", [&]() { for (int b = 0; b < BATCH; ++b)
                CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, BMS, BMS, BMS, &one, d_B + b * per, CUDA_R_16F, BMS,
                                          d_A + b * per, CUDA_R_16F, BMS, &zero, d_C + b * per, CUDA_R_32F, BMS, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)); }},
        {"2. cublasGemmStridedBatchedEx",       [&]() { CUBLAS_CHECK(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, BMS, BMS, BMS, &one,
                d_B, CUDA_R_16F, BMS, strd, d_A, CUDA_R_16F, BMS, strd, &zero, d_C, CUDA_R_32F, BMS, strd, BATCH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)); }},
        {"3. cublasGemmBatchedEx (pointers)",   [&]() { CUBLAS_CHECK(cublasGemmBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, BMS, BMS, BMS, &one,
                d_pB, CUDA_R_16F, BMS, d_pA, CUDA_R_16F, BMS, &zero, d_pC, CUDA_R_32F, BMS, BATCH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)); }},
    };
    std::vector<float> gotU(per * BATCH);
    std::printf("  %-40s %10s %10s %12s %6s\n", "Strategy", "ms", "TFLOP/s", "max rel err", "ok");
    std::printf("  %s\n", std::string(84, '-').c_str());
    for (const S& x : uni) {
        CUDA_CHECK(cudaMemset(d_C, 0, per * BATCH * 4));
        x.run(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(gotU.data(), d_C, gotU.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0;
        for (int q = 0; q < 512; ++q) {
            const int b = q % BATCH, r = (q * 37) % BMS, c = (q * 101) % BMS;
            double ref = 0;
            for (int k = 0; k < BMS; ++k) ref += static_cast<double>(__half2float(hA[b * per + r * BMS + k])) * __half2float(hB[b * per + k * BMS + c]);
            err = std::max(err, std::fabs(gotU[b * per + r * BMS + c] - ref) / (1.0 + std::fabs(ref)));
        }
        const bool ok = err < 1e-3;
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        std::printf("  %-40s %10.3f %10.2f %12.2e %6s\n", x.name, ms, 2.0 * BATCH * BMS * BMS * BMS / (ms * 1e-3) / 1e12, err, ok ? "yes" : "NO");
    }

    // ======================= MoE grouped =======================
    std::vector<int> counts(E), row_off(E + 1, 0);
    {
        std::vector<double> w(E);
        double sum = 0;
        for (int e = 0; e < E; ++e) { const double v = std::fabs(u()); w[e] = v * v * v + 0.01; sum += w[e]; }
        int used = 0;
        for (int e = 0; e < E - 1; ++e) { counts[e] = static_cast<int>(T * w[e] / sum); used += counts[e]; }
        counts[E - 1] = T - used;
        for (int e = 0; e < E; ++e) row_off[e + 1] = row_off[e] + counts[e];
    }
    const int Mmax = (*std::max_element(counts.begin(), counts.end()) + 15) / 16 * 16;
    std::vector<int> tile_start(E + 1, 0);
    for (int e = 0; e < E; ++e) tile_start[e + 1] = tile_start[e] + (counts[e] + TILE - 1) / TILE * (HN / TILE);
    std::vector<__half> hX(static_cast<size_t>(T) * HK), hW(static_cast<size_t>(E) * HK * HN);
    fill(hX); fill(hW);
    __half *d_X, *d_W, *d_Xp;
    float *d_Y, *d_Yp;
    int *d_off, *d_ts;
    CUDA_CHECK(cudaMalloc(&d_X, hX.size() * 2)); CUDA_CHECK(cudaMalloc(&d_W, hW.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(T) * HN * 4));
    CUDA_CHECK(cudaMalloc(&d_Xp, static_cast<size_t>(E) * Mmax * HK * 2)); CUDA_CHECK(cudaMalloc(&d_Yp, static_cast<size_t>(E) * Mmax * HN * 4));
    CUDA_CHECK(cudaMalloc(&d_off, (E + 1) * 4)); CUDA_CHECK(cudaMalloc(&d_ts, (E + 1) * 4));
    CUDA_CHECK(cudaMemcpy(d_X, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_W, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_off, row_off.data(), (E + 1) * 4, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_ts, tile_start.data(), (E + 1) * 4, cudaMemcpyHostToDevice));

    std::printf("\nPART B — MoE grouped GEMM: %d experts, %d tokens, K = N = %d. Tokens per expert:", E, T, HK);
    for (int e = 0; e < E; ++e) std::printf(" %d", counts[e]);
    std::printf("\n  (max %d -> padded batch does %.1f%% useful work)\n", Mmax, 100.0 * T / (static_cast<double>(E) * Mmax));
    const std::vector<S> grp = {
        {"4. Loop of cublasGemmEx per expert", [&]() { for (int e = 0; e < E; ++e) if (counts[e] > 0)
                CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, HN, counts[e], HK, &one, d_W + static_cast<size_t>(e) * HK * HN, CUDA_R_16F, HN,
                                          d_X + static_cast<size_t>(row_off[e]) * HK, CUDA_R_16F, HK, &zero, d_Y + static_cast<size_t>(row_off[e]) * HN, CUDA_R_32F, HN,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)); }},
        {"5. Grouped WMMA kernel (1 launch)",  [&]() { g_grouped<<<tile_start[E], 128>>>(d_X, d_W, d_Y, d_off, d_ts); }},
        {"6. Pad to max M + strided batched",  [&]() { g_pad_scatter<<<dim3(Mmax, E), 128>>>(d_X, d_Xp, d_off, Mmax);
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, HN, Mmax, HK, &one, d_W, CUDA_R_16F, HN, static_cast<long long>(HK) * HN,
                                                        d_Xp, CUDA_R_16F, HK, static_cast<long long>(Mmax) * HK, &zero, d_Yp, CUDA_R_32F, HN, static_cast<long long>(Mmax) * HN,
                                                        E, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                g_gather<<<dim3(Mmax, E), 128>>>(d_Yp, d_Y, d_off, Mmax); }},
    };
    std::vector<float> gotY(static_cast<size_t>(T) * HN);
    std::printf("  %-40s %10s %10s %12s %6s\n", "Strategy", "ms", "TFLOP/s*", "max rel err", "ok");
    std::printf("  %s\n", std::string(84, '-').c_str());
    for (const S& x : grp) {
        CUDA_CHECK(cudaMemset(d_Y, 0, gotY.size() * 4));
        x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(gotY.data(), d_Y, gotY.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0;
        for (int q = 0; q < 1024; ++q) {
            const int t = (q * 977) % T, c = (q * 131) % HN;
            const int e = static_cast<int>(std::upper_bound(row_off.begin(), row_off.end(), t) - row_off.begin()) - 1;
            double ref = 0;
            for (int k = 0; k < HK; ++k) ref += static_cast<double>(__half2float(hX[static_cast<size_t>(t) * HK + k])) * __half2float(hW[static_cast<size_t>(e) * HK * HN + static_cast<size_t>(k) * HN + c]);
            err = std::max(err, std::fabs(gotY[static_cast<size_t>(t) * HN + c] - ref) / (1.0 + std::fabs(ref)));
        }
        const bool ok = err < 1e-3;
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        std::printf("  %-40s %10.3f %10.2f %12.2e %6s\n", x.name, ms, 2.0 * T * HN * HK / (ms * 1e-3) / 1e12, err, ok ? "yes" : "NO");
    }
    std::printf("  * useful FLOPs only (padding not counted)\n\nAll strategies validated against a double reference. %s\n",
                all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUBLAS_CHECK(cublasDestroy(handle));
    for (void* p : {static_cast<void*>(d_A), static_cast<void*>(d_B), static_cast<void*>(d_C), static_cast<void*>(d_pA), static_cast<void*>(d_pB),
                    static_cast<void*>(d_pC), static_cast<void*>(d_X), static_cast<void*>(d_W), static_cast<void*>(d_Y), static_cast<void*>(d_Xp),
                    static_cast<void*>(d_Yp), static_cast<void*>(d_off), static_cast<void*>(d_ts)}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — BATCHED AND GROUPED GEMM
// ============================================================================
//
//  #  | Strategy                    | Launches | Shapes          | Waste               | Use when
//  ---+-----------------------------+----------+-----------------+---------------------+---------------------------
//  1  | loop of GemmEx              | B        | any             | launch gaps, idle SMs| few, large GEMMs
//  2  | StridedBatchedEx            | 1        | uniform, strided| none                | DEFAULT uniform batch (heads)
//  3  | BatchedEx (pointer arrays)  | 1        | uniform, anywhere| pointer array setup | matrices not evenly strided
//  4  | loop per expert             | E        | variable M      | small experts idle  | very few experts
//  5  | grouped kernel (tile table) | 1        | variable M      | last partial tile   | DEFAULT MoE (CUTLASS grouped GEMM)
//  6  | pad + strided batched       | 3        | padded to max M | padded FLOPs + copies| quick fix when M is nearly balanced
//
//  THE LESSONS:
//    1. Many small GEMMs: one launch for all of them (batched / grouped), not a loop.
//    2. Variable sizes: map blocks to (problem, tile) with a prefix table instead of padding.
//    3. Padding is simple but pays for the largest expert in every expert.
// ============================================================================
