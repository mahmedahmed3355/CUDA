// ============================================================================
//  FLASHATTENTION ON TENSOR CORES (WMMA) — OPTIMIZATION STRATEGIES
// ============================================================================
//  O = softmax(Q K^T / sqrt(d) [+ causal mask]) V, fp16 Q/K/V, fp32 accumulation.
//  32 heads, L = 1,024, d = 64.
//  Kernel structure (FlashAttention-2 style, one block = 64 queries of one head):
//    - 4 warps, each OWNS 16 query rows: the row statistics (m, l) never need
//      a cross-warp reduction.
//    - Q fragments are loaded once and kept in registers.
//    - For each 32-key tile of K and V (shared memory):
//        S  = Q K^T       on tensor cores (WMMA), stored per warp to smem
//        online softmax   2 lanes per row: scale, mask, tile max, exp, sum,
//                         P written as fp16 over S, O rows rescaled by exp(m_old - m_new)
//        O += P V         on tensor cores: O fragments loaded from smem, mma, stored back
//    - WMMA fragment layouts are opaque, so the per-row rescale of O goes
//      through shared memory (with mma.sync it can stay in registers — that is
//      what production FlashAttention does; see mma-ptx).
//  Causal attention only needs key tiles j0 <= last query of the block:
//  skipping the rest halves the work; launching the heaviest query blocks first
//  shortens the tail.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo tc_flash_attention_tc_optimized.cu -o tc_flash -lcublas
//  Run:     ./tc_flash
//
//  Strategy list:
//   BASIC (non-causal)
//     1. Unfused on tensor cores: cuBLAS batched Q K^T (fp32 S) -> softmax -> fp16 P -> cuBLAS batched P V
//     2. FlashAttention WMMA kernel (S never written to DRAM)
//   ADVANCED (causal)
//     3. Unfused cuBLAS, causal mask applied in the softmax (full S still computed)
//     4. FlashAttention WMMA causal, ALL key tiles computed and masked
//     5. FlashAttention WMMA causal with tile SKIPPING (key tiles above the diagonal never loaded)
//   COMBINED
//     6. Causal + skipping + heaviest-query-blocks-first launch order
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

constexpr int BH = 32, L = 1024, D = 64;
constexpr int BR = 64, BCK = 32;                  // queries per block, keys per tile
constexpr int LDH = D + 8;                        // padded half row (72)
constexpr int LDS = BCK + 4;                      // per-warp S tile, floats (36) = 72 halves for P
constexpr int LDO = D + 4;                        // per-warp O tile, floats (68)
constexpr float SCALE = 0.125f;
constexpr size_t QKV = static_cast<size_t>(BH) * L * D;
constexpr size_t SS = static_cast<size_t>(BH) * L * L;


// ============================================================
// UNFUSED HELPER: SOFTMAX fp32 S -> fp16 P (warp per row, row in registers)
// ============================================================

template <bool CAUSAL>
__global__ void u_softmax(const float* __restrict__ S, __half* __restrict__ P)
{
    const int lane = threadIdx.x % 32;
    const size_t r = static_cast<size_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const int qi = static_cast<int>(r % L);
    const float4* row = reinterpret_cast<const float4*>(S + r * L);
    float v[L / 128][4];
    float m = -INFINITY;
    #pragma unroll
    for (int i = 0; i < L / 128; ++i) {
        const float4 t = row[lane + i * 32];
        v[i][0] = t.x; v[i][1] = t.y; v[i][2] = t.z; v[i][3] = t.w;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (CAUSAL && (lane + i * 32) * 4 + q > qi) v[i][q] = -INFINITY;
            m = fmaxf(m, v[i][q]);
        }
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float d = 0.f;
    #pragma unroll
    for (int i = 0; i < L / 128; ++i)
        #pragma unroll
        for (int q = 0; q < 4; ++q) { v[i][q] = __expf(v[i][q] - m); d += v[i][q]; }
    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
    const float inv = 1.0f / d;
    __half2* prow = reinterpret_cast<__half2*>(P + r * L);
    #pragma unroll
    for (int i = 0; i < L / 128; ++i) {
        const int base = (lane + i * 32) * 2;           // in half2 units
        prow[base] = __floats2half2_rn(v[i][0] * inv, v[i][1] * inv);
        prow[base + 1] = __floats2half2_rn(v[i][2] * inv, v[i][3] * inv);
    }
}


// ============================================================
// FLASHATTENTION WMMA KERNEL (strategies 2, 4, 5, 6)
// ============================================================
// Shared memory (static, 35.8 KB): K/V tiles 2 x 32 x 72 fp16 (the same
// space stages Q 64 x 72 at the start), per-warp S/P tile 16 x 36 floats
// (P is written as fp16 over it, ld 72), per-warp O tile 16 x 68 floats.
// Lane mapping for the softmax: row = lane / 2, the two lanes of a row split
// its 32 scores (16 each) and its 64 outputs (32 each); they combine max and
// sum with one xor-1 shuffle.

template <bool CAUSAL, bool SKIP, bool REVERSE>
__global__ void __launch_bounds__(128)
flash_wmma(const __half* __restrict__ Q, const __half* __restrict__ Kt, const __half* __restrict__ V, float* __restrict__ O)
{
    __shared__ __align__(128) __half KV[2 * BCK * LDH];         // Ks | Vs  (or Q staging [64][72])
    __shared__ __align__(128) float Sw_all[4][16 * LDS];
    __shared__ __align__(128) float Ow_all[4][16 * LDO];
    __half* Ks = KV;
    __half* Vs = KV + BCK * LDH;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int h = blockIdx.x;
    const int qb = REVERSE ? static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.y);
    const int q0 = qb * BR;
    const size_t hoff = static_cast<size_t>(h) * L * D;
    float* Sw = Sw_all[warp];
    __half* Pw = reinterpret_cast<__half*>(Sw);                  // ld = 2 * LDS = 72 halves
    float* Ow = Ow_all[warp];
    const int row = lane / 2, part = lane % 2;
    const int qrow = q0 + warp * 16 + row;

    // ---- stage Q (64 x 64) and keep its fragments in registers
    for (int v = tid; v < BR * D / 8; v += 128) {
        const int r = v / (D / 8), c = (v % (D / 8)) * 8;
        *reinterpret_cast<uint4*>(&KV[r * LDH + c]) = *reinterpret_cast<const uint4*>(Q + hoff + static_cast<size_t>(q0 + r) * D + c);
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qf[D / 16];
    #pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) wmma::load_matrix_sync(qf[kk], &KV[(warp * 16) * LDH + kk * 16], LDH);
    for (int c = 0; c < 32; ++c) Ow[row * LDO + part * 32 + c] = 0.f;
    __syncthreads();

    float m = -INFINITY, l = 0.f;
    const int kend = (CAUSAL && SKIP) ? q0 + BR : L;               // keys > q0 + 63 are masked for every row
    for (int j0 = 0; j0 < kend; j0 += BCK) {
        for (int v = tid; v < BCK * D / 8; v += 128) {
            const int r = v / (D / 8), c = (v % (D / 8)) * 8;
            *reinterpret_cast<uint4*>(&Ks[r * LDH + c]) = *reinterpret_cast<const uint4*>(Kt + hoff + static_cast<size_t>(j0 + r) * D + c);
            *reinterpret_cast<uint4*>(&Vs[r * LDH + c]) = *reinterpret_cast<const uint4*>(V + hoff + static_cast<size_t>(j0 + r) * D + c);
        }
        __syncthreads();
        // ---- S = Q K^T (16 x 32 per warp)
        #pragma unroll
        for (int jj = 0; jj < BCK / 16; ++jj) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
            wmma::fill_fragment(sf, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kf;   // B(k = d, n = key) = Ks[key][d]
                wmma::load_matrix_sync(kf, &Ks[(jj * 16) * LDH + kk * 16], LDH);
                wmma::mma_sync(sf, qf[kk], kf, sf);
            }
            wmma::store_matrix_sync(&Sw[jj * 16], sf, LDS, wmma::mem_row_major);
        }
        __syncwarp();
        // ---- online softmax on this tile (2 lanes per row)
        float v[16];
        float mt = -INFINITY;
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int col = part * 16 + c;
            float x = Sw[row * LDS + col] * SCALE;
            if (CAUSAL && j0 + col > qrow) x = -INFINITY;
            v[c] = x;
            mt = fmaxf(mt, x);
        }
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
        const float mn = fmaxf(m, mt);                              // finite: key 0 is valid for every row, tile 0 comes first
        const float corr = __expf(m - mn);
        float ps = 0.f;
        #pragma unroll
        for (int c = 0; c < 16; ++c) { v[c] = __expf(v[c] - mn); ps += v[c]; }
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        l = l * corr + ps;
        m = mn;
        __syncwarp();                                               // all S reads done before P overwrites them
        #pragma unroll
        for (int c = 0; c < 16; ++c) Pw[row * (2 * LDS) + part * 16 + c] = __float2half(v[c]);
        #pragma unroll
        for (int c = 0; c < 32; ++c) Ow[row * LDO + part * 32 + c] *= corr;
        __syncwarp();
        // ---- O += P V (16 x 64 per warp)
        #pragma unroll
        for (int dj = 0; dj < D / 16; ++dj) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> of;
            wmma::load_matrix_sync(of, &Ow[dj * 16], LDO, wmma::mem_row_major);
            #pragma unroll
            for (int kk = 0; kk < BCK / 16; ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pf;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vf;
                wmma::load_matrix_sync(pf, &Pw[kk * 16], 2 * LDS);
                wmma::load_matrix_sync(vf, &Vs[(kk * 16) * LDH + dj * 16], LDH);
                wmma::mma_sync(of, pf, vf, of);
            }
            wmma::store_matrix_sync(&Ow[dj * 16], of, LDO, wmma::mem_row_major);
        }
        __syncthreads();                                            // K/V tile free for the next load
    }
    const float inv = 1.0f / l;
    float* out = O + hoff + static_cast<size_t>(qrow) * D + part * 32;
    #pragma unroll
    for (int c = 0; c < 32; c += 4)
        *reinterpret_cast<float4*>(out + c) = make_float4(Ow[row * LDO + part * 32 + c] * inv, Ow[row * LDO + part * 32 + c + 1] * inv,
                                                          Ow[row * LDO + part * 32 + c + 2] * inv, Ow[row * LDO + part * 32 + c + 3] * inv);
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
    std::printf("GPU: %s (sm_%d%d). Attention fp16: %d heads, L = %d, d = %d. Unfused S = %.0f MB fp32 + %.0f MB fp16 P.\n\n",
                prop.name, prop.major, prop.minor, BH, L, D, SS * 4 / 1e6, SS * 2 / 1e6);
    std::vector<__half> hQ(QKV), hK(QKV), hV(QKV);
    uint32_t s = 202u;
    auto u = [&]() { s = s * 1664525u + 1013904223u; return static_cast<float>((s >> 8) / 16777216.0 * 2.0 - 1.0); };
    for (auto& x : hQ) x = __float2half(2.0f * u());
    for (auto& x : hK) x = __float2half(2.0f * u());
    for (auto& x : hV) x = __float2half(u());
    __half *d_Q, *d_K, *d_V, *d_P;
    float *d_O, *d_S;
    CUDA_CHECK(cudaMalloc(&d_Q, QKV * 2)); CUDA_CHECK(cudaMalloc(&d_K, QKV * 2)); CUDA_CHECK(cudaMalloc(&d_V, QKV * 2));
    CUDA_CHECK(cudaMalloc(&d_O, QKV * 4)); CUDA_CHECK(cudaMalloc(&d_S, SS * 4)); CUDA_CHECK(cudaMalloc(&d_P, SS * 2));
    CUDA_CHECK(cudaMemcpy(d_Q, hQ.data(), QKV * 2, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_K, hK.data(), QKV * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, hV.data(), QKV * 2, cudaMemcpyHostToDevice));
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float scale = SCALE, one = 1.0f, zero = 0.0f;
    const long long sQ = static_cast<long long>(L) * D, sS = static_cast<long long>(L) * L;
    auto unfused = [&](bool causal) {
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, L, L, D, &scale, d_K, CUDA_R_16F, D, sQ, d_Q, CUDA_R_16F, D, sQ,
                                                &zero, d_S, CUDA_R_32F, L, sS, BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (causal) u_softmax<true><<<BH * L / 8, 256>>>(d_S, d_P); else u_softmax<false><<<BH * L / 8, 256>>>(d_S, d_P);
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, L, L, &one, d_V, CUDA_R_16F, D, sQ, d_P, CUDA_R_16F, L, sS,
                                                &zero, d_O, CUDA_R_32F, D, sQ, BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    const dim3 grid(BH, L / BR);
    struct St { const char* name; bool causal; std::function<void()> run; };
    const std::vector<St> st = {
        {"1. Unfused cuBLAS TC + softmax (S in DRAM)",   false, [&]() { unfused(false); }},
        {"2. FlashAttention WMMA",                       false, [&]() { flash_wmma<false, false, false><<<grid, 128>>>(d_Q, d_K, d_V, d_O); }},
        {"3. Unfused cuBLAS, causal mask in softmax",    true,  [&]() { unfused(true); }},
        {"4. Flash WMMA causal, all tiles masked",       true,  [&]() { flash_wmma<true, false, false><<<grid, 128>>>(d_Q, d_K, d_V, d_O); }},
        {"5. Flash WMMA causal + tile skipping",         true,  [&]() { flash_wmma<true, true, false><<<grid, 128>>>(d_Q, d_K, d_V, d_O); }},
        {"6. 5 + heaviest query blocks first",           true,  [&]() { flash_wmma<true, true, true><<<grid, 128>>>(d_Q, d_K, d_V, d_O); }},
    };
    // double references on sampled rows (both variants)
    std::vector<std::pair<int, int>> samples;
    for (int i = 0; i < 96; ++i) samples.push_back({i % BH, static_cast<int>((i * 2654435761u) % L)});
    std::vector<std::vector<double>> ref_full(samples.size(), std::vector<double>(D)), ref_causal(samples.size(), std::vector<double>(D));
    for (size_t t = 0; t < samples.size(); ++t) {
        const int h = samples[t].first, i = samples[t].second;
        std::vector<double> sc(L);
        for (int j = 0; j < L; ++j) {
            double a = 0;
            for (int k = 0; k < D; ++k)
                a += static_cast<double>(__half2float(hQ[(static_cast<size_t>(h) * L + i) * D + k])) * __half2float(hK[(static_cast<size_t>(h) * L + j) * D + k]);
            sc[j] = a * SCALE;
        }
        for (int causal = 0; causal < 2; ++causal) {
            const int jmax = causal ? i + 1 : L;
            double m = -INFINITY, sum = 0;
            for (int j = 0; j < jmax; ++j) m = std::max(m, sc[j]);
            std::vector<double> p(jmax);
            for (int j = 0; j < jmax; ++j) { p[j] = std::exp(sc[j] - m); sum += p[j]; }
            for (int k = 0; k < D; ++k) {
                double a = 0;
                for (int j = 0; j < jmax; ++j) a += p[j] * __half2float(hV[(static_cast<size_t>(h) * L + j) * D + k]);
                (causal ? ref_causal : ref_full)[t][k] = a / sum;
            }
        }
    }
    bool all_ok = true;
    std::vector<float> got(QKV);
    std::printf("  %-46s %10s %10s %12s %6s\n", "Strategy", "ms", "TFLOP/s*", "max abs err", "ok");
    std::printf("  %s\n", std::string(90, '-').c_str());
    for (const St& x : st) {
        CUDA_CHECK(cudaMemset(d_O, 0, QKV * 4));
        x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_O, QKV * 4, cudaMemcpyDeviceToHost));
        double err = 0;
        for (size_t t = 0; t < samples.size(); ++t)
            for (int k = 0; k < D; ++k) {
                const double ref = (x.causal ? ref_causal : ref_full)[t][k];
                err = std::max(err, std::fabs(got[(static_cast<size_t>(samples[t].first) * L + samples[t].second) * D + k] - ref));
            }
        const bool ok = err < 5e-3;                                  // P rounded to fp16
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        const double flops = 4.0 * BH * L * L * D * (x.causal ? 0.5 : 1.0);
        std::printf("  %-46s %10.3f %10.2f %12.2e %6s\n", x.name, ms, flops / (ms * 1e-3) / 1e12, err, ok ? "yes" : "NO");
    }
    std::printf("  * useful FLOPs (causal counts half the score matrix)\n\n6. Non-causal and causal outputs verified. %s\n",
                all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUBLAS_CHECK(cublasDestroy(handle));
    for (void* p : {static_cast<void*>(d_Q), static_cast<void*>(d_K), static_cast<void*>(d_V), static_cast<void*>(d_O),
                    static_cast<void*>(d_S), static_cast<void*>(d_P)}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — FLASHATTENTION ON TENSOR CORES
// ============================================================================
//
//  #  | Strategy                         | S in DRAM | Causal work   | Use when
//  ---+----------------------------------+-----------+---------------+------------------------------------
//  1  | unfused cuBLAS + softmax         | yes       | -             | short L, debugging
//  2  | flash WMMA                       | no        | -             | DEFAULT non-causal (simple TC version)
//  3  | unfused, causal in softmax       | yes       | full          | baseline
//  4  | flash causal, all tiles          | no        | full          | shows the cost of not skipping
//  5  | flash causal + tile skipping     | no        | ~half         | DEFAULT causal
//  6  | 5 + heavy blocks first           | no        | ~half         | many blocks per SM wave: smaller tail
//
//  THE LESSONS:
//    1. Fusing QK^T, softmax and PV removes the L x L matrix from DRAM entirely.
//    2. Warps own query rows: online-softmax statistics stay warp-local.
//    3. Causal: never load key tiles above the diagonal; schedule long blocks first.
//    4. Production kernels (FlashAttention-2/3) keep O in mma.sync / wgmma registers and pipeline K/V loads.
// ============================================================================
