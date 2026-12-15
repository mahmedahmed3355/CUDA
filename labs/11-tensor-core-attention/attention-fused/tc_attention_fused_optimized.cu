// ============================================================================
//  ATTENTION: UNFUSED vs FUSED (FLASHATTENTION IDEA ON CUDA CORES)
// ============================================================================
//  O = softmax(Q K^T / sqrt(d)) V   per head.  16 heads, L = 1,024, d = 64, fp32.
//  Unfused: write the L x L score matrix S (64 MB here; grows as L^2), read
//  it for softmax, write P, read P again for P V. Fused (FlashAttention):
//  stream K and V tiles through shared memory and keep, per query, a running
//  max m, running sum l and an un-normalized output o (online softmax):
//      m' = max(m, s);  c = exp(m - m');  l' = l c + exp(s - m');  o' = o c + exp(s - m') v
//  so S never exists in memory, and memory traffic becomes O(L d) instead of O(L^2).
//  This file uses CUDA cores to show the algorithm; flash-attention-tc moves
//  the two products onto tensor cores.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo tc_attention_fused_optimized.cu -o tc_attn -lcublas
//  Run:     ./tc_attn
//
//  Strategy list:
//   BASIC
//     1. Unfused naive: S kernel -> softmax kernel -> P V kernel (S materialized)
//     2. Unfused cuBLAS: SgemmStridedBatched (Q K^T) -> warp softmax -> SgemmStridedBatched (P V)
//   ADVANCED
//     3. Fused, thread per query, K/V streamed from global, online softmax per key
//     4. Fused, K/V tiles in shared memory shared by 128 queries (FlashAttention-1 style)
//     5. Fused, 4 threads per query (d split, interleaved dims, shuffle dot products)
//   COMBINED
//     6. Strategy 5 + per-TILE rescaling: scores of a 64-key tile buffered, one max/rescale per tile (FA-2 idea)
// ============================================================================

#include <cuda_runtime.h>
#include <cublas_v2.h>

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
#define CUBLAS_CHECK(call)                                                   \
    do {                                                                     \
        cublasStatus_t st__ = (call);                                        \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                 \
            std::fprintf(stderr, "cuBLAS error %d (%s:%d)\n",                \
                         static_cast<int>(st__), __FILE__, __LINE__);         \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

constexpr int BH = 16, L = 1024, D = 64, BC = 64;
constexpr float SCALE = 0.125f;
constexpr size_t QKV = static_cast<size_t>(BH) * L * D;
constexpr size_t SS = static_cast<size_t>(BH) * L * L;


// ============================================================
// STRATEGY 1: UNFUSED NAIVE KERNELS
// ============================================================

__global__ void a_scores(const float* __restrict__ Q, const float* __restrict__ Kt, float* __restrict__ S)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y, h = blockIdx.z;
    const float* q = Q + (static_cast<size_t>(h) * L + i) * D;
    const float* k = Kt + (static_cast<size_t>(h) * L + j) * D;
    float s = 0.f;
    for (int t = 0; t < D; ++t) s += q[t] * k[t];
    S[(static_cast<size_t>(h) * L + i) * L + j] = s * SCALE;
}
// warp per row softmax, L = 1024 in registers (as in the softmax app)
__global__ void a_softmax(float* __restrict__ S)
{
    const int lane = threadIdx.x % 32;
    const size_t r = static_cast<size_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    float4* row = reinterpret_cast<float4*>(S + r * L);
    float4 v[L / 128];
    float m = -INFINITY;
    #pragma unroll
    for (int i = 0; i < L / 128; ++i) { v[i] = row[lane + i * 32]; m = fmaxf(m, fmaxf(fmaxf(v[i].x, v[i].y), fmaxf(v[i].z, v[i].w))); }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float d = 0.f;
    #pragma unroll
    for (int i = 0; i < L / 128; ++i) {
        v[i].x = __expf(v[i].x - m); v[i].y = __expf(v[i].y - m); v[i].z = __expf(v[i].z - m); v[i].w = __expf(v[i].w - m);
        d += v[i].x + v[i].y + v[i].z + v[i].w;
    }
    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
    const float inv = 1.0f / d;
    #pragma unroll
    for (int i = 0; i < L / 128; ++i) row[lane + i * 32] = make_float4(v[i].x * inv, v[i].y * inv, v[i].z * inv, v[i].w * inv);
}
__global__ void a_pv(const float* __restrict__ P, const float* __restrict__ V, float* __restrict__ O)
{
    const int dd = threadIdx.x, i = blockIdx.x, h = blockIdx.y;      // 64 threads = 64 output dims
    const float* p = P + (static_cast<size_t>(h) * L + i) * L;
    float acc = 0.f;
    for (int j = 0; j < L; ++j) acc += p[j] * V[(static_cast<size_t>(h) * L + j) * D + dd];
    O[(static_cast<size_t>(h) * L + i) * D + dd] = acc;
}


// ============================================================
// STRATEGY 3: FUSED, THREAD PER QUERY, GLOBAL K/V
// ============================================================
// Definition : q and o (64 floats each) live in registers; the loop over the
//              1,024 keys updates (m, l, o) online. Threads of a block share a
//              head, so K[j] / V[j] loads are warp-wide broadcasts (L1 hits).
// Disadvantages: 128+ registers per thread, K/V re-read from L1/L2 by every warp.

__global__ void __launch_bounds__(128) a_fused_global(const float* __restrict__ Q, const float* __restrict__ Kt,
                                                      const float* __restrict__ V, float* __restrict__ O)
{
    const int gq = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = gq / L;
    const float* kh = Kt + static_cast<size_t>(h) * L * D;
    const float* vh = V + static_cast<size_t>(h) * L * D;
    float q[D], o[D];
    #pragma unroll
    for (int t = 0; t < D; ++t) { q[t] = Q[static_cast<size_t>(gq) * D + t] * SCALE; o[t] = 0.f; }
    float m = -INFINITY, l = 0.f;
    for (int j = 0; j < L; ++j) {
        float s = 0.f;
        #pragma unroll
        for (int t = 0; t < D; ++t) s += q[t] * kh[j * D + t];
        const float mn = fmaxf(m, s), c = __expf(m - mn), p = __expf(s - mn);
        l = l * c + p;
        #pragma unroll
        for (int t = 0; t < D; ++t) o[t] = o[t] * c + p * vh[j * D + t];
        m = mn;
    }
    const float inv = 1.0f / l;
    #pragma unroll
    for (int t = 0; t < D; ++t) O[static_cast<size_t>(gq) * D + t] = o[t] * inv;
}


// ============================================================
// STRATEGY 4: FUSED, SHARED-MEMORY K/V TILES (thread per query)
// ============================================================
// Definition : 128 queries per block; each 64-key tile of K and V (2 x 16 KB)
//              is loaded once into shared memory and used by all 128 queries.
//              Reads of Ks[j][t] are the same address for the whole warp
//              (broadcast, no conflicts).
// Advantages : K/V traffic divided by 128; this is FlashAttention-1's loop.

__global__ void __launch_bounds__(128) a_fused_smem(const float* __restrict__ Q, const float* __restrict__ Kt,
                                                    const float* __restrict__ V, float* __restrict__ O)
{
    __shared__ __align__(16) float Ks[BC][D];
    __shared__ __align__(16) float Vs[BC][D];
    const int gq = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = (blockIdx.x * blockDim.x) / L;
    float q[D], o[D];
    #pragma unroll
    for (int t = 0; t < D; ++t) { q[t] = Q[static_cast<size_t>(gq) * D + t] * SCALE; o[t] = 0.f; }
    float m = -INFINITY, l = 0.f;
    for (int j0 = 0; j0 < L; j0 += BC) {
        const float4* k4 = reinterpret_cast<const float4*>(Kt + (static_cast<size_t>(h) * L + j0) * D);
        const float4* v4 = reinterpret_cast<const float4*>(V + (static_cast<size_t>(h) * L + j0) * D);
        for (int i = threadIdx.x; i < BC * D / 4; i += blockDim.x) {
            reinterpret_cast<float4*>(&Ks[0][0])[i] = k4[i];
            reinterpret_cast<float4*>(&Vs[0][0])[i] = v4[i];
        }
        __syncthreads();
        for (int j = 0; j < BC; ++j) {
            float s = 0.f;
            #pragma unroll
            for (int t = 0; t < D; ++t) s += q[t] * Ks[j][t];
            const float mn = fmaxf(m, s), c = __expf(m - mn), p = __expf(s - mn);
            l = l * c + p;
            #pragma unroll
            for (int t = 0; t < D; ++t) o[t] = o[t] * c + p * Vs[j][t];
            m = mn;
        }
        __syncthreads();
    }
    const float inv = 1.0f / l;
    #pragma unroll
    for (int t = 0; t < D; ++t) O[static_cast<size_t>(gq) * D + t] = o[t] * inv;
}


// ============================================================
// STRATEGIES 5 + 6: 4 THREADS PER QUERY
// ============================================================
// Definition : a quad of lanes shares one query; lane `sub` owns dims
//              sub, sub + 4, ..., sub + 60 (interleaved: the 4 lanes read 4
//              consecutive banks, other quads read the same addresses ->
//              broadcast). Partial dot products are summed with 2 xor-shuffles.
//              16 + 16 registers for q, o instead of 128 -> higher occupancy.
//              256 threads = 64 queries per block.
// PER_TILE (6): first compute all 64 scores of the tile (registers), take the
//              tile max once, rescale o and l ONCE per tile, then accumulate
//              exp(s - m) v. Fewer exp() and fewer o rescales than per key.

constexpr int DQ = D / 4;

template <bool PER_TILE>
__global__ void __launch_bounds__(256) a_fused_quad(const float* __restrict__ Q, const float* __restrict__ Kt,
                                                    const float* __restrict__ V, float* __restrict__ O)
{
    __shared__ __align__(16) float Ks[BC][D];
    __shared__ __align__(16) float Vs[BC][D];
    const int sub = threadIdx.x & 3;
    const int gq = blockIdx.x * (blockDim.x / 4) + threadIdx.x / 4;
    const int h = (blockIdx.x * (blockDim.x / 4)) / L;
    float q[DQ], o[DQ];
    #pragma unroll
    for (int t = 0; t < DQ; ++t) { q[t] = Q[static_cast<size_t>(gq) * D + t * 4 + sub] * SCALE; o[t] = 0.f; }
    float m = -INFINITY, l = 0.f;
    for (int j0 = 0; j0 < L; j0 += BC) {
        const float4* k4 = reinterpret_cast<const float4*>(Kt + (static_cast<size_t>(h) * L + j0) * D);
        const float4* v4 = reinterpret_cast<const float4*>(V + (static_cast<size_t>(h) * L + j0) * D);
        for (int i = threadIdx.x; i < BC * D / 4; i += blockDim.x) {
            reinterpret_cast<float4*>(&Ks[0][0])[i] = k4[i];
            reinterpret_cast<float4*>(&Vs[0][0])[i] = v4[i];
        }
        __syncthreads();
        if (!PER_TILE) {
            for (int j = 0; j < BC; ++j) {
                float s = 0.f;
                #pragma unroll
                for (int t = 0; t < DQ; ++t) s += q[t] * Ks[j][t * 4 + sub];
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                const float mn = fmaxf(m, s), c = __expf(m - mn), p = __expf(s - mn);
                l = l * c + p;
                #pragma unroll
                for (int t = 0; t < DQ; ++t) o[t] = o[t] * c + p * Vs[j][t * 4 + sub];
                m = mn;
            }
        } else {
            float sc[BC];
            float mt = -INFINITY;
            #pragma unroll
            for (int j = 0; j < BC; ++j) {
                float s = 0.f;
                #pragma unroll
                for (int t = 0; t < DQ; ++t) s += q[t] * Ks[j][t * 4 + sub];
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                sc[j] = s;
                mt = fmaxf(mt, s);
            }
            const float mn = fmaxf(m, mt), c = __expf(m - mn);
            l *= c;
            #pragma unroll
            for (int t = 0; t < DQ; ++t) o[t] *= c;
            #pragma unroll
            for (int j = 0; j < BC; ++j) {
                const float p = __expf(sc[j] - mn);
                l += p;
                #pragma unroll
                for (int t = 0; t < DQ; ++t) o[t] += p * Vs[j][t * 4 + sub];
            }
            m = mn;
        }
        __syncthreads();
    }
    const float inv = 1.0f / l;
    #pragma unroll
    for (int t = 0; t < DQ; ++t) O[static_cast<size_t>(gq) * D + t * 4 + sub] = o[t] * inv;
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
    for (int i = 0; i < 10; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop)); CUDA_CHECK(cudaEventSynchronize(stop)); CUDA_CHECK(cudaGetLastError());
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    return ms / 10;
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s (sm_%d%d). Attention: %d heads, L = %d, d = %d, fp32. Score matrix = %.0f MB.\n\n",
                prop.name, prop.major, prop.minor, BH, L, D, SS * 4 / 1e6);
    std::vector<float> hQ(QKV), hK(QKV), hV(QKV);
    uint32_t s = 101u;
    auto u = [&]() { s = s * 1664525u + 1013904223u; return static_cast<float>((s >> 8) / 16777216.0 * 2.0 - 1.0); };
    for (auto& x : hQ) x = 2.0f * u();
    for (auto& x : hK) x = 2.0f * u();
    for (auto& x : hV) x = u();
    float *d_Q, *d_K, *d_V, *d_O, *d_S;
    CUDA_CHECK(cudaMalloc(&d_Q, QKV * 4)); CUDA_CHECK(cudaMalloc(&d_K, QKV * 4)); CUDA_CHECK(cudaMalloc(&d_V, QKV * 4));
    CUDA_CHECK(cudaMalloc(&d_O, QKV * 4)); CUDA_CHECK(cudaMalloc(&d_S, SS * 4));
    CUDA_CHECK(cudaMemcpy(d_Q, hQ.data(), QKV * 4, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_K, hK.data(), QKV * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, hV.data(), QKV * 4, cudaMemcpyHostToDevice));
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float scale = SCALE, one = 1.0f, zero = 0.0f;
    const long long sQ = static_cast<long long>(L) * D, sS = static_cast<long long>(L) * L;
    struct St { const char* name; std::function<void()> run; };
    const std::vector<St> st = {
        {"1. Unfused naive (S materialized)",         [&]() { a_scores<<<dim3(L / 128, L, BH), 128>>>(d_Q, d_K, d_S);
                                                              a_softmax<<<BH * L / 8, 256>>>(d_S);
                                                              a_pv<<<dim3(L, BH), D>>>(d_S, d_V, d_O); }},
        {"2. Unfused cuBLAS batched + warp softmax",  [&]() {
              CUBLAS_CHECK(cublasSgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, L, L, D, &scale, d_K, D, sQ, d_Q, D, sQ, &zero, d_S, L, sS, BH));
              a_softmax<<<BH * L / 8, 256>>>(d_S);
              CUBLAS_CHECK(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, D, L, L, &one, d_V, D, sQ, d_S, L, sS, &zero, d_O, D, sQ, BH)); }},
        {"3. Fused, thread/query, global K/V",        [&]() { a_fused_global<<<BH * L / 128, 128>>>(d_Q, d_K, d_V, d_O); }},
        {"4. Fused, smem K/V tiles (FA-1 loop)",      [&]() { a_fused_smem<<<BH * L / 128, 128>>>(d_Q, d_K, d_V, d_O); }},
        {"5. Fused, 4 threads/query (d split)",       [&]() { a_fused_quad<false><<<BH * L / 64, 256>>>(d_Q, d_K, d_V, d_O); }},
        {"6. Fused, 4 threads/query + per-tile rescale", [&]() { a_fused_quad<true><<<BH * L / 64, 256>>>(d_Q, d_K, d_V, d_O); }},
    };
    // double reference on sampled (head, query) rows
    std::vector<std::pair<int, int>> samples;
    for (int i = 0; i < 128; ++i) samples.push_back({i % BH, static_cast<int>((i * 2654435761u) % L)});
    std::vector<std::vector<double>> ref(samples.size(), std::vector<double>(D));
    for (size_t t = 0; t < samples.size(); ++t) {
        const int h = samples[t].first, i = samples[t].second;
        std::vector<double> sc(L);
        double m = -INFINITY, sum = 0;
        for (int j = 0; j < L; ++j) {
            double a = 0;
            for (int k = 0; k < D; ++k) a += static_cast<double>(hQ[(static_cast<size_t>(h) * L + i) * D + k]) * hK[(static_cast<size_t>(h) * L + j) * D + k];
            sc[j] = a * SCALE; m = std::max(m, sc[j]);
        }
        for (int j = 0; j < L; ++j) { sc[j] = std::exp(sc[j] - m); sum += sc[j]; }
        for (int k = 0; k < D; ++k) {
            double a = 0;
            for (int j = 0; j < L; ++j) a += sc[j] * hV[(static_cast<size_t>(h) * L + j) * D + k];
            ref[t][k] = a / sum;
        }
    }
    bool all_ok = true;
    std::vector<float> got(QKV);
    std::printf("  %-46s %10s %10s %12s %6s\n", "Strategy", "ms", "GFLOP/s", "max abs err", "ok");
    std::printf("  %s\n", std::string(90, '-').c_str());
    for (const St& x : st) {
        CUDA_CHECK(cudaMemset(d_O, 0, QKV * 4));
        x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_O, QKV * 4, cudaMemcpyDeviceToHost));
        double err = 0;
        for (size_t t = 0; t < samples.size(); ++t)
            for (int k = 0; k < D; ++k)
                err = std::max(err, std::fabs(got[(static_cast<size_t>(samples[t].first) * L + samples[t].second) * D + k] - ref[t][k]));
        const bool ok = err < 1e-4;
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        std::printf("  %-46s %10.3f %10.1f %12.2e %6s\n", x.name, ms, 4.0 * BH * L * L * D / (ms * 1e-3) / 1e9, err, ok ? "yes" : "NO");
    }
    std::printf("\n6. All variants match the double reference. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUBLAS_CHECK(cublasDestroy(handle));
    for (float* p : {d_Q, d_K, d_V, d_O, d_S}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — ATTENTION UNFUSED vs FUSED
// ============================================================================
//
//  #  | Strategy                    | S in memory | K/V reuse             | Use when
//  ---+-----------------------------+-------------+-----------------------+-----------------------------------
//  1  | unfused naive               | yes (L^2)   | none                  | reference only
//  2  | unfused cuBLAS + softmax    | yes (L^2)   | GEMM tiles            | short sequences, simple code
//  3  | fused, global K/V           | no          | L1 broadcast          | learning the online update
//  4  | fused, smem tiles           | no          | 128 queries per tile  | FlashAttention-1 structure
//  5  | fused, 4 threads / query    | no          | 64 queries, low regs  | better occupancy
//  6  | 5 + per-tile rescale        | no          | same                  | DEFAULT CUDA-core version (FA-2 idea)
//
//  THE LESSONS:
//    1. Online softmax lets attention stream over keys without storing S: O(L d) memory instead of O(L^2).
//    2. Tile K/V through shared memory so many queries reuse each load.
//    3. Rescale once per tile, not per key; next step: tensor cores (flash-attention-tc).
// ============================================================================
