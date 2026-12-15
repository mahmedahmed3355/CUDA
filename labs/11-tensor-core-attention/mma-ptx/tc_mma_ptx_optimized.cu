// ============================================================================
//  TENSOR CORES WITH PTX mma.sync + ldmatrix — OPTIMIZATION STRATEGIES
// ============================================================================
//  WMMA hides the register layout of fragments. The hardware instruction
//  under it is PTX mma.sync, whose operand layouts ARE documented, so a
//  kernel can build fragments itself, apply element-wise work directly in
//  registers (epilogues, softmax in FlashAttention) and use ldmatrix to load
//  fragments from shared memory efficiently. This is how CUTLASS,
//  FlashAttention and most production kernels are written.
//
//  m16n8k8  (sm_75+, fp16 in, fp32 acc):  A 16x8 = 2 regs, B 8x8 = 1 reg, C 16x8 = 4 floats
//  m16n8k16 (sm_80+):                     A 16x16 = 4 regs, B 16x8 = 2 regs, C 16x8 = 4 floats
//  Per lane (g = lane / 4, t = lane % 4), each register holds 2 fp16:
//    A: a0 = row g, cols 2t, 2t+1 | a1 = row g+8 | (k16) a2 = row g, cols +8 | a3 = row g+8, cols +8
//    B: b0 = rows (k) 2t, 2t+1 of column (n) g | (k16) b1 = rows 2t+8, 2t+9
//    C: c0, c1 = row g, cols 2t, 2t+1 | c2, c3 = row g+8, same cols
//  ldmatrix.x{1,2,4} loads 1/2/4 8x8 fp16 matrices from shared memory into
//  exactly this layout (lanes give row addresses); .trans transposes, which
//  turns a row-major [k][n] B tile into the "col" operand.
//  HGEMM 4096^3, block 64 x 64 x 32, 4 warps x (32 x 32).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo tc_mma_ptx_optimized.cu -o tc_mma -lcublas
//  Run:     ./tc_mma
//
//  Strategy list:
//   BASIC
//     1. WMMA, same 64 x 64 tiling (the API reference point)
//     2. mma.sync m16n8k8, fragments built with scalar shared-memory loads (sm_75+)
//   ADVANCED
//     3. mma.sync m16n8k8 + ldmatrix.x2 (A) and ldmatrix.x1.trans (B) (sm_75+)
//     4. mma.sync m16n8k16 + ldmatrix.x4 (A) and ldmatrix.x2.trans (B) (sm_80+): half the mma count
//     5. cuBLAS GemmEx (tensor op)
//   COMBINED
//     6. Correctness of each hand-built fragment path on 4,096 sampled outputs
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
#include <cstring>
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
constexpr int BM = 64, BN = 64, BK = 32, LDA = BK + 8, LDB = BN + 8;

enum Path { SCALAR_K8 = 0, LDMATRIX_K8 = 1, LDMATRIX_K16 = 2 };


// ============================================================
// PTX WRAPPERS
// ============================================================

__device__ __forceinline__ unsigned pack2(__half lo, __half hi)
{
    unsigned r;
    unsigned short l, h;
    memcpy(&l, &lo, 2); memcpy(&h, &hi, 2);
    r = static_cast<unsigned>(l) | (static_cast<unsigned>(h) << 16);
    return r;
}
__device__ __forceinline__ unsigned smem_u32(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void mma_k8(float (&c)[4], unsigned a0, unsigned a1, unsigned b0)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
#endif
}
__device__ __forceinline__ void mma_k16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void ldsm_x1_trans(unsigned& r0, unsigned addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n" : "=r"(r0) : "r"(addr));
#endif
}
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, unsigned addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
#endif
}
__device__ __forceinline__ void ldsm_x2_trans(unsigned& r0, unsigned& r1, unsigned addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
#endif
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#endif
}


// ============================================================
// SHARED TILE LOADER (64 x 32 of A, 32 x 64 of B, 16-byte vectors)
// ============================================================

__device__ __forceinline__ void load_tiles(const __half* A, const __half* B, __half (*As)[LDA], __half (*Bs)[LDB], int row0, int col0, int k0)
{
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int v = threadIdx.x + r * 128;
        const int ar = v / (BK / 8), ac = (v % (BK / 8)) * 8;
        *reinterpret_cast<uint4*>(&As[ar][ac]) = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(row0 + ar) * K + k0 + ac);
        const int br = v / (BN / 8), bc = (v % (BN / 8)) * 8;
        *reinterpret_cast<uint4*>(&Bs[br][bc]) = *reinterpret_cast<const uint4*>(B + static_cast<size_t>(k0 + br) * N + col0 + bc);
    }
}


// ============================================================
// 1. WMMA REFERENCE (same tiling)
// ============================================================

__global__ void __launch_bounds__(128)
g_wmma(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C)
{
    __shared__ __align__(128) __half As[BM][LDA];
    __shared__ __align__(128) __half Bs[BK][LDB];
    const int warp = threadIdx.x / 32, wy = warp / 2, wx = warp % 2;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[2][2];
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) wmma::fill_fragment(c[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        load_tiles(A, B, As, Bs, row0, col0, k0);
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
        wmma::store_matrix_sync(C + static_cast<size_t>(row0 + wy * 32 + i * 16) * N + col0 + wx * 32 + j * 16, c[i][j], N, wmma::mem_row_major);
}


// ============================================================
// 2 / 3 / 4. mma.sync KERNEL
// ============================================================
// Warp tile 32 x 32 = 2 (m16) x 4 (n8) mma tiles = 8 x 4 floats per lane.
// SCALAR_K8   : a0/a1 built from half2 loads of rows g and g+8, b0 from two
//               scalar loads of rows 2t and 2t+1 (column g) -> 4 shared
//               loads per mma, some bank conflicts on B.
// LDMATRIX_K8 : one ldmatrix.x2 gives a0, a1 (lanes 0..15 point at the 16
//               rows); one ldmatrix.x1.trans gives b0 from the row-major
//               [k][n] tile (lanes 0..7 point at the 8 k-rows).
// LDMATRIX_K16: ldmatrix.x4 gives a0..a3 (lane l -> row l % 16, column
//               block l / 16), ldmatrix.x2.trans gives b0, b1; one mma
//               covers k = 16 (half the instructions of k8).
// Epilogue: c0, c1 -> row g, cols 2t, 2t+1; c2, c3 -> row g+8 (float2 stores).

template <int PATH>
__global__ void __launch_bounds__(128)
g_mma(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C)
{
    __shared__ __align__(128) __half As[BM][LDA];
    __shared__ __align__(128) __half Bs[BK][LDB];
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32, wy = warp / 2, wx = warp % 2;
    const int g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;
    for (int k0 = 0; k0 < K; k0 += BK) {
        load_tiles(A, B, As, Bs, row0, col0, k0);
        __syncthreads();
        if (PATH == LDMATRIX_K16) {
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                unsigned a[2][4], b[4][2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) ldsm_x4(a[i], smem_u32(&As[wy * 32 + i * 16 + (lane % 16)][kk + (lane / 16) * 8]));
                #pragma unroll
                for (int j = 0; j < 4; ++j) ldsm_x2_trans(b[j][0], b[j][1], smem_u32(&Bs[kk + (lane % 16)][wx * 32 + j * 8]));
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) mma_k16(acc[i][j], a[i], b[j][0], b[j][1]);
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 8) {
                unsigned a[2][2], b[4];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int r = wy * 32 + i * 16;
                    if (PATH == SCALAR_K8) {
                        a[i][0] = *reinterpret_cast<const unsigned*>(&As[r + g][kk + 2 * t]);
                        a[i][1] = *reinterpret_cast<const unsigned*>(&As[r + g + 8][kk + 2 * t]);
                    } else {
                        ldsm_x2(a[i][0], a[i][1], smem_u32(&As[r + (lane % 16)][kk]));
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = wx * 32 + j * 8;
                    if (PATH == SCALAR_K8) b[j] = pack2(Bs[kk + 2 * t][c + g], Bs[kk + 2 * t + 1][c + g]);
                    else ldsm_x1_trans(b[j], smem_u32(&Bs[kk + (lane % 8)][c]));
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) mma_k8(acc[i][j], a[i][0], a[i][1], b[j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = row0 + wy * 32 + i * 16 + g, c = col0 + wx * 32 + j * 8 + 2 * t;
            *reinterpret_cast<float2*>(&C[static_cast<size_t>(r) * N + c]) = make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(&C[static_cast<size_t>(r + 8) * N + c]) = make_float2(acc[i][j][2], acc[i][j][3]);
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
    const int sm = prop.major * 10 + prop.minor;
    if (sm < 75) { std::printf("mma.sync m16n8k8 needs sm_75+; this GPU is sm_%d.\n", sm); return EXIT_SUCCESS; }
    std::printf("GPU: %s (sm_%d). HGEMM %d^3 with hand-built tensor-core fragments.\n\n", prop.name, sm, M);
    std::vector<__half> hA(static_cast<size_t>(M) * K), hB(static_cast<size_t>(K) * N);
    uint32_t s = 5u;
    auto u = [&]() { s = s * 1664525u + 1013904223u; return static_cast<float>((s >> 8) / 16777216.0 * 2.0 - 1.0); };
    for (auto& x : hA) x = __float2half(u());
    for (auto& x : hB) x = __float2half(u());
    std::vector<std::pair<int, int>> samples(4096);
    std::vector<double> sref(samples.size());
    for (size_t q = 0; q < samples.size(); ++q) {
        s = s * 1664525u + 1013904223u; const int r = (s >> 8) % M; s = s * 1664525u + 1013904223u; const int c = (s >> 8) % N;
        samples[q] = {r, c};
        double acc = 0;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(__half2float(hA[static_cast<size_t>(r) * K + k])) * __half2float(hB[static_cast<size_t>(k) * N + c]);
        sref[q] = acc;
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
        {"1. WMMA (same 64x64 tiling)",                true,      [&]() { g_wmma<<<grid, 128>>>(d_A, d_B, d_C); }},
        {"2. mma.sync m16n8k8, scalar fragment loads", true,      [&]() { g_mma<SCALAR_K8><<<grid, 128>>>(d_A, d_B, d_C); }},
        {"3. mma.sync m16n8k8 + ldmatrix",             true,      [&]() { g_mma<LDMATRIX_K8><<<grid, 128>>>(d_A, d_B, d_C); }},
        {"4. mma.sync m16n8k16 + ldmatrix (sm_80+)",   sm >= 80,  [&]() { g_mma<LDMATRIX_K16><<<grid, 128>>>(d_A, d_B, d_C); }},
        {"5. cuBLAS GemmEx (tensor op)",               true,      [&]() { CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, d_B, CUDA_R_16F, N,
                                                                                                d_A, CUDA_R_16F, K, &zero, d_C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)); }},
    };
    bool all_ok = true;
    std::vector<float> got(static_cast<size_t>(M) * N);
    std::printf("  %-46s %10s %10s %12s %8s\n", "Strategy", "ms", "TFLOP/s", "max rel err", "ok");
    std::printf("  %s\n", std::string(92, '-').c_str());
    for (const S& x : st) {
        if (!x.enabled) { std::printf("  %-46s %10s\n", x.name, "skipped"); continue; }
        CUDA_CHECK(cudaMemset(d_C, 0, got.size() * 4));
        x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_C, got.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0;
        for (size_t q = 0; q < samples.size(); ++q)
            err = std::max(err, std::fabs(got[static_cast<size_t>(samples[q].first) * N + samples[q].second] - sref[q]) / (1.0 + std::fabs(sref[q])));
        const bool ok = err < 1e-3;
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        std::printf("  %-46s %10.3f %10.2f %12.2e %8s\n", x.name, ms, 2.0 * M * N * K / (ms * 1e-3) / 1e12, err, ok ? "yes" : "NO");
    }
    std::printf("\n6. Every fragment path checked on sampled outputs. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUBLAS_CHECK(cublasDestroy(handle));
    for (void* p : {static_cast<void*>(d_A), static_cast<void*>(d_B), static_cast<void*>(d_C)}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — PTX mma.sync
// ============================================================================
//
//  #  | Strategy                       | Fragment loads per mma          | Arch    | Use when
//  ---+--------------------------------+---------------------------------+---------+------------------------------
//  1  | WMMA                           | opaque (compiler-chosen)        | sm_70+  | portable, simple
//  2  | mma k8, scalar loads           | 2 x 32-bit + 2 x 16-bit (A, B)  | sm_75+  | learning the layouts
//  3  | mma k8 + ldmatrix              | 1 ldmatrix.x2 + 1 .x1.trans     | sm_75+  | Turing
//  4  | mma k16 + ldmatrix             | 1 .x4 + 1 .x2.trans per 16 k    | sm_80+  | DEFAULT Ampere/Ada/Hopper (pre-wgmma)
//  5  | cuBLAS                         | tuned                           | any     | production
//
//  THE LESSONS:
//    1. mma.sync operand layouts are documented: you can build, read and modify fragments in registers.
//    2. ldmatrix loads whole fragments per warp from shared memory (and transposes with .trans).
//    3. Owning the registers is what makes fused kernels (epilogues, FlashAttention) possible.
// ============================================================================
