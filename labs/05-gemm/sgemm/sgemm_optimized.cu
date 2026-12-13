// ============================================================================
//  SGEMM (FP32 MATRIX MULTIPLY) — OPTIMIZATION STRATEGIES
// ============================================================================
//  C = alpha * A * B + beta * C       A: M x K,  B: K x N,  C: M x N  (row-major)
//
//  Every output C[i][j] is a dot product of row i of A and column j of B:
//  2*M*N*K FLOPs over only (M*K + K*N + M*N) numbers. For M = N = K = 4096:
//  137 GFLOP on 192 MB -> ~700 FLOPs per byte. GEMM is COMPUTE-BOUND if (and
//  only if) every loaded number is REUSED many times from fast memory.
//
//  THE WHOLE STORY OF GEMM OPTIMIZATION = THE MEMORY HIERARCHY:
//    global (HBM) -> shared memory (block tile) -> registers (thread tile)
//  Each level multiplies the reuse ("arithmetic intensity") of the one above.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo sgemm_optimized.cu -o sgemm -lcublas
//  Run:     ./sgemm
//  Profile: ncu --set full -k regex:sgemm_warptile ./sgemm   (look at: memory
//           throughput, "Warp State Statistics", shared-memory bank conflicts)
//
//  Strategy list (the classic ladder — kernels 1-10 of Simon Boehm's
//  "How to Optimize a CUDA Matmul Kernel"):
//   BASIC
//     1. Naive: one thread per C element, threadIdx.x -> ROW (uncoalesced)
//     2. Global-memory coalescing: threadIdx.x -> COLUMN
//     3. Shared-memory tiling: 32 x 32 tiles of A and B in shared memory
//   ADVANCED
//     4. 1D register tiling: each thread computes TM = 8 outputs (a column)
//     5. 2D register tiling: each thread computes an 8 x 8 outer product
//     6. + float4 loads/stores, A stored TRANSPOSED in shared memory
//     7. Warptiling: block tile -> warp tile -> thread tile
//     8. + double-buffered shared memory with register prefetch
//     9. cuBLAS SGEMM (FP32)            9b. cuBLAS with TF32 Tensor Cores
//   COMBINED
//    10. Size sweep 1024 / 2048 / 4096: GFLOPS and % of cuBLAS
//    11. Accuracy: max relative error vs cuBLAS (and cuBLAS vs a CPU double check)
//
//  Requirements of the hand-written kernels: M, N multiples of 128, K multiple
//  of 16 (no edge handling — production kernels add predicated edge tiles).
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

#define CUBLAS_CHECK(call)                                                   \
    do {                                                                     \
        cublasStatus_t st__ = (call);                                        \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                 \
            std::fprintf(stderr, "cuBLAS error %d (%s:%d)\n",                \
                         static_cast<int>(st__), __FILE__, __LINE__);         \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

#define CUDA_KERNEL_CHECK() CUDA_CHECK(cudaGetLastError())


// ============================================================
// 1. NAIVE (threadIdx.x -> row)
// ============================================================
// How it works: a 32 x 32 block; thread (x, y) computes C[row = x][col = y]
//   with a K-long dot product straight from global memory.
// Memory: in a warp (32 consecutive threadIdx.x), the 32 threads read A at
//   32 DIFFERENT rows (stride K) -> 32 transactions per load; they all read
//   the SAME B element (broadcast); C writes are strided too.
// Advantages: the definition. Disadvantages: no reuse, no coalescing:
//   ~1% of peak.

__global__ void sgemm_naive(int M, int N, int K, float alpha, const float* __restrict__ A,
                            const float* __restrict__ B, float beta, float* __restrict__ C)
{
    const int row = blockIdx.x * 32 + threadIdx.x;
    const int col = blockIdx.y * 32 + threadIdx.y;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = alpha * acc + beta * C[row * N + col];
    }
}


// ============================================================
// 2. GLOBAL-MEMORY COALESCING (threadIdx.x -> column)
// ============================================================
// How it works: the same math, but consecutive threads take consecutive
//   COLUMNS: a warp reads 32 consecutive B elements (one 128 B transaction)
//   and the same A element (broadcast), and writes 32 consecutive C.
// Advantages: one index swap -> several x faster.
// Disadvantages: still no reuse: every FMA needs 2 loads (from L1/L2).

__global__ void sgemm_coalesced(int M, int N, int K, float alpha, const float* __restrict__ A,
                                const float* __restrict__ B, float beta, float* __restrict__ C)
{
    const int row = blockIdx.x * 32 + threadIdx.x / 32;
    const int col = blockIdx.y * 32 + threadIdx.x % 32;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = alpha * acc + beta * C[row * N + col];
    }
}


// ============================================================
// 3. SHARED-MEMORY TILING (32 x 32)
// ============================================================
// How it works: the block walks K in steps of 32: all 1024 threads load one
//   element of the A tile and one of the B tile into shared memory
//   (coalesced), __syncthreads(), then every thread does 32 FMAs from shared
//   memory, __syncthreads(), next tile.
// Memory: each global element is loaded once per block instead of 32 times
//   -> global traffic / 32.
// Disadvantages: every FMA still needs 2 SHARED loads (As[r][d], Bs[d][c]):
//   the bottleneck moves to shared-memory bandwidth / load instructions.

constexpr int TS = 32;

__global__ void __launch_bounds__(TS * TS)
sgemm_smem(int M, int N, int K, float alpha, const float* __restrict__ A,
           const float* __restrict__ B, float beta, float* __restrict__ C)
{
    __shared__ float As[TS * TS];
    __shared__ float Bs[TS * TS];
    const int tr = threadIdx.x / TS, tc = threadIdx.x % TS;
    A += blockIdx.x * TS * K;
    B += blockIdx.y * TS;
    C += blockIdx.x * TS * N + blockIdx.y * TS;
    float acc = 0.0f;
    for (int bk = 0; bk < K; bk += TS) {
        As[tr * TS + tc] = A[tr * K + tc];
        Bs[tr * TS + tc] = B[tr * N + tc];
        __syncthreads();
        A += TS;
        B += TS * N;
        #pragma unroll
        for (int d = 0; d < TS; ++d) acc += As[tr * TS + d] * Bs[d * TS + tc];
        __syncthreads();
    }
    C[tr * N + tc] = alpha * acc + beta * C[tr * N + tc];
}


// ============================================================
// 4. 1D REGISTER TILING (each thread: TM = 8 outputs in a column)
// ============================================================
// How it works: block tile 64 x 64, K step 8, 512 threads. Thread (tr, tc)
//   owns C rows tr*8 .. tr*8+7 of column tc. Per k: ONE Bs load (kept in a
//   register) is reused for 8 FMAs with 8 As values.
// Memory: shared loads per FMA: 2 -> ~1.1.
// Advantages: first real use of registers as the innermost cache.
// Disadvantages: the As loads are still one per FMA.

template <int BM, int BN, int BK, int TM>
__global__ void __launch_bounds__((BM * BN) / TM)
sgemm_1d_tile(int M, int N, int K, float alpha, const float* __restrict__ A,
              const float* __restrict__ B, float beta, float* __restrict__ C)
{
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    const int tc = threadIdx.x % BN, tr = threadIdx.x / BN;
    const int innerColA = threadIdx.x % BK, innerRowA = threadIdx.x / BK;
    const int innerColB = threadIdx.x % BN, innerRowB = threadIdx.x / BN;
    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    float res[TM] = {0.0f};
    for (int bk = 0; bk < K; bk += BK) {
        As[innerRowA * BK + innerColA] = A[innerRowA * K + innerColA];
        Bs[innerRowB * BN + innerColB] = B[innerRowB * N + innerColB];
        __syncthreads();
        A += BK;
        B += BK * N;
        #pragma unroll
        for (int dot = 0; dot < BK; ++dot) {
            const float b = Bs[dot * BN + tc];
            #pragma unroll
            for (int r = 0; r < TM; ++r) res[r] += As[(tr * TM + r) * BK + dot] * b;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < TM; ++r)
        C[(tr * TM + r) * N + tc] = alpha * res[r] + beta * C[(tr * TM + r) * N + tc];
}


// ============================================================
// 5. 2D REGISTER TILING (each thread: an 8 x 8 outer product)
// ============================================================
// How it works: block tile 128 x 128, K step 8, 256 threads (16 x 16), each
//   computing an 8 x 8 sub-tile. Per k: load 8 As values (regM) and 8 Bs
//   values (regN) into registers, then 64 FMAs = their OUTER PRODUCT.
// Memory: shared loads per FMA: 16 / 64 = 0.25. Arithmetic intensity of the
//   block tile vs global: 128*128*2 FLOPs per (128+128) floats per k.
// Disadvantages: scalar global and shared loads; As reads by column of a
//   row-major tile (strided).

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN))
sgemm_2d_tile(int M, int N, int K, float alpha, const float* __restrict__ A,
              const float* __restrict__ B, float beta, float* __restrict__ C)
{
    constexpr int NT = (BM * BN) / (TM * TN);
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    const int tc = threadIdx.x % (BN / TN), tr = threadIdx.x / (BN / TN);
    const int innerRowA = threadIdx.x / BK, innerColA = threadIdx.x % BK;
    constexpr int strideA = NT / BK;
    const int innerRowB = threadIdx.x / BN, innerColB = threadIdx.x % BN;
    constexpr int strideB = NT / BN;
    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    float res[TM * TN] = {0.0f};
    float regM[TM], regN[TN];
    for (int bk = 0; bk < K; bk += BK) {
        #pragma unroll
        for (int off = 0; off < BM; off += strideA)
            As[(innerRowA + off) * BK + innerColA] = A[(innerRowA + off) * K + innerColA];
        #pragma unroll
        for (int off = 0; off < BK; off += strideB)
            Bs[(innerRowB + off) * BN + innerColB] = B[(innerRowB + off) * N + innerColB];
        __syncthreads();
        A += BK;
        B += BK * N;
        #pragma unroll
        for (int dot = 0; dot < BK; ++dot) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) regM[i] = As[(tr * TM + i) * BK + dot];
            #pragma unroll
            for (int j = 0; j < TN; ++j) regN[j] = Bs[dot * BN + tc * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) res[i * TN + j] += regM[i] * regN[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            float& c = C[(tr * TM + i) * N + tc * TN + j];
            c = alpha * res[i * TN + j] + beta * c;
        }
}


// ============================================================
// 6. + float4 LOADS / STORES, A TRANSPOSED IN SHARED MEMORY
// ============================================================
// How it works: as 5, but:
//   - global loads of A and B and the C load/store use float4 (128-bit):
//     4x fewer load instructions;
//   - the A tile is stored TRANSPOSED (As[k][m]) while loading, so the
//     8 regM values of a thread are CONSECUTIVE in shared memory
//     (vectorizable, and the compute loop reads rows of both tiles).
// Advantages: fewer instructions on the critical path; ~70-80% of cuBLAS.
// Disadvantages: the transposing store has bank conflicts (4 scalar
//   stores per float4); no explicit warp-level locality yet.

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN))
sgemm_vectorized(int M, int N, int K, float alpha, const float* __restrict__ A,
                 const float* __restrict__ B, float beta, float* __restrict__ C)
{
    __shared__ float As[BK * BM];                                 // transposed: As[k][m]
    __shared__ float Bs[BK * BN];
    const int tc = threadIdx.x % (BN / TN), tr = threadIdx.x / (BN / TN);
    const int innerRowA = threadIdx.x / (BK / 4), innerColA = threadIdx.x % (BK / 4);
    const int innerRowB = threadIdx.x / (BN / 4), innerColB = threadIdx.x % (BN / 4);
    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    float res[TM * TN] = {0.0f};
    float regM[TM], regN[TN];
    for (int bk = 0; bk < K; bk += BK) {
        const float4 a = reinterpret_cast<const float4*>(&A[innerRowA * K + innerColA * 4])[0];
        As[(innerColA * 4 + 0) * BM + innerRowA] = a.x;
        As[(innerColA * 4 + 1) * BM + innerRowA] = a.y;
        As[(innerColA * 4 + 2) * BM + innerRowA] = a.z;
        As[(innerColA * 4 + 3) * BM + innerRowA] = a.w;
        reinterpret_cast<float4*>(&Bs[innerRowB * BN + innerColB * 4])[0] =
            reinterpret_cast<const float4*>(&B[innerRowB * N + innerColB * 4])[0];
        __syncthreads();
        A += BK;
        B += BK * N;
        #pragma unroll
        for (int dot = 0; dot < BK; ++dot) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) regM[i] = As[dot * BM + tr * TM + i];
            #pragma unroll
            for (int j = 0; j < TN; ++j) regN[j] = Bs[dot * BN + tc * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) res[i * TN + j] += regM[i] * regN[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; j += 4) {
            float4* cp = reinterpret_cast<float4*>(&C[(tr * TM + i) * N + tc * TN + j]);
            float4 c = cp[0];
            c.x = alpha * res[i * TN + j + 0] + beta * c.x;
            c.y = alpha * res[i * TN + j + 1] + beta * c.y;
            c.z = alpha * res[i * TN + j + 2] + beta * c.z;
            c.w = alpha * res[i * TN + j + 3] + beta * c.w;
            cp[0] = c;
        }
}


// ============================================================
// 7 / 8. WARPTILING (+ DOUBLE BUFFERING)
// ============================================================
// How it works: three explicit levels:
//   block tile  BM x BN = 128 x 128   (4 warps, 128 threads)
//   warp tile   WM x WN = 64 x 64     (each warp: one quarter of the block tile)
//   thread tile = WMITER x WNITER sub-tiles of TM x TN = 1 x 4 sub-tiles of 8 x 4
//   A warp's 32 threads cover a 64 x 16 "warp sub-tile"; the warp repeats it
//   WNITER = 4 times along N. Consequences:
//     - a warp reads a compact region of shared memory (fewer bank conflicts,
//       better register reuse) — this is how the hardware schedules, and how
//       Tensor Core kernels are organized (mma works per warp);
//     - parameters map directly to the hardware hierarchy (SM -> warp -> thread).
//   DOUBLE = true: two shared-memory buffers. While the warps compute on
//   buffer (t & 1), the global loads of tile t+1 are already in flight into
//   REGISTERS; after the compute they are stored to buffer ((t+1) & 1).
//   One __syncthreads per k-step instead of two; load latency hidden by math.
// Advantages: ~85-95% of cuBLAS FP32 on most GPUs.
// Disadvantages: many parameters that must agree (static_asserts below);
//   register pressure (128 accumulators per thread); DOUBLE doubles the smem.

template <int BM, int BN, int BK, int WM, int WN, int WNITER, int TM, int TN, int NT, bool DOUBLE>
__global__ void __launch_bounds__(NT)
sgemm_warptile(int M, int N, int K, float alpha, const float* __restrict__ A,
               const float* __restrict__ B, float beta, float* __restrict__ C)
{
    constexpr int WMITER = (WM * WN) / (32 * TM * TN * WNITER);
    constexpr int WSUBM = WM / WMITER;
    constexpr int WSUBN = WN / WNITER;
    constexpr int rowStrideA = (NT * 4) / BK;
    constexpr int rowStrideB = NT / (BN / 4);
    constexpr int NBUF = DOUBLE ? 2 : 1;
    static_assert((BM / WM) * (BN / WN) == NT / 32, "one warp per warp tile");
    static_assert((WSUBM / TM) * (WSUBN / TN) == 32, "32 threads per warp sub-tile");
    static_assert(BM % rowStrideA == 0 && BK % rowStrideB == 0, "load loops must tile evenly");

    __shared__ float As[NBUF][BK * BM];                           // transposed
    __shared__ float Bs[NBUF][BK * BN];

    const int warpIdx = threadIdx.x / 32;
    const int warpCol = warpIdx % (BN / WN), warpRow = warpIdx / (BN / WN);
    const int lane = threadIdx.x % 32;
    const int tColW = lane % (WSUBN / TN), tRowW = lane / (WSUBN / TN);
    const int innerRowA = threadIdx.x / (BK / 4), innerColA = threadIdx.x % (BK / 4);
    const int innerRowB = threadIdx.x / (BN / 4), innerColB = threadIdx.x % (BN / 4);

    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += (blockIdx.y * BM + warpRow * WM) * N + blockIdx.x * BN + warpCol * WN;

    float res[WMITER * TM * WNITER * TN] = {0.0f};
    float regM[WMITER * TM], regN[WNITER * TN];
    float4 ra[BM / rowStrideA], rb[BK / rowStrideB];              // register staging (DOUBLE)

    auto gload = [&](int bk) {
        #pragma unroll
        for (int q = 0; q < BM / rowStrideA; ++q)
            ra[q] = reinterpret_cast<const float4*>(&A[(innerRowA + q * rowStrideA) * K + bk + innerColA * 4])[0];
        #pragma unroll
        for (int q = 0; q < BK / rowStrideB; ++q)
            rb[q] = reinterpret_cast<const float4*>(&B[(static_cast<size_t>(bk) + innerRowB + q * rowStrideB) * N + innerColB * 4])[0];
    };
    auto sstore = [&](int buf) {
        #pragma unroll
        for (int q = 0; q < BM / rowStrideA; ++q) {
            const int r = innerRowA + q * rowStrideA;
            As[buf][(innerColA * 4 + 0) * BM + r] = ra[q].x;
            As[buf][(innerColA * 4 + 1) * BM + r] = ra[q].y;
            As[buf][(innerColA * 4 + 2) * BM + r] = ra[q].z;
            As[buf][(innerColA * 4 + 3) * BM + r] = ra[q].w;
        }
        #pragma unroll
        for (int q = 0; q < BK / rowStrideB; ++q)
            reinterpret_cast<float4*>(&Bs[buf][(innerRowB + q * rowStrideB) * BN + innerColB * 4])[0] = rb[q];
    };
    auto compute = [&](int buf) {
        #pragma unroll
        for (int dot = 0; dot < BK; ++dot) {
            #pragma unroll
            for (int wm = 0; wm < WMITER; ++wm)
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    regM[wm * TM + i] = As[buf][dot * BM + warpRow * WM + wm * WSUBM + tRowW * TM + i];
            #pragma unroll
            for (int wn = 0; wn < WNITER; ++wn)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    regN[wn * TN + j] = Bs[buf][dot * BN + warpCol * WN + wn * WSUBN + tColW * TN + j];
            #pragma unroll
            for (int wm = 0; wm < WMITER; ++wm)
                #pragma unroll
                for (int wn = 0; wn < WNITER; ++wn)
                    #pragma unroll
                    for (int i = 0; i < TM; ++i)
                        #pragma unroll
                        for (int j = 0; j < TN; ++j)
                            res[(wm * TM + i) * (WNITER * TN) + wn * TN + j] += regM[wm * TM + i] * regN[wn * TN + j];
        }
    };

    if (DOUBLE) {
        gload(0);
        sstore(0);
        __syncthreads();
        const int tiles = K / BK;
        for (int t = 0; t < tiles; ++t) {
            if (t + 1 < tiles) gload((t + 1) * BK);              // in flight during the math
            compute(t & 1);
            if (t + 1 < tiles) sstore((t + 1) & 1);              // the other buffer: last read at t-1
            __syncthreads();
        }
    } else {
        for (int bk = 0; bk < K; bk += BK) {
            gload(bk);
            sstore(0);
            __syncthreads();
            compute(0);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int wm = 0; wm < WMITER; ++wm)
        #pragma unroll
        for (int wn = 0; wn < WNITER; ++wn) {
            float* Cw = C + (wm * WSUBM) * N + wn * WSUBN;
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; j += 4) {
                    float4* cp = reinterpret_cast<float4*>(&Cw[(tRowW * TM + i) * N + tColW * TN + j]);
                    float4 c = cp[0];
                    const int r = (wm * TM + i) * (WNITER * TN) + wn * TN + j;
                    c.x = alpha * res[r + 0] + beta * c.x;
                    c.y = alpha * res[r + 1] + beta * c.y;
                    c.z = alpha * res[r + 2] + beta * c.z;
                    c.w = alpha * res[r + 3] + beta * c.w;
                    cp[0] = c;
                }
        }
}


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
    const int iterations = one_ms > 200.0f ? 2 : (one_ms > 20.0f ? 5 : 20);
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

static double max_rel_err(const std::vector<float>& got, const std::vector<float>& ref)
{
    double maxref = 0, maxdiff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        maxref = std::max(maxref, static_cast<double>(std::fabs(ref[i])));
        maxdiff = std::max(maxdiff, static_cast<double>(std::fabs(got[i] - ref[i])));
    }
    return maxdiff / std::max(maxref, 1e-30);
}


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int MAXS = 4096;
    const float alpha = 1.0f, beta = 0.0f;

    int dev = 0, numSMs = 0, clockKHz = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, dev);
    // FP32 peak ~ SMs x 128 FP32 lanes x 2 FLOP x clock (128 lanes/SM on Ampere/Ada/Hopper consumer parts;
    // A100 has 64 -> this estimate is 2x too high there).
    const double peak = numSMs * 128.0 * 2.0 * clockKHz * 1e3 / 1e9;
    std::printf("GPU: %s, %d SMs, ~%.0f GFLOPS FP32 peak (estimate)\n\n", prop.name, numSMs, peak);

    const size_t maxElems = static_cast<size_t>(MAXS) * MAXS;
    std::vector<float> hA(maxElems), hB(maxElems);
    uint32_t s = 2024u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return ((s >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f; };
    for (auto& v : hA) v = rnd();
    for (auto& v : hB) v = rnd();

    float *dA, *dB, *dC, *dRef;
    CUDA_CHECK(cudaMalloc(&dA, maxElems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, maxElems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, maxElems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dRef, maxElems * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), maxElems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), maxElems * sizeof(float), cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    int M = 0, N = 0, K = 0;                                      // current size (captured by reference)

    // Row-major C = A B is column-major C^T = B^T A^T: swap the operands.
    auto cublas_fp32 = [&]() {
        CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB, N, dA, K, &beta, dC, N));
    };
    auto cublas_tf32 = [&]() {
        CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB, N, dA, K, &beta, dC, N));
    };

    auto k1 = [&]() { sgemm_naive<<<dim3(M / 32, N / 32), dim3(32, 32)>>>(M, N, K, alpha, dA, dB, beta, dC); };
    auto k2 = [&]() { sgemm_coalesced<<<dim3(M / 32, N / 32), 1024>>>(M, N, K, alpha, dA, dB, beta, dC); };
    auto k3 = [&]() { sgemm_smem<<<dim3(M / TS, N / TS), TS * TS>>>(M, N, K, alpha, dA, dB, beta, dC); };
    auto k4 = [&]() { sgemm_1d_tile<64, 64, 8, 8><<<dim3(N / 64, M / 64), 512>>>(M, N, K, alpha, dA, dB, beta, dC); };
    auto k5 = [&]() { sgemm_2d_tile<128, 128, 8, 8, 8><<<dim3(N / 128, M / 128), 256>>>(M, N, K, alpha, dA, dB, beta, dC); };
    auto k6 = [&]() { sgemm_vectorized<128, 128, 8, 8, 8><<<dim3(N / 128, M / 128), 256>>>(M, N, K, alpha, dA, dB, beta, dC); };
    auto k7 = [&]() { sgemm_warptile<128, 128, 16, 64, 64, 4, 8, 4, 128, false><<<dim3(N / 128, M / 128), 128>>>(M, N, K, alpha, dA, dB, beta, dC); };
    auto k8 = [&]() { sgemm_warptile<128, 128, 16, 64, 64, 4, 8, 4, 128, true ><<<dim3(N / 128, M / 128), 128>>>(M, N, K, alpha, dA, dB, beta, dC); };

    struct Strategy { const char* name; std::function<void()> run; bool in_sweep; double tol; };
    const std::vector<Strategy> strategies = {
        {"1. Naive (threadIdx.x -> row)",            k1, false, 1e-5},
        {"2. Coalesced (threadIdx.x -> column)",     k2, false, 1e-5},
        {"3. Shared-memory tiling 32x32",            k3, true,  1e-5},
        {"4. 1D register tiling (TM=8)",             k4, false, 1e-5},
        {"5. 2D register tiling (8x8)",              k5, true,  1e-5},
        {"6. + float4, A transposed in smem",        k6, true,  1e-5},
        {"7. Warptiling",                            k7, true,  1e-5},
        {"8. + double buffering",                    k8, true,  1e-5},
        {"9. cuBLAS SGEMM (FP32)",                   cublas_fp32, true, 1e-5},
        {"9b. cuBLAS TF32 Tensor Cores",             cublas_tf32, true, 5e-3},
    };

    bool all_ok = true;

    // ---------------- 4096^3: the main table ----------------
    M = N = K = MAXS;
    const double flops = 2.0 * M * N * K;
    std::vector<float> ref(static_cast<size_t>(M) * N), got(static_cast<size_t>(M) * N);
    cublas_fp32();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(ref.data(), dC, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    {   // 11. spot-check cuBLAS itself against a CPU double dot product
        double worst = 0;
        for (int q = 0; q < 64; ++q) {
            const int i = (q * 977) % M, j = (q * 1291 + 7) % N;
            double acc = 0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(hA[static_cast<size_t>(i) * K + k]) * hB[static_cast<size_t>(k) * N + j];
            worst = std::max(worst, std::fabs(acc - ref[static_cast<size_t>(i) * N + j]) / (1.0 + std::fabs(acc)));
        }
        std::printf("cuBLAS vs CPU double (64 samples): max rel err %.2e %s\n\n", worst, worst < 1e-4 ? "OK" : "!!");
        all_ok = all_ok && worst < 1e-4;
    }
    const float ms_cublas = benchmark(cublas_fp32);

    std::printf("M = N = K = %d  (%.1f GFLOP)\n", MAXS, flops / 1e9);
    std::printf("%-40s %10s %10s %10s %12s\n", "Strategy", "ms", "GFLOPS", "% cuBLAS", "max rel err");
    std::printf("%s\n", std::string(88, '-').c_str());
    for (const Strategy& st : strategies) {
        CUDA_CHECK(cudaMemset(dC, 0, got.size() * sizeof(float)));
        st.run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), dC, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const double err = max_rel_err(got, ref);
        const bool ok = err < st.tol;
        all_ok = all_ok && ok;
        const float ms = benchmark(st.run);
        std::printf("%-40s %10.3f %10.0f %9.1f%% %12.2e %s\n", st.name, ms, flops / (ms * 1e-3) / 1e9,
                    100.0 * ms_cublas / ms, err, ok ? "OK" : "!!");
    }

    // ---------------- 10. Size sweep ----------------
    std::printf("\n10. Size sweep (GFLOPS)\n%-40s", "Strategy");
    const int sizes[3] = {1024, 2048, 4096};
    for (int sz : sizes) std::printf(" %10d", sz);
    std::printf("\n%s\n", std::string(73, '-').c_str());
    for (const Strategy& st : strategies) {
        if (!st.in_sweep) continue;
        std::printf("%-40s", st.name);
        for (int sz : sizes) {
            M = N = K = sz;
            // the sub-matrices reuse the first sz*sz elements of the buffers (still valid random matrices)
            const float ms = benchmark(st.run);
            std::printf(" %10.0f", 2.0 * sz * sz * static_cast<double>(sz) / (ms * 1e-3) / 1e9);
        }
        std::printf("\n");
    }

    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC)); CUDA_CHECK(cudaFree(dRef));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SGEMM
// ============================================================================
//
//  #   | Strategy                 | Reuse level added                 | smem loads / FMA | Typical % cuBLAS | Key idea
//  ----+--------------------------+-----------------------------------+------------------+------------------+-------------------------------
//  1   | naive                    | none                              | — (2 global)     | ~1%              | the definition
//  2   | coalesced                | none (L1/L2 only)                 | — (2 global)     | ~5-8%            | threadIdx.x -> contiguous dim
//  3   | smem tiling 32x32        | block tile in shared memory       | 2                | ~10-15%          | global traffic / 32
//  4   | 1D register tile         | 8 outputs per thread              | ~1.1             | ~30-40%          | a register reused 8x
//  5   | 2D register tile         | 8x8 outer product per thread      | 0.25             | ~55-65%          | outer product in registers
//  6   | + float4, A^T in smem    | fewer instructions                | 0.25 (vector)    | ~70-80%          | 128-bit memory ops
//  7   | warptiling               | warp-level locality               | 0.25             | ~80-90%          | block -> warp -> thread
//  8   | + double buffering       | latency hiding                    | 0.25             | ~85-95%          | prefetch tile t+1 during t
//  9   | cuBLAS FP32              | (all of the above, tuned)         | —                | 100%             | the target
//  9b  | cuBLAS TF32              | TENSOR CORES                      | —                | several x        | next file: WMMA / mma.sync
//  10  | size sweep               | small sizes = too few blocks      | —                | —                | waves / occupancy
//  11  | accuracy                 | summation order, TF32 = 10-bit    | —                | —                | FP32 ~1e-6, TF32 ~1e-3
//
//  THE LESSONS:
//    1. GEMM is compute-bound only through REUSE: every level of the memory
//       hierarchy (smem block tile, register thread tile) multiplies the
//       FLOPs per byte of the level above.
//    2. Coalescing first (free 5x), then shared-memory tiling, then REGISTER
//       tiling — the biggest single step is the outer product in registers.
//    3. Count instructions, not just bytes: float4 and transposed tiles cut
//       load instructions; the FMA pipe must stay busy.
//    4. Organize by the hardware: warp tiles (the unit of scheduling and of
//       Tensor Core mma), and double buffering to overlap loads with math.
//    5. Small matrices do not fill the GPU (few 128x128 tiles): split-K /
//       stream-K exist for that.
//    6. FP32 SIMT tops out at the FP32 peak; Tensor Cores (TF32/FP16/BF16/FP8)
//       are 8-30x more — that is the next file.
// ============================================================================
