// ============================================================================
//  DOT PRODUCT — OPTIMIZATION STRATEGIES (Map + Reduce)
// ============================================================================
//  out = A[0]*B[0] + A[1]*B[1] + ... + A[N-1]*B[N-1]
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo dot_product_optimized.cu -lcublas -o dot
//  Run:     ./dot
//
//  Where it is used: everywhere. A matrix multiply is many dot products;
//  attention scores are q . k; cosine similarity, projections, the inner loop
//  of every GEMM, CG/GMRES solvers (two dot products per iteration).
//
//  What is NEW compared with Sum:
//
//    1. MAP + REDUCE. Each element is first TRANSFORMED (a*b), then REDUCED.
//       The first lesson of this file: never write the products to memory.
//       Unfused (multiply kernel + sum kernel) moves 16N bytes; fused moves 8N.
//
//    2. TWO INPUT STREAMS. 8 bytes per element (A and B), one FMA. Still
//       memory-bound (0.25 FLOP/byte), and now two arrays must be coalesced
//       and aligned.
//
//    3. FMA. sum = fmaf(a, b, sum) does multiply + add with ONE rounding.
//       Faster (1 instruction) and more accurate. nvcc contracts a*b + s into
//       an FMA by default (--fmad=true); writing fmaf makes it explicit.
//
//    4. ACCURACY BECOMES A DESIGN CHOICE. A dot product has CANCELLATION
//       (positive and negative products), so the error is measured relative to
//       sum(|a*b|) — the standard bound — not to the result itself.
//         - plain FP32 per-thread chains          : error ~ 1e-7 .. 1e-6
//         - Kahan (compensated) summation         : error ~ 1e-8, ~free when memory-bound
//         - FP64 accumulation                     : error ~ 1e-9, slow FP64 units on
//                                                   consumer GPUs (1/32 .. 1/64 rate)
//
//    5. BATCHED DOT PRODUCTS. Many short dot products (one per row) is the
//       common real case (attention, cosine similarity of embeddings).
//
//  Strategy list:
//     0. Bandwidth reference (cudaMemcpy D2D)
//     1. Unfused: multiply kernel -> temp array -> sum kernel   (what NOT to do)
//     2. Fused grid-stride + shuffle, 2 kernels                 (the default)
//     3. Explicit FMA accumulation
//     4. float4 + 4 independent accumulators (ILP)
//     5. Single pass + atomicAdd per block                      (NOT deterministic)
//     6. Single pass, last-block-done                           (deterministic)
//     7. Kahan compensated summation                            (accuracy, ~free)
//     8. FP64 accumulation                                      (accuracy, costs FP64)
//     9. cuBLAS cublasSdot (device pointer mode)                (library reference)
//    10. Batched: one warp per dot product (rows)
//    11. FP16 inputs (half2), FP32 accumulation                 (half the bytes)
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
                         (int)st__, __FILE__, __LINE__);                     \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

#define CUDA_KERNEL_CHECK() CUDA_CHECK(cudaGetLastError())

constexpr int BLOCK = 256;
constexpr unsigned FULL_MASK = 0xffffffffu;

// NOTE on indices: int indices, valid for N well below 2^31.


// ============================================================
// SHARED HELPERS (same as the Sum file)
// ============================================================

__device__ __forceinline__ float warp_reduce_sum(float v)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(FULL_MASK, v, offset);
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v)       // result in thread 0
{
    __shared__ float warp_sums[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    v = (threadIdx.x < BLOCK / 32) ? warp_sums[lane] : 0.0f;
    if (warp == 0) v = warp_reduce_sum(v);
    return v;
}

__device__ __forceinline__ double warp_reduce_sum_d(double v)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(FULL_MASK, v, offset);
    return v;
}

__device__ __forceinline__ double block_reduce_sum_d(double v)
{
    __shared__ double warp_sums[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_reduce_sum_d(v);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    v = (threadIdx.x < BLOCK / 32) ? warp_sums[lane] : 0.0;
    if (warp == 0) v = warp_reduce_sum_d(v);
    return v;
}

// Second pass for FP32 partials (one block, fixed order -> deterministic).
__global__ void __launch_bounds__(BLOCK)
sum_partials(const float* __restrict__ partial, float* __restrict__ out, int g)
{
    float s = 0.0f;
    for (int i = threadIdx.x; i < g; i += BLOCK) s += partial[i];
    s = block_reduce_sum(s);
    if (threadIdx.x == 0) out[0] = s;
}


// ============================================================
// 0. BANDWIDTH REFERENCE
// ============================================================
// A dot product READS 8N bytes (A and B). Compare GB/s with the copy.


// ============================================================
// 1. UNFUSED: MULTIPLY KERNEL + SUM KERNEL
// ============================================================
// What:   kernel 1 writes P[i] = A[i] * B[i] to a temp array; kernel 2 (the
//   grid-stride sum) reduces P; kernel 3 finishes the partials.
// Memory optimization: none — read A, B (8N), write P (4N), read P (4N) = 16N.
// Use when: never. It is what you get by chaining library calls
//   (an element-wise multiply, then a sum) instead of writing one kernel.
// Why it is here: the fused version moves HALF the bytes -> ~2x faster.
//
// Advantages:
//   - Reuses existing building blocks.
// Disadvantages:
//   - 2x the memory traffic, an N-element temp buffer, 3 launches.

__global__ void __launch_bounds__(BLOCK)
mul_kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ P, int n)
{
    const int stride = BLOCK * gridDim.x;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride)
        P[i] = A[i] * B[i];
}

__global__ void __launch_bounds__(BLOCK)
sum_kernel(const float* __restrict__ P, float* __restrict__ out, int n)
{
    const int stride = BLOCK * gridDim.x;
    float s = 0.0f;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride)
        s += P[i];
    s = block_reduce_sum(s);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}


// ============================================================
// 2. FUSED GRID-STRIDE + SHUFFLE (2 kernels) — THE DEFAULT
// ============================================================
// What:   each thread multiplies and accumulates in a register over a
//   grid-stride loop; block_reduce_sum -> G partials; sum_partials finishes.
// Memory optimization: FUSION — the products never touch memory: 8N bytes.
//   Both A and B are read as coalesced streams.
// Use when: the default full-length dot product.
// Why: a Map followed by a Reduce should almost always be ONE kernel: do the
//   map in registers, right before accumulating.
//
// Advantages:
//   - Half the bytes of 1; deterministic (fixed grid, fixed order).
// Disadvantages:
//   - Two launches; one serial FP32 chain per thread.

__global__ void __launch_bounds__(BLOCK)
dot_fused(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ out, int n)
{
    const int stride = BLOCK * gridDim.x;
    float s = 0.0f;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride)
        s += A[i] * B[i];                              // nvcc usually emits an FMA here
    s = block_reduce_sum(s);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}


// ============================================================
// 3. EXPLICIT FMA ACCUMULATION
// ============================================================
// What:   s = fmaf(a, b, s): one instruction, ONE rounding (the product is not
//   rounded before the add).
// Memory optimization: same bytes as 2.
// Use when: always for accumulate-of-products; write it explicitly when the
//   code may be compiled with --fmad=false, or to make the intent clear.
// Why: compare with 2 — usually IDENTICAL speed and bits, because nvcc already
//   contracts a*b + s to an FMA. If they differ, contraction was off.
//   (CPU reference code is often NOT contracted, so CPU vs GPU bits differ
//   by design. That is why validation uses a tolerance.)
//
// Advantages:
//   - Guaranteed single rounding per step; one instruction.
// Disadvantages:
//   - None for a dot product.

__global__ void __launch_bounds__(BLOCK)
dot_fma(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ out, int n)
{
    const int stride = BLOCK * gridDim.x;
    float s = 0.0f;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride)
        s = fmaf(A[i], B[i], s);
    s = block_reduce_sum(s);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}


// ============================================================
// 4. float4 + 4 INDEPENDENT ACCUMULATORS
// ============================================================
// What:   float4 loads from A and B (two 16-byte loads per iteration), one
//   accumulator per lane of the float4 (s0..s3), summed at the end.
//   Scalar tail for N % 4.
// Memory optimization: 4x fewer load instructions on BOTH streams; more bytes
//   in flight. The 4 accumulators are 4 independent FMA chains (ILP): the
//   next FMA does not wait for the previous one.
// Use when: aligned FP32 input; big GPUs where 2/3 are not yet at the limit.
// Why 4 chains: an FMA has ~4 cycles latency; one chain = one FMA per 4
//   cycles per thread. Memory-bound kernels rarely notice; compute-heavier
//   ones (GEMM inner loops) live on this trick. Bonus: 4 shorter chains also
//   accumulate less rounding error (each chain sums 1/4 of the values).
//
// Advantages:
//   - Fewest instructions; ILP; slightly better accuracy.
// Disadvantages:
//   - Alignment check on two pointers + tail.

__global__ void __launch_bounds__(BLOCK)
dot_float4(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ out, int n)
{
    const float4* A4     = reinterpret_cast<const float4*>(A);
    const float4* B4     = reinterpret_cast<const float4*>(B);
    const int     count  = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int v = tid; v < count; v += stride) {
        const float4 a = A4[v];
        const float4 b = B4[v];
        s0 = fmaf(a.x, b.x, s0);
        s1 = fmaf(a.y, b.y, s1);
        s2 = fmaf(a.z, b.z, s2);
        s3 = fmaf(a.w, b.w, s3);
    }
    const int t = count * 4 + tid;                     // scalar tail
    if (t < n) s0 = fmaf(A[t], B[t], s0);

    const float s = block_reduce_sum((s0 + s1) + (s2 + s3));
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}


// ============================================================
// 5. SINGLE PASS + atomicAdd PER BLOCK (not deterministic)
// ============================================================
// What:   the kernel of 4, ending with ONE atomicAdd per block into *out
//   (zeroed first).
// Memory optimization: no partials, no second launch.
// Use when: one launch matters more than repeatable bits.
// Why not deterministic: the block sums are added in a random order, and FP
//   addition is not associative (same as Sum strategy 10).
//
// Advantages:
//   - One kernel, simplest fast version.
// Disadvantages:
//   - Last bits change run to run; needs a memset.

__global__ void __launch_bounds__(BLOCK)
dot_atomic(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ out, int n)
{
    const float4* A4     = reinterpret_cast<const float4*>(A);
    const float4* B4     = reinterpret_cast<const float4*>(B);
    const int     count  = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int v = tid; v < count; v += stride) {
        const float4 a = A4[v], b = B4[v];
        s0 = fmaf(a.x, b.x, s0); s1 = fmaf(a.y, b.y, s1);
        s2 = fmaf(a.z, b.z, s2); s3 = fmaf(a.w, b.w, s3);
    }
    const int t = count * 4 + tid;
    if (t < n) s0 = fmaf(A[t], B[t], s0);

    const float s = block_reduce_sum((s0 + s1) + (s2 + s3));
    if (threadIdx.x == 0) atomicAdd(out, s);
}


// ============================================================
// 6. SINGLE PASS, LAST-BLOCK-DONE (deterministic)
// ============================================================
// What:   same as 5, but each block writes its partial, fences, and bumps a
//   counter; the last block sums the partials in fixed order.
// Memory optimization: one launch, fixed order.
// Use when: one launch AND repeatable bits (libraries, CUDA Graphs, solvers
//   where a dot product decides convergence).
// Why __threadfence: the partial must be visible device-wide before the
//   counter says "done" (see Sum strategy 11).
//
// Advantages:
//   - One kernel + deterministic.
// Disadvantages:
//   - Global counter + partial buffer; memory-ordering subtleties.

__device__ unsigned int g_dot_done = 0;

__global__ void __launch_bounds__(BLOCK)
dot_last_block(const float* __restrict__ A, const float* __restrict__ B,
               float* __restrict__ partial, float* __restrict__ out, int n)
{
    const float4* A4     = reinterpret_cast<const float4*>(A);
    const float4* B4     = reinterpret_cast<const float4*>(B);
    const int     count  = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int v = tid; v < count; v += stride) {
        const float4 a = A4[v], b = B4[v];
        s0 = fmaf(a.x, b.x, s0); s1 = fmaf(a.y, b.y, s1);
        s2 = fmaf(a.z, b.z, s2); s3 = fmaf(a.w, b.w, s3);
    }
    const int t = count * 4 + tid;
    if (t < n) s0 = fmaf(A[t], B[t], s0);

    const float s = block_reduce_sum((s0 + s1) + (s2 + s3));

    __shared__ bool is_last;
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = s;
        __threadfence();
        is_last = (atomicAdd(&g_dot_done, 1u) == gridDim.x - 1);
    }
    __syncthreads();

    if (is_last) {
        const volatile float* p = partial;
        float v = 0.0f;
        for (int b = threadIdx.x; b < (int)gridDim.x; b += BLOCK) v += p[b];
        v = block_reduce_sum(v);
        if (threadIdx.x == 0) { out[0] = v; g_dot_done = 0; }
    }
}


// ============================================================
// 7. KAHAN COMPENSATED SUMMATION
// ============================================================
// What:   each thread keeps a second register c with the rounding error of
//   its running sum and feeds it back into the next step:
//       y = a*b - c;   t = s + y;   c = (t - s) - y;   s = t;
//   (t - s) is what was really added; minus y gives the part that was lost.
//   At the end the thread contributes s - c; blocks combine normally.
// Memory optimization: same bytes as 2. ~4 extra FP instructions per element:
//   FREE in a memory-bound kernel.
// Use when: long dot products where FP32 error matters (solvers, norms of
//   residuals, loss sums) but FP64 is too slow on your GPU.
// Why it must NOT be "optimized": algebraically c is always 0. Compilers with
//   reassociation (-ffast-math on CPUs) delete it. nvcc does not reassociate
//   FP adds, so it survives; keep it out of fast-math code paths.
//
// Advantages:
//   - ~10-100x smaller error for (almost) free.
// Disadvantages:
//   - More registers and instructions (matters only if compute-bound);
//     the cross-thread tree is still plain FP32 (small error, few levels).

__global__ void __launch_bounds__(BLOCK)
dot_kahan(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ out, int n)
{
    const int stride = BLOCK * gridDim.x;
    float s = 0.0f, c = 0.0f;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride) {
        const float y = fmaf(A[i], B[i], -c);          // product minus the old error
        const float t = s + y;
        c = (t - s) - y;                               // what got lost this step
        s = t;
    }
    const float r = block_reduce_sum(s - c);
    if (threadIdx.x == 0) out[blockIdx.x] = r;
}


// ============================================================
// 8. FP64 ACCUMULATION
// ============================================================
// What:   read FP32, multiply-accumulate in double, reduce in double, write a
//   double (rounded to float only at the very end, if needed).
// Memory optimization: same 8N bytes read. The cost moves to the FP64 units:
//   full-rate on A100/H100 (data-center GPUs), only 1/32..1/64 rate on
//   T4 / RTX / L4. On those it may stop being memory-bound.
// Use when: you need the most accurate answer and the GPU has fast FP64, or
//   N is small enough that it does not matter.
// Why compare with 7: on consumer GPUs Kahan gives most of the accuracy at
//   FP32 speed; on data-center GPUs FP64 is simpler and just as fast.
//
// Advantages:
//   - Most accurate; simplest code for accuracy.
// Disadvantages:
//   - Slow FP64 on consumer GPUs; doubles in shared memory and shuffles
//     (2x the register/shuffle cost in the tree).

__global__ void __launch_bounds__(BLOCK)
dot_fp64(const float* __restrict__ A, const float* __restrict__ B, double* __restrict__ out, int n)
{
    const int stride = BLOCK * gridDim.x;
    double s = 0.0;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride)
        s = fma((double)A[i], (double)B[i], s);
    s = block_reduce_sum_d(s);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}

__global__ void __launch_bounds__(BLOCK)
sum_partials_d(const double* __restrict__ partial, double* __restrict__ out, int g)
{
    double s = 0.0;
    for (int i = threadIdx.x; i < g; i += BLOCK) s += partial[i];
    s = block_reduce_sum_d(s);
    if (threadIdx.x == 0) out[0] = s;
}


// ============================================================
// 9. cuBLAS cublasSdot (device pointer mode)
// ============================================================
// What:   the BLAS level-1 dot product.
// The important detail: POINTER MODE.
//   - CUBLAS_POINTER_MODE_HOST (default): the result goes to a HOST variable,
//     so cublasSdot must WAIT for the GPU -> a hidden synchronization in
//     every call. Deadly inside an iterative solver loop.
//   - CUBLAS_POINTER_MODE_DEVICE: the result stays in device memory, the
//     call is asynchronous, the next kernel can read it directly.
// Use when: real code for one long dot product; batched/fused cases need
//   your own kernel (or cublasSgemmStridedBatched for many dots).
//
// Advantages:
//   - Tuned, maintained, standard API.
// Disadvantages:
//   - Cannot be fused with surrounding work; host pointer mode syncs.


// ============================================================
// 10. BATCHED: ONE WARP PER DOT PRODUCT
// ============================================================
// What:   X and Y are [rows x cols]; out[r] = dot(X[r], Y[r]). Each warp owns
//   one row pair: lanes stride over the columns with float4, then a warp
//   shuffle. 8 rows per block. (cols % 4 == 0 assumed here.)
// Memory optimization: each warp reads two contiguous rows with 512-byte
//   coalesced float4 accesses; no shared memory, no __syncthreads, one launch.
// Use when: many short/medium dot products: attention scores for one query
//   against many keys, cosine similarity of embedding pairs, per-sample
//   losses. For very long rows use one block per row (see ArgMax 7b).
// Why not N calls of a full-array kernel: thousands of launches; and a grid of
//   G blocks per dot would be mostly idle for short rows.
//
// Advantages:
//   - One launch for all rows; no barriers; full bandwidth.
// Disadvantages:
//   - Rows must be aligned (cols % 4 == 0 here); one warp per row is slow for
//     very long rows.

__global__ void __launch_bounds__(BLOCK)
dot_batched_warp(const float* __restrict__ X, const float* __restrict__ Y,
                 float* __restrict__ out, int rows, int cols)
{
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5);
    if (row >= rows) return;                           // whole warp leaves together

    const float4* x4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(row) * cols);
    const float4* y4 = reinterpret_cast<const float4*>(Y + static_cast<size_t>(row) * cols);
    float s = 0.0f;
    for (int c = lane; c < cols / 4; c += 32) {
        const float4 a = x4[c], b = y4[c];
        s = fmaf(a.x, b.x, s); s = fmaf(a.y, b.y, s);
        s = fmaf(a.z, b.z, s); s = fmaf(a.w, b.w, s);
    }
    s = warp_reduce_sum(s);
    if (lane == 0) out[row] = s;
}


// ============================================================
// 11. FP16 INPUTS (half2), FP32 ACCUMULATION
// ============================================================
// What:   A and B stored as FP16; load half2 pairs, convert to float, FMA in
//   FP32. Partials finished by sum_partials.
// Memory optimization: 4 bytes per element pair instead of 8 -> ~2x faster.
// Use when: FP16/BF16 data (mixed precision). This is exactly what Tensor
//   Cores do inside a GEMM: FP16 inputs, FP32 accumulator.
// Why FP32 accumulation: __hfma2 in FP16 would round every partial sum to 11
//   bits and overflow past 65504. Store low, accumulate high.
//
// Advantages:
//   - 2x fewer bytes; accuracy limited only by the FP16 inputs themselves.
// Disadvantages:
//   - The inputs already lost precision; odd-N tail.

__global__ void __launch_bounds__(BLOCK)
dot_half2(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ out, int n)
{
    const __half2* A2     = reinterpret_cast<const __half2*>(A);
    const __half2* B2     = reinterpret_cast<const __half2*>(B);
    const int      pairs  = n / 2;
    const int      tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int      stride = BLOCK * gridDim.x;

    float s0 = 0.0f, s1 = 0.0f;
    for (int v = tid; v < pairs; v += stride) {
        const float2 a = __half22float2(A2[v]);
        const float2 b = __half22float2(B2[v]);
        s0 = fmaf(a.x, b.x, s0);
        s1 = fmaf(a.y, b.y, s1);
    }
    if (tid == 0 && (n & 1)) s0 = fmaf(__half2float(A[n - 1]), __half2float(B[n - 1]), s0);

    const float s = block_reduce_sum(s0 + s1);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}


// ============================================================
// HOST HELPERS
// ============================================================

// Values in [-1, 1): products of both signs -> real cancellation.
static void initialize_data(std::vector<float>& x, uint32_t seed)
{
    uint32_t state = seed;
    for (float& v : x) {
        state = state * 1664525u + 1013904223u;
        v = 2.0f * ((state >> 8) * (1.0f / 16777216.0f)) - 1.0f;
    }
}

// Reference in double + the error scale sum(|a*b|).
static void cpu_dot(const float* a, const float* b, int n, double& dot, double& abs_sum)
{
    dot = 0.0; abs_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double p = (double)a[i] * (double)b[i];
        dot += p; abs_sum += std::fabs(p);
    }
}

static bool is_aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

template <typename Launcher>
static float benchmark(Launcher launch, int iterations)
{
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < 3; ++i) launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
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

template <typename Kernel>
static int occupancy_grid(Kernel kernel, int numSMs)
{
    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, kernel, BLOCK, 0));
    return std::max(1, numSMs * perSM);
}

static void fill_nan(void* p, size_t bytes) { CUDA_CHECK(cudaMemset(p, 0xFF, bytes)); }

static uint64_t double_bits(double d) { uint64_t u; std::memcpy(&u, &d, sizeof(u)); return u; }

struct Result {
    std::string name;
    float       ms;
    double      bytes;
    double      err;            // |gpu - ref| / sum(|a*b|)
    bool        deterministic;
    bool        ok;
};

// run(): one full dot product. read(): the result on the host (as double).
struct Variant {
    const char* name;
    bool        needs_align16;
    std::function<void()>   run;
    std::function<double()> read;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int    N          = (1 << 24) + 3;
    const int    ROWS       = 4096, COLS = 4096;       // batched test reuses the same arrays
    const int    ITERATIONS = 100;
    const double TOLERANCE  = 1e-5;                    // relative to sum(|a*b|)

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    const int G_MUL  = occupancy_grid(mul_kernel,     numSMs);
    const int G_SUM  = occupancy_grid(sum_kernel,     numSMs);
    const int G_FUS  = occupancy_grid(dot_fused,      numSMs);
    const int G_FMA  = occupancy_grid(dot_fma,        numSMs);
    const int G_F4   = occupancy_grid(dot_float4,     numSMs);
    const int G_ATM  = occupancy_grid(dot_atomic,     numSMs);
    const int G_LAST = occupancy_grid(dot_last_block, numSMs);
    const int G_KAH  = occupancy_grid(dot_kahan,      numSMs);
    const int G_F64  = occupancy_grid(dot_fp64,       numSMs);
    const int G_HALF = occupancy_grid(dot_half2,      numSMs);

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d (N %% 4 = %d), values in [-1, 1)\n\n", N, N % 4);

    // ---------------- Data ----------------
    std::vector<float> h_A(N), h_B(N);
    initialize_data(h_A, 12345u);
    initialize_data(h_B, 67890u);
    double ref = 0.0, abs_sum = 0.0;
    cpu_dot(h_A.data(), h_B.data(), N, ref, abs_sum);

    const int maxPartials = std::max({G_SUM, G_FUS, G_FMA, G_F4, G_LAST, G_KAH, G_F64, G_HALF});

    float  *d_A = nullptr, *d_B = nullptr, *d_P = nullptr, *d_part = nullptr, *d_out = nullptr, *d_rows = nullptr;
    double *d_part_d = nullptr, *d_out_d = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_P, N * sizeof(float)));                 // temp (unfused) and memcpy target
    CUDA_CHECK(cudaMalloc(&d_part, maxPartials * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part_d, maxPartials * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out_d, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_rows, ROWS * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    const bool aligned = is_aligned16(d_A) && is_aligned16(d_B);

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE));   // async result

    auto read_f = [&]() { float h = 0.0f; CUDA_CHECK(cudaMemcpy(&h, d_out, sizeof(float), cudaMemcpyDeviceToHost)); return (double)h; };
    auto read_d = [&]() { double h = 0.0; CUDA_CHECK(cudaMemcpy(&h, d_out_d, sizeof(double), cudaMemcpyDeviceToHost)); return h; };

    std::vector<Variant> variants = {
        {"1. Unfused: mul kernel + sum kernel", false,
            [&]() { mul_kernel<<<G_MUL, BLOCK>>>(d_A, d_B, d_P, N);
                    sum_kernel<<<G_SUM, BLOCK>>>(d_P, d_part, N);
                    sum_partials<<<1, BLOCK>>>(d_part, d_out, G_SUM); }, read_f},
        {"2. Fused grid-stride, 2 kernels", false,
            [&]() { dot_fused<<<G_FUS, BLOCK>>>(d_A, d_B, d_part, N);
                    sum_partials<<<1, BLOCK>>>(d_part, d_out, G_FUS); }, read_f},
        {"3. Explicit fmaf", false,
            [&]() { dot_fma<<<G_FMA, BLOCK>>>(d_A, d_B, d_part, N);
                    sum_partials<<<1, BLOCK>>>(d_part, d_out, G_FMA); }, read_f},
        {"4. float4 + 4 accumulators", true,
            [&]() { dot_float4<<<G_F4, BLOCK>>>(d_A, d_B, d_part, N);
                    sum_partials<<<1, BLOCK>>>(d_part, d_out, G_F4); }, read_f},
        {"5. Single pass + atomicAdd", true,
            [&]() { CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(float)));
                    dot_atomic<<<G_ATM, BLOCK>>>(d_A, d_B, d_out, N); }, read_f},
        {"6. Single pass, last-block-done", true,
            [&]() { dot_last_block<<<G_LAST, BLOCK>>>(d_A, d_B, d_part, d_out, N); }, read_f},
        {"7. Kahan compensated", false,
            [&]() { dot_kahan<<<G_KAH, BLOCK>>>(d_A, d_B, d_part, N);
                    sum_partials<<<1, BLOCK>>>(d_part, d_out, G_KAH); }, read_f},
        {"8. FP64 accumulation", false,
            [&]() { dot_fp64<<<G_F64, BLOCK>>>(d_A, d_B, d_part_d, N);
                    sum_partials_d<<<1, BLOCK>>>(d_part_d, d_out_d, G_F64); }, read_d},
        {"9. cuBLAS cublasSdot (device ptr)", false,
            [&]() { CUBLAS_CHECK(cublasSdot(handle, N, d_A, 1, d_B, 1, d_out)); }, read_f},
    };

    std::vector<Result> results;
    const double fp32Bytes = 8.0 * N;

    results.push_back({"0. Bandwidth reference (memcpy D2D)",
                       benchmark([&]() { CUDA_CHECK(cudaMemcpyAsync(d_P, d_A, N * sizeof(float),
                                                                    cudaMemcpyDeviceToDevice)); }, ITERATIONS),
                       8.0 * N, 0.0, true, true});

    for (const Variant& v : variants) {
        if (v.needs_align16 && !aligned) { std::printf("skip %s: not 16-byte aligned\n", v.name); continue; }
        fill_nan(d_out, sizeof(float)); fill_nan(d_out_d, sizeof(double));
        fill_nan(d_part, maxPartials * sizeof(float)); fill_nan(d_part_d, maxPartials * sizeof(double));
        v.run();
        CUDA_KERNEL_CHECK();
        const double first = v.read();
        bool same = true;
        for (int r = 0; r < 5; ++r) { v.run(); same = same && (double_bits(v.read()) == double_bits(first)); }
        const double err = std::fabs(first - ref) / abs_sum;
        const bool   ok  = std::isfinite(first) && err < TOLERANCE;
        const double bytes = (v.name[0] == '1') ? 16.0 * N : fp32Bytes;   // unfused moves 16N
        results.push_back({v.name, benchmark(v.run, ITERATIONS), bytes, err, same, ok});
    }

    // ---------------- 10. Batched: one warp per row ----------------
    {
        std::vector<double> ref_rows(ROWS), abs_rows(ROWS);
        for (int r = 0; r < ROWS; ++r)
            cpu_dot(h_A.data() + (size_t)r * COLS, h_B.data() + (size_t)r * COLS, COLS, ref_rows[r], abs_rows[r]);

        auto run = [&]() {
            dot_batched_warp<<<(ROWS + BLOCK / 32 - 1) / (BLOCK / 32), BLOCK>>>(d_A, d_B, d_rows, ROWS, COLS);
        };
        fill_nan(d_rows, ROWS * sizeof(float));
        run();
        CUDA_KERNEL_CHECK();
        std::vector<float> got(ROWS);
        CUDA_CHECK(cudaMemcpy(got.data(), d_rows, ROWS * sizeof(float), cudaMemcpyDeviceToHost));
        double worst = 0.0;
        for (int r = 0; r < ROWS; ++r)
            worst = std::max(worst, std::fabs((double)got[r] - ref_rows[r]) / abs_rows[r]);
        const bool ok = std::isfinite(worst) && worst < TOLERANCE;
        results.push_back({"10. Batched: warp per row (4096x4096)", benchmark(run, ITERATIONS),
                           8.0 * ROWS * COLS, worst, true, ok});
    }

    // ---------------- 11. FP16 inputs ----------------
    {
        std::vector<__half> hA(N), hB(N);
        std::vector<float>  fA(N), fB(N);
        for (int i = 0; i < N; ++i) {
            hA[i] = __float2half(h_A[i]); fA[i] = __half2float(hA[i]);
            hB[i] = __float2half(h_B[i]); fB[i] = __half2float(hB[i]);
        }
        double ref_h = 0.0, abs_h = 0.0;
        cpu_dot(fA.data(), fB.data(), N, ref_h, abs_h);       // reference of the FP16 data itself

        __half *dA = nullptr, *dB = nullptr;
        CUDA_CHECK(cudaMalloc(&dA, N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dB, N * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), N * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), N * sizeof(__half), cudaMemcpyHostToDevice));

        auto run = [&]() {
            dot_half2<<<G_HALF, BLOCK>>>(dA, dB, d_part, N);
            sum_partials<<<1, BLOCK>>>(d_part, d_out, G_HALF);
        };
        fill_nan(d_out, sizeof(float));
        run();
        CUDA_KERNEL_CHECK();
        const double first = read_f();
        bool same = true;
        for (int r = 0; r < 5; ++r) { run(); same = same && (double_bits(read_f()) == double_bits(first)); }
        const double err = std::fabs(first - ref_h) / abs_h;
        const bool   ok  = std::isfinite(first) && err < TOLERANCE;
        results.push_back({"11. FP16 inputs, FP32 accumulate", benchmark(run, ITERATIONS), 4.0 * N, err, same, ok});
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB));
    }

    // ---------------- Results table ----------------
    float base_ms = 0.0f;
    for (const Result& r : results) if (r.name.rfind("1. ", 0) == 0) base_ms = r.ms;

    std::printf("%-40s %9s %8s %7s %10s %10s %5s  %s\n",
                "Strategy", "ms", "GB/s", "%peak", "vs unfused", "error", "same", "check");
    std::printf("%s\n", std::string(102, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        const double pct = peakGBs > 0.0 ? 100.0 * gbs / peakGBs : 0.0;
        std::printf("%-40s %9.4f %8.1f %6.1f%% %9.2fx %10.1e %5s  %s\n",
                    r.name.c_str(), r.ms, gbs, pct, base_ms > 0.0f ? base_ms / r.ms : 0.0,
                    r.err, r.deterministic ? "yes" : "NO", r.ok ? "OK" : "FAIL");
        all_ok = all_ok && r.ok;
    }
    std::printf("\nCPU double reference = %.9f   (sum |a*b| = %.3f; error column is relative to it)\n",
                ref, abs_sum);
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B)); CUDA_CHECK(cudaFree(d_P));
    CUDA_CHECK(cudaFree(d_part)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_part_d)); CUDA_CHECK(cudaFree(d_out_d)); CUDA_CHECK(cudaFree(d_rows));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — DOT PRODUCT
// ============================================================================
//
//  #  | Strategy                | Key idea                               | Memory optimization              | Bytes | Launch | Determ. | Accuracy | Use when
//  ---+-------------------------+----------------------------------------+----------------------------------+-------+--------+---------+----------+--------------------------
//  0  | memcpy reference        | —                                      | GB/s ceiling                     | 8N    | 1      | —       | —        | always, as the bar
//  1  | unfused mul + sum       | chain two library-style kernels        | none: products go to memory      | 16N   | 3      | yes     | FP32     | never
//  2  | fused grid-stride       | multiply in registers, then reduce     | FUSION: products never stored    | 8N    | 2      | yes     | FP32     | DEFAULT
//  3  | explicit fmaf           | one rounding per step                  | same as 2                        | 8N    | 2      | yes     | FP32+    | always write it
//  4  | float4 + 4 accumulators | 16-byte loads, 4 independent chains    | fewer instructions, ILP          | 8N    | 2      | yes     | FP32+    | aligned, big GPUs
//  5  | single pass + atomic    | one atomicAdd per block                | no partials, no 2nd launch       | 8N    | 1      | NO      | FP32     | 1 launch, bits don't matter
//  6  | last-block-done         | fence + counter, fixed order           | 1 launch, fixed order            | 8N    | 1      | yes     | FP32     | 1 launch + same bits
//  7  | Kahan                   | carry the lost low bits                | same bytes, ~4 extra FLOPs (free)| 8N    | 2      | yes     | ~FP64    | accuracy on consumer GPUs
//  8  | FP64 accumulation       | double FMA and tree                    | same bytes, slow FP64 units      | 8N    | 2      | yes     | FP64     | accuracy on A100/H100
//  9  | cuBLAS Sdot             | library; POINTER_MODE_DEVICE = no sync | tuned                            | 8N    | ≥1     | yes     | FP32     | real code, one long dot
//  10 | batched, warp per row   | one warp per dot, float4, shuffle      | coalesced rows, 1 launch         | 8RC   | 1      | yes     | FP32     | many short dots (attention)
//  11 | FP16 in, FP32 accum     | Tensor-Core rule: low in, high accum   | 4 bytes per pair instead of 8    | 4N    | 2      | yes     | FP32*    | mixed precision
//
//  * accuracy of FP32 accumulation of the FP16-rounded inputs.
//
//  THE LESSONS (what Dot Product adds):
//    1. Map + Reduce = ONE kernel. Do the map in registers right before the
//       accumulate. Never materialize the intermediate array (16N -> 8N).
//    2. FMA: one instruction, one rounding. Independent accumulators = ILP.
//    3. Measure error against sum(|a*b|), not against the result: cancellation
//       makes relative-to-result errors meaningless.
//    4. Accuracy is a design choice: FP32 < Kahan (free) <= FP64 (costly on
//       consumer GPUs). Choose per GPU and per use.
//    5. Libraries have hidden syncs: cuBLAS host pointer mode waits for the GPU.
//    6. Many small reductions: one warp (or block) per reduction, one launch.
// ============================================================================
