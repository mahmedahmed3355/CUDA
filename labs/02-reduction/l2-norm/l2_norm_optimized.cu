// ============================================================================
//  L2 NORM — OPTIMIZATION STRATEGIES (Map + Reduce + finalize)
// ============================================================================
//  out = sqrt( x[0]^2 + x[1]^2 + ... + x[N-1]^2 )
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo l2_norm_optimized.cu -lcublas -o l2norm
//  Run:     ./l2norm
//
//  Where it is used: gradient-norm clipping (every LLM training step),
//  L2 normalization of embeddings (cosine similarity), RMSNorm, weight decay
//  monitoring, residual norms in solvers (convergence checks).
//
//  It is "dot(x, x) + sqrt", so everything from the Dot Product file applies
//  (fusion, FMA, accumulators). What is NEW:
//
//    1. OVERFLOW AND UNDERFLOW. Squaring doubles the exponent:
//         x = 1e20  ->  x^2 = 1e40  > FLT_MAX (3.4e38)  -> inf   (norm = inf)
//         x = 1e-25 ->  x^2 = 1e-50 < smallest float      -> 0     (norm = 0)
//       The real norm (1e20 * something, 1e-25 * something) is perfectly
//       representable. The naive formula fails because of the INTERMEDIATE.
//       Three fixes: two-pass scaling (4), one-pass running scale like BLAS
//       snrm2 (5), or accumulate squares in FP64 (6). The table has two
//       columns that run every full-array strategy on huge and tiny data.
//
//    2. A FINALIZE STEP (sqrt, or scale * sqrt) after the reduction: it lives
//       in the last block of the second pass, never on the host.
//
//    3. MULTI-TENSOR NORM. Gradient clipping needs ONE norm over HUNDREDS of
//       tensors of different sizes. One launch per tensor = launch-bound.
//       One launch over a table of (pointer, size) chunks = bandwidth-bound.
//
//    4. NO HOST SYNC IN THE CLIP. "if norm > max: grads *= max / norm" must
//       read the norm ON THE GPU. Copying it to the host (PyTorch .item())
//       stalls the pipeline every step.
//
//    5. ROW-WISE NORMALIZE (x / ||x|| per row): reduce, then map with the
//       result — the second read of the row comes from L2 cache.
//
//  Strategy list:
//     0. Bandwidth reference (cudaMemcpy D2D)
//     1. Unfused: square kernel -> temp -> sum kernel -> sqrt   (what NOT to do)
//     2. Fused sum of squares + sqrt in the finishing block      (the default)
//     3. float4 + 4 accumulators
//     4. Overflow-safe, two passes: absmax, then sum((x/max)^2)
//     5. Overflow-safe, one pass: running (scale, ssq) like BLAS snrm2
//     6. Overflow-safe: FP64 accumulation of squares
//     7. cuBLAS cublasSnrm2 (device pointer mode)
//     8. Multi-tensor global norm: (a) one launch per tensor, (b) one launch
//     9. Gradient clipping: (a) host sync on the norm, (b) norm stays on GPU
//    10. Row-wise L2 normalize, one warp per row
//    11. FP16 input, FP32 accumulation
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
// SHARED HELPERS
// ============================================================

__device__ __forceinline__ float warp_reduce_sum(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(FULL_MASK, v, o);
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v)            // thread 0
{
    __shared__ float ws[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    v = (threadIdx.x < BLOCK / 32) ? ws[lane] : 0.0f;
    if (warp == 0) v = warp_reduce_sum(v);
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v)            // thread 0
{
    __shared__ float ws[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(FULL_MASK, v, o));
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    v = (threadIdx.x < BLOCK / 32) ? ws[lane] : 0.0f;                 // |x| >= 0: identity 0 is fine
    if (warp == 0) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(FULL_MASK, v, o));
    }
    return v;
}

__device__ __forceinline__ double block_reduce_sum_d(double v)        // thread 0
{
    __shared__ double ws[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(FULL_MASK, v, o);
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    v = (threadIdx.x < BLOCK / 32) ? ws[lane] : 0.0;
    if (warp == 0) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(FULL_MASK, v, o);
    }
    return v;
}

// Finishing kernels (ONE block). The finalize step (sqrt) happens here, on the GPU.
__global__ void __launch_bounds__(BLOCK)
finish_sqrt(const float* __restrict__ partial, float* __restrict__ out, int g)
{
    float s = 0.0f;
    for (int i = threadIdx.x; i < g; i += BLOCK) s += partial[i];
    s = block_reduce_sum(s);
    if (threadIdx.x == 0) out[0] = sqrtf(s);
}

__global__ void __launch_bounds__(BLOCK)
finish_sum(const float* __restrict__ partial, float* __restrict__ out, int g)
{
    float s = 0.0f;
    for (int i = threadIdx.x; i < g; i += BLOCK) s += partial[i];
    s = block_reduce_sum(s);
    if (threadIdx.x == 0) out[0] = s;
}


// ============================================================
// 0. BANDWIDTH REFERENCE
// ============================================================
// A norm READS 4N bytes. Compare GB/s with the copy.


// ============================================================
// 1. UNFUSED: SQUARE KERNEL -> TEMP -> SUM KERNEL -> SQRT
// ============================================================
// What:   P[i] = x[i]^2 to memory, then a grid-stride sum, then sqrt.
// Memory optimization: none — read 4N, write 4N, read 4N = 12N bytes.
// Use when: never (it is "torch.sum(x * x).sqrt()" without a fused kernel).
// Why it is here: 3x the bytes of the fused version.
//
// Advantages:
//   - Built from generic pieces.
// Disadvantages:
//   - 3x traffic, N-element temp, 3 launches; overflows like 2.

__global__ void __launch_bounds__(BLOCK)
square_kernel(const float* __restrict__ x, float* __restrict__ p, int n)
{
    const int stride = BLOCK * gridDim.x;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride) p[i] = x[i] * x[i];
}

__global__ void __launch_bounds__(BLOCK)
sum_kernel(const float* __restrict__ p, float* __restrict__ partial, int n)
{
    const int stride = BLOCK * gridDim.x;
    float s = 0.0f;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride) s += p[i];
    s = block_reduce_sum(s);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}


// ============================================================
// 2. FUSED SUM OF SQUARES + SQRT IN THE FINISHING BLOCK — THE DEFAULT
// ============================================================
// What:   grid-stride loop with s = fmaf(x, x, s); block reduce -> partials;
//   finish_sqrt sums the partials and takes the sqrt on the GPU.
// Memory optimization: FUSION — squares never stored: 4N bytes; the finalize
//   costs nothing (one sqrt in one thread).
// Use when: data is known to be in a safe range (|x| between ~1e-18 and
//   ~1e18): activations, normalized weights, most gradients.
// Why sqrt on the GPU: the next kernel (normalize, clip) can read the norm
//   directly; no copy to the host.
//
// Advantages:
//   - Fastest simple version; deterministic.
// Disadvantages:
//   - Overflows to inf for huge values, underflows to 0 for tiny ones.

__global__ void __launch_bounds__(BLOCK)
sumsq_kernel(const float* __restrict__ x, float* __restrict__ partial, int n)
{
    const int stride = BLOCK * gridDim.x;
    float s = 0.0f;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride) {
        const float v = x[i];
        s = fmaf(v, v, s);
    }
    s = block_reduce_sum(s);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}


// ============================================================
// 3. float4 + 4 ACCUMULATORS
// ============================================================
// What:   16-byte loads, four independent FMA chains, scalar tail.
// Memory optimization: fewer load instructions, ILP, slightly smaller error.
// Use when: aligned FP32 on big GPUs.
//
// Advantages:
//   - Fewest instructions.
// Disadvantages:
//   - Alignment + tail; same overflow behaviour as 2.

__global__ void __launch_bounds__(BLOCK)
sumsq_float4(const float* __restrict__ x, float* __restrict__ partial, int n)
{
    const float4* x4     = reinterpret_cast<const float4*>(x);
    const int     count  = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int v = tid; v < count; v += stride) {
        const float4 a = x4[v];
        s0 = fmaf(a.x, a.x, s0); s1 = fmaf(a.y, a.y, s1);
        s2 = fmaf(a.z, a.z, s2); s3 = fmaf(a.w, a.w, s3);
    }
    const int t = count * 4 + tid;
    if (t < n) s0 = fmaf(x[t], x[t], s0);

    const float s = block_reduce_sum((s0 + s1) + (s2 + s3));
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}


// ============================================================
// 4. OVERFLOW-SAFE, TWO PASSES: absmax, then sum((x / max)^2)
// ============================================================
// What:   pass 1: m = max|x| (the Max file, with fabsf).
//         pass 2: s = sum( (x * (1/m))^2 )  — every term is <= 1.
//         result: m * sqrt(s).
//   The scale m stays in device memory; pass 2 reads it (no host round trip).
// Memory optimization: reads the data TWICE (8N bytes) -> ~2x slower than 2.
// Use when: values may be huge or tiny and you want the simplest safe code.
// Why it works: x/m is in [-1, 1], so squares cannot overflow; and the sum of
//   N terms <= N cannot overflow either. Tiny values are scaled UP by 1/m.
//
// Advantages:
//   - Simple, exact-range safe, deterministic.
// Disadvantages:
//   - 2 reads of the data (2x bytes), 4 launches.
//   - If m is itself tiny (denormal), 1/m can overflow: handled by m == 0 only.

__global__ void __launch_bounds__(BLOCK)
absmax_kernel(const float* __restrict__ x, float* __restrict__ partial, int n)
{
    const int stride = BLOCK * gridDim.x;
    float m = 0.0f;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride) m = fmaxf(m, fabsf(x[i]));
    m = block_reduce_max(m);
    if (threadIdx.x == 0) partial[blockIdx.x] = m;
}

__global__ void __launch_bounds__(BLOCK)
finish_max(const float* __restrict__ partial, float* __restrict__ out, int g)
{
    float m = 0.0f;
    for (int i = threadIdx.x; i < g; i += BLOCK) m = fmaxf(m, partial[i]);
    m = block_reduce_max(m);
    if (threadIdx.x == 0) out[0] = m;
}

__global__ void __launch_bounds__(BLOCK)
sumsq_scaled(const float* __restrict__ x, const float* __restrict__ scale,
             float* __restrict__ partial, int n)
{
    const float m   = *scale;                          // read from device memory
    const float inv = (m > 0.0f) ? 1.0f / m : 0.0f;
    const int stride = BLOCK * gridDim.x;
    float s = 0.0f;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride) {
        const float v = x[i] * inv;
        s = fmaf(v, v, s);
    }
    s = block_reduce_sum(s);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

__global__ void __launch_bounds__(BLOCK)
finish_scaled(const float* __restrict__ partial, const float* __restrict__ scale,
              float* __restrict__ out, int g)
{
    float s = 0.0f;
    for (int i = threadIdx.x; i < g; i += BLOCK) s += partial[i];
    s = block_reduce_sum(s);
    if (threadIdx.x == 0) out[0] = (*scale) * sqrtf(s);
}


// ============================================================
// 5. OVERFLOW-SAFE, ONE PASS: RUNNING (scale, ssq) — like BLAS snrm2
// ============================================================
// What:   each thread keeps a pair (scale, ssq) with  norm^2 = scale^2 * ssq:
//     for each a = |x|:
//       if a > scale:  ssq = 1 + ssq * (scale/a)^2;  scale = a     (rescale)
//       else:          ssq += (a/scale)^2
//   Pairs from different threads are MERGED by rescaling to the larger scale:
//     s = max(s1, s2);  q = q1*(s1/s)^2 + q2*(s2/s)^2
//   Result: scale * sqrt(ssq).
// Memory optimization: ONE read (4N) and still overflow-safe.
// Use when: unknown range and you cannot afford two reads (long vectors).
// Why: a struct reduction again (like ArgMax): the state is a pair, and the
//   merge rule is associative (up to rounding).
//
// Advantages:
//   - One read, safe range, deterministic.
// Disadvantages:
//   - A division per element (ALU heavier; still hidden on most GPUs);
//     two values per shuffle; more complex code.

__device__ __forceinline__ void ssq_update(float& scale, float& ssq, float x)
{
    const float a = fabsf(x);
    if (a > scale) {
        const float r = scale / a;
        ssq   = 1.0f + ssq * r * r;
        scale = a;
    } else if (a > 0.0f) {
        const float r = a / scale;
        ssq = fmaf(r, r, ssq);
    }
}

__device__ __forceinline__ void ssq_merge(float& s, float& q, float s2, float q2)
{
    if (s2 > s) {
        const float r = s / s2;
        q = q2 + q * r * r;
        s = s2;
    } else if (s2 > 0.0f) {
        const float r = s2 / s;
        q = fmaf(q2 * r, r, q);
    }
}

__device__ __forceinline__ void block_reduce_ssq(float& s, float& q)   // thread 0
{
    __shared__ float ws[BLOCK / 32], wq[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        ssq_merge(s, q, __shfl_down_sync(FULL_MASK, s, o), __shfl_down_sync(FULL_MASK, q, o));
    if (lane == 0) { ws[warp] = s; wq[warp] = q; }
    __syncthreads();
    if (threadIdx.x < BLOCK / 32) { s = ws[lane]; q = wq[lane]; } else { s = 0.0f; q = 0.0f; }
    if (warp == 0) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            ssq_merge(s, q, __shfl_down_sync(FULL_MASK, s, o), __shfl_down_sync(FULL_MASK, q, o));
    }
}

__global__ void __launch_bounds__(BLOCK)
nrm2_onepass(const float* __restrict__ x, float* __restrict__ ps, float* __restrict__ pq, int n)
{
    const int stride = BLOCK * gridDim.x;
    float s = 0.0f, q = 0.0f;                          // identity: (0, 0)
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride) ssq_update(s, q, x[i]);
    block_reduce_ssq(s, q);
    if (threadIdx.x == 0) { ps[blockIdx.x] = s; pq[blockIdx.x] = q; }
}

__global__ void __launch_bounds__(BLOCK)
finish_onepass(const float* __restrict__ ps, const float* __restrict__ pq, float* __restrict__ out, int g)
{
    float s = 0.0f, q = 0.0f;
    for (int i = threadIdx.x; i < g; i += BLOCK) ssq_merge(s, q, ps[i], pq[i]);
    block_reduce_ssq(s, q);
    if (threadIdx.x == 0) out[0] = s * sqrtf(q);
}


// ============================================================
// 6. OVERFLOW-SAFE: FP64 ACCUMULATION OF SQUARES
// ============================================================
// What:   square and accumulate in double; sqrt in double; round to float once.
// Memory optimization: same 4N bytes; work moves to the FP64 units.
// Use when: FP32 data on a GPU with fast FP64 (A100/H100), or when simplicity
//   beats speed. For FP32 inputs it is COMPLETELY safe:
//     FLT_MAX^2 = 1.2e77 << DBL_MAX (1.8e308); (1e-45)^2 = 1e-90 >> DBL_MIN.
// Why it may be slow: T4/RTX/L4 run FP64 at 1/32..1/64 rate; one FMA per 4
//   bytes may then be compute-bound. Measure it.
//
// Advantages:
//   - Simplest safe code; most accurate.
// Disadvantages:
//   - FP64 throughput on consumer GPUs; does not help for FP64 inputs.

__global__ void __launch_bounds__(BLOCK)
sumsq_fp64(const float* __restrict__ x, double* __restrict__ partial, int n)
{
    const int stride = BLOCK * gridDim.x;
    double s = 0.0;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride) {
        const double v = x[i];
        s = fma(v, v, s);
    }
    s = block_reduce_sum_d(s);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

__global__ void __launch_bounds__(BLOCK)
finish_sqrt_d(const double* __restrict__ partial, float* __restrict__ out, int g)
{
    double s = 0.0;
    for (int i = threadIdx.x; i < g; i += BLOCK) s += partial[i];
    s = block_reduce_sum_d(s);
    if (threadIdx.x == 0) out[0] = static_cast<float>(sqrt(s));
}


// ============================================================
// 7. cuBLAS cublasSnrm2 (device pointer mode)
// ============================================================
// What:   BLAS level-1 norm. Overflow-safe by specification (it scales).
// Pointer mode: DEVICE, so the call is asynchronous (see the Dot file).
// Use when: one long vector, no fusion needed.
// Note: the safety costs something; compare its time with 2 and 5.


// ============================================================
// 8. MULTI-TENSOR GLOBAL NORM (gradient clipping, part 1)
// ============================================================
// What:   T tensors of different sizes (model parameters); the global norm is
//   sqrt( sum over all tensors of sum(x^2) ).
//   (a) ONE LAUNCH PER TENSOR: for each tensor, sumsq + finish_sum -> d_tsq[t];
//       then finish_sqrt over the T sums. 2T + 1 launches.
//   (b) ONE LAUNCH FOR ALL: the host builds a CHUNK TABLE once
//       (tensor id, start offset) for every CHUNK-sized piece of every tensor.
//       Block b processes chunk b. One launch + one finish.
// Memory optimization: same bytes; (b) removes launch overhead and fills the
//   GPU even when tensors are small (a 4K-element bias would launch 16 blocks
//   on its own and leave the GPU idle).
// Use when: (b) always for "many tensors, one answer" — this is NVIDIA Apex
//   / PyTorch's multi_tensor_apply (used by fused optimizers and clipping).
// Why: with ~5 us per launch, 2T launches for T = 300 tensors is ~3 ms — far
//   more than reading a few hundred MB of gradients on a fast GPU.
//
// Advantages:
//   (b) one launch, full GPU, deterministic (fixed chunk order).
// Disadvantages:
//   (b) needs a chunk table in device memory (built once, reused every step).

struct TensorRef { float* ptr; int size; };
struct Chunk     { int tensor; int start; };
constexpr int CHUNK = 65536;                           // elements per block (256 per thread)

__global__ void __launch_bounds__(BLOCK)
multi_tensor_sumsq(const TensorRef* __restrict__ tensors, const Chunk* __restrict__ chunks,
                   float* __restrict__ partial)
{
    const Chunk     c   = chunks[blockIdx.x];
    const TensorRef t   = tensors[c.tensor];
    const int       end = min(c.start + CHUNK, t.size);
    float s = 0.0f;
    for (int i = c.start + threadIdx.x; i < end; i += BLOCK) {
        const float v = t.ptr[i];
        s = fmaf(v, v, s);
    }
    s = block_reduce_sum(s);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}


// ============================================================
// 9. GRADIENT CLIPPING (part 2): scale every tensor if norm > max_norm
// ============================================================
// What:   g *= min(1, max_norm / (norm + 1e-6)) for every element of every
//   tensor, using the same chunk table (one launch).
//   (a) HOST SYNC: copy the norm to the host, compute the factor on the CPU,
//       pass it as a kernel argument. The cudaMemcpy WAITS for the GPU.
//   (b) DEVICE: the clip kernel reads the norm from device memory and computes
//       the factor itself. No host round trip; the whole step stays queued.
// Memory optimization: (b) removes a GPU->CPU->GPU round trip per step;
//   bytes are the same (read 4M for the norm, read + write 8M for the clip).
// Use when: (b) always. In PyTorch terms: never call .item() on the norm
//   inside the training step; torch.nn.utils.clip_grad_norm_ does it on GPU.
// Why it matters: the sync drains the GPU queue, so the CPU cannot launch the
//   next work ahead of time; with small kernels the GPU then sits idle.
//
// Advantages:
//   (b) no sync; works inside CUDA Graphs.
// Disadvantages:
//   (a) a sync per step.

__global__ void __launch_bounds__(BLOCK)
multi_tensor_scale_host(const TensorRef* __restrict__ tensors, const Chunk* __restrict__ chunks, float factor)
{
    const Chunk     c   = chunks[blockIdx.x];
    const TensorRef t   = tensors[c.tensor];
    const int       end = min(c.start + CHUNK, t.size);
    for (int i = c.start + threadIdx.x; i < end; i += BLOCK) t.ptr[i] *= factor;
}

__global__ void __launch_bounds__(BLOCK)
multi_tensor_clip_device(const TensorRef* __restrict__ tensors, const Chunk* __restrict__ chunks,
                         const float* __restrict__ norm, float max_norm)
{
    const float factor = fminf(1.0f, max_norm / (*norm + 1e-6f));   // every block computes it
    if (factor >= 1.0f) return;                                     // nothing to clip
    const Chunk     c   = chunks[blockIdx.x];
    const TensorRef t   = tensors[c.tensor];
    const int       end = min(c.start + CHUNK, t.size);
    for (int i = c.start + threadIdx.x; i < end; i += BLOCK) t.ptr[i] *= factor;
}


// ============================================================
// 10. ROW-WISE L2 NORMALIZE: y[r] = x[r] / ||x[r]||   (one warp per row)
// ============================================================
// What:   a warp computes the row's sum of squares (float4 + shuffle), then
//   every lane has the result (__shfl_sync broadcast), then the warp reads the
//   row AGAIN and writes x * inv_norm.
// Memory optimization: the second read of a 16 KB row hits L2 (often L1), so
//   DRAM traffic is ~ read 4RC + write 4RC. One launch, no barriers.
// Use when: embedding normalization before cosine similarity / retrieval,
//   per-row norms in losses. This is the skeleton of RMSNorm (next files).
// Why not keep the row in registers: 4096 floats / 32 lanes = 128 registers
//   per lane, too many. For short rows (<= ~1024) keeping them in registers
//   saves the second read entirely (that is what fast LayerNorms do).
//
// Advantages:
//   - Reduce + map fused in one kernel; DRAM bytes ~ one read + one write.
// Disadvantages:
//   - Second read depends on cache; cols % 4 == 0 assumed here.

__global__ void __launch_bounds__(BLOCK)
row_l2_normalize(const float* __restrict__ X, float* __restrict__ Y, int rows, int cols)
{
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5);
    if (row >= rows) return;

    const float4* x4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(row) * cols);
    float4*       y4 = reinterpret_cast<float4*>(Y + static_cast<size_t>(row) * cols);
    const int     c4 = cols / 4;

    float s = 0.0f;
    for (int c = lane; c < c4; c += 32) {
        const float4 a = x4[c];
        s = fmaf(a.x, a.x, s); s = fmaf(a.y, a.y, s);
        s = fmaf(a.z, a.z, s); s = fmaf(a.w, a.w, s);
    }
    s = warp_reduce_sum(s);
    s = __shfl_sync(FULL_MASK, s, 0);                  // broadcast lane 0's total
    const float inv = rsqrtf(fmaxf(s, 1e-24f));        // eps avoids 1/0 on a zero row

    for (int c = lane; c < c4; c += 32) {
        const float4 a = x4[c];                        // second read: from cache
        y4[c] = make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
    }
}


// ============================================================
// 11. FP16 INPUT, FP32 ACCUMULATION
// ============================================================
// What:   half2 loads, convert, square and accumulate in FP32.
// Memory optimization: 2 bytes per element -> ~2x faster.
// Use when: FP16/BF16 gradients or activations.
// Why FP32 is MANDATORY here (not just better): in FP16 a single square
//   overflows for |x| >= 256 (256^2 = 65536 > 65504). Converting first and
//   squaring in FP32 is always safe for FP16 inputs (65504^2 = 4.3e9).
//
// Advantages:
//   - 2x fewer bytes; safe for every FP16 value.
// Disadvantages:
//   - Odd-N tail; the inputs already lost precision.

__global__ void __launch_bounds__(BLOCK)
sumsq_half2(const __half* __restrict__ x, float* __restrict__ partial, int n)
{
    const __half2* x2     = reinterpret_cast<const __half2*>(x);
    const int      pairs  = n / 2;
    const int      tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int      stride = BLOCK * gridDim.x;

    float s0 = 0.0f, s1 = 0.0f;
    for (int v = tid; v < pairs; v += stride) {
        const float2 f = __half22float2(x2[v]);
        s0 = fmaf(f.x, f.x, s0);
        s1 = fmaf(f.y, f.y, s1);
    }
    if (tid == 0 && (n & 1)) { const float t = __half2float(x[n - 1]); s0 = fmaf(t, t, s0); }

    const float s = block_reduce_sum(s0 + s1);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}


// ============================================================
// HOST HELPERS
// ============================================================

static void initialize_data(std::vector<float>& x, float scale)
{
    uint32_t state = 12345u;
    for (float& v : x) {
        state = state * 1664525u + 1013904223u;
        v = scale * (2.0f * ((state >> 8) * (1.0f / 16777216.0f)) - 1.0f);
    }
}

static double cpu_norm(const float* x, size_t n)
{
    long double s = 0.0L;                              // long double: safe for any float input
    for (size_t i = 0; i < n; ++i) s += (long double)x[i] * (long double)x[i];
    return (double)std::sqrt(s);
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

static float read_float(const float* d)
{
    float h = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h, d, sizeof(float), cudaMemcpyDeviceToHost));
    return h;
}

static double rel_err(double got, double ref) { return std::fabs(got - ref) / ref; }

static std::string range_verdict(float got, double ref)
{
    if (std::isinf(got)) return "inf";
    if (got == 0.0f)     return "0";
    if (!std::isfinite(got)) return "NaN";
    return rel_err(got, ref) < 1e-4 ? "OK" : "wrong";
}

struct Result {
    std::string name;
    float       ms;
    double      bytes;
    double      err;
    std::string huge, tiny;     // behaviour on |x| ~ 1e20 and |x| ~ 1e-25
    bool        ok;
};

struct Variant {
    const char* name;
    bool        needs_align16;
    double      bytes_per_elem;
    std::function<void()> run;          // reads *src, writes the norm to d_out
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int    N          = (1 << 24) + 3;
    const int    ROWS       = 4096, COLS = 4096;
    const int    ITERATIONS = 100;
    const double TOLERANCE  = 1e-5;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    const int G_SQ   = occupancy_grid(square_kernel, numSMs);
    const int G_SUM  = occupancy_grid(sum_kernel,    numSMs);
    const int G_SS   = occupancy_grid(sumsq_kernel,  numSMs);
    const int G_F4   = occupancy_grid(sumsq_float4,  numSMs);
    const int G_AM   = occupancy_grid(absmax_kernel, numSMs);
    const int G_SC   = occupancy_grid(sumsq_scaled,  numSMs);
    const int G_OP   = occupancy_grid(nrm2_onepass,  numSMs);
    const int G_F64  = occupancy_grid(sumsq_fp64,    numSMs);
    const int G_HALF = occupancy_grid(sumsq_half2,   numSMs);

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d, values in [-1, 1); range probes scale them by 1e20 and 1e-25\n\n", N);

    // ---------------- Data: normal, huge, tiny ----------------
    std::vector<float> h_x(N), h_huge(N), h_tiny(N);
    initialize_data(h_x, 1.0f);
    initialize_data(h_huge, 1e20f);
    initialize_data(h_tiny, 1e-25f);
    const double ref      = cpu_norm(h_x.data(), N);
    const double ref_huge = cpu_norm(h_huge.data(), N);
    const double ref_tiny = cpu_norm(h_tiny.data(), N);

    const int maxPartials = std::max({G_SUM, G_SS, G_F4, G_AM, G_SC, G_OP, G_F64, G_HALF});

    float *d_x = nullptr, *d_huge = nullptr, *d_tiny = nullptr, *d_tmp = nullptr;
    float *d_pA = nullptr, *d_pB = nullptr, *d_out = nullptr, *d_scale = nullptr;
    double* d_pD = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x,    N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_huge, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tiny, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tmp,  N * sizeof(float)));             // squares (1), copy target, grads
    CUDA_CHECK(cudaMalloc(&d_pA, std::max(maxPartials, N / CHUNK + 512) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pB, maxPartials * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pD, maxPartials * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out,   sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scale, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x,    h_x.data(),    N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_huge, h_huge.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tiny, h_tiny.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    const bool aligned = is_aligned16(d_x) && is_aligned16(d_huge) && is_aligned16(d_tiny);

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE));

    const float* src = d_x;

    std::vector<Variant> variants = {
        {"1. Unfused: square -> sum -> sqrt", false, 12.0, [&]() {
            square_kernel<<<G_SQ, BLOCK>>>(src, d_tmp, N);
            sum_kernel<<<G_SUM, BLOCK>>>(d_tmp, d_pA, N);
            finish_sqrt<<<1, BLOCK>>>(d_pA, d_out, G_SUM); }},
        {"2. Fused sumsq + sqrt on GPU", false, 4.0, [&]() {
            sumsq_kernel<<<G_SS, BLOCK>>>(src, d_pA, N);
            finish_sqrt<<<1, BLOCK>>>(d_pA, d_out, G_SS); }},
        {"3. float4 + 4 accumulators", true, 4.0, [&]() {
            sumsq_float4<<<G_F4, BLOCK>>>(src, d_pA, N);
            finish_sqrt<<<1, BLOCK>>>(d_pA, d_out, G_F4); }},
        {"4. Safe, two passes (absmax, scaled)", false, 8.0, [&]() {
            absmax_kernel<<<G_AM, BLOCK>>>(src, d_pA, N);
            finish_max<<<1, BLOCK>>>(d_pA, d_scale, G_AM);
            sumsq_scaled<<<G_SC, BLOCK>>>(src, d_scale, d_pA, N);
            finish_scaled<<<1, BLOCK>>>(d_pA, d_scale, d_out, G_SC); }},
        {"5. Safe, one pass (scale, ssq)", false, 4.0, [&]() {
            nrm2_onepass<<<G_OP, BLOCK>>>(src, d_pA, d_pB, N);
            finish_onepass<<<1, BLOCK>>>(d_pA, d_pB, d_out, G_OP); }},
        {"6. Safe, FP64 accumulation", false, 4.0, [&]() {
            sumsq_fp64<<<G_F64, BLOCK>>>(src, d_pD, N);
            finish_sqrt_d<<<1, BLOCK>>>(d_pD, d_out, G_F64); }},
        {"7. cuBLAS cublasSnrm2 (device ptr)", false, 4.0, [&]() {
            CUBLAS_CHECK(cublasSnrm2(handle, N, src, 1, d_out)); }},
    };

    std::vector<Result> results;
    results.push_back({"0. Bandwidth reference (memcpy D2D)",
                       benchmark([&]() { CUDA_CHECK(cudaMemcpyAsync(d_tmp, d_x, N * sizeof(float),
                                                                    cudaMemcpyDeviceToDevice)); }, ITERATIONS),
                       8.0 * N, 0.0, "-", "-", true});

    // ---------------- 1-7: full-array norms + range probes ----------------
    for (const Variant& v : variants) {
        if (v.needs_align16 && !aligned) { std::printf("skip %s: not 16-byte aligned\n", v.name); continue; }
        src = d_x;
        fill_nan(d_out, sizeof(float));
        v.run();
        CUDA_KERNEL_CHECK();
        const double err = rel_err(read_float(d_out), ref);
        const float  ms  = benchmark(v.run, ITERATIONS);

        src = d_huge; v.run(); CUDA_KERNEL_CHECK();
        const std::string huge = range_verdict(read_float(d_out), ref_huge);
        src = d_tiny; v.run(); CUDA_KERNEL_CHECK();
        const std::string tiny = range_verdict(read_float(d_out), ref_tiny);
        src = d_x;

        results.push_back({v.name, ms, v.bytes_per_elem * N, err, huge, tiny, err < TOLERANCE});
    }

    // ---------------- 8 + 9: multi-tensor norm and clipping ----------------
    {
        // T "parameter tensors" of different sizes, packed one after another in d_tmp.
        const int T = 64;
        std::vector<TensorRef> h_tensors(T);
        std::vector<Chunk>     h_chunks;
        std::vector<int>       sizes(T);
        size_t offset = 0;
        for (int t = 0; t < T; ++t) {
            sizes[t] = 1024 * (1 + (t * 37) % 128);    // 1K .. 128K elements, mixed
            h_tensors[t] = {d_tmp + offset, sizes[t]};
            for (int s = 0; s < sizes[t]; s += CHUNK) h_chunks.push_back({t, s});
            offset += sizes[t];
        }
        const size_t M = offset;
        const int    numChunks = (int)h_chunks.size();

        TensorRef* d_tensors = nullptr; Chunk* d_chunks = nullptr; float* d_tsq = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tensors, T * sizeof(TensorRef)));
        CUDA_CHECK(cudaMalloc(&d_chunks, numChunks * sizeof(Chunk)));
        CUDA_CHECK(cudaMalloc(&d_tsq, T * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_tensors, h_tensors.data(), T * sizeof(TensorRef), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_chunks, h_chunks.data(), numChunks * sizeof(Chunk), cudaMemcpyHostToDevice));

        auto reset_grads = [&]() { CUDA_CHECK(cudaMemcpy(d_tmp, d_x, M * sizeof(float), cudaMemcpyDeviceToDevice)); };
        const double ref_multi = cpu_norm(h_x.data(), M);
        reset_grads();

        // (a) one launch pair per tensor
        auto run_a = [&]() {
            for (int t = 0; t < T; ++t) {
                const int g = std::min(G_SS, (sizes[t] + BLOCK - 1) / BLOCK);
                sumsq_kernel<<<g, BLOCK>>>(h_tensors[t].ptr, d_pA, sizes[t]);
                finish_sum<<<1, BLOCK>>>(d_pA, d_tsq + t, g);
            }
            finish_sqrt<<<1, BLOCK>>>(d_tsq, d_out, T);
        };
        fill_nan(d_out, sizeof(float));
        run_a(); CUDA_KERNEL_CHECK();
        const double errA = rel_err(read_float(d_out), ref_multi);
        results.push_back({"8a. Multi-tensor: launches per tensor", benchmark(run_a, ITERATIONS),
                           4.0 * M, errA, "-", "-", errA < TOLERANCE});

        // (b) one launch over the chunk table
        auto run_b = [&]() {
            multi_tensor_sumsq<<<numChunks, BLOCK>>>(d_tensors, d_chunks, d_pA);
            finish_sqrt<<<1, BLOCK>>>(d_pA, d_out, numChunks);
        };
        fill_nan(d_out, sizeof(float));
        run_b(); CUDA_KERNEL_CHECK();
        const double errB = rel_err(read_float(d_out), ref_multi);
        results.push_back({"8b. Multi-tensor: one launch (chunks)", benchmark(run_b, ITERATIONS),
                           4.0 * M, errB, "-", "-", errB < TOLERANCE});

        // 9. clip to half the current norm, so clipping is always active
        const float max_norm = static_cast<float>(ref_multi * 0.5);

        auto clip_host = [&]() {
            run_b();
            const float norm   = read_float(d_out);                          // <-- SYNC
            const float factor = std::min(1.0f, max_norm / (norm + 1e-6f));
            multi_tensor_scale_host<<<numChunks, BLOCK>>>(d_tensors, d_chunks, factor);
        };
        auto clip_device = [&]() {
            run_b();
            multi_tensor_clip_device<<<numChunks, BLOCK>>>(d_tensors, d_chunks, d_out, max_norm);
        };

        // Validate: after one clip from fresh gradients, the norm must be ~max_norm.
        auto check_clip = [&](const std::function<void()>& clip) {
            reset_grads();
            clip();
            CUDA_KERNEL_CHECK();
            std::vector<float> g(M);
            CUDA_CHECK(cudaMemcpy(g.data(), d_tmp, M * sizeof(float), cudaMemcpyDeviceToHost));
            return rel_err(cpu_norm(g.data(), M), max_norm);
        };
        const double errH = check_clip(clip_host);
        const double errD = check_clip(clip_device);
        // (timing keeps clipping already-clipped grads: same work, numbers stay finite)
        results.push_back({"9a. Clip: norm copied to host (sync)", benchmark(clip_host, ITERATIONS),
                           12.0 * M, errH, "-", "-", errH < 1e-4});
        results.push_back({"9b. Clip: norm stays on GPU", benchmark(clip_device, ITERATIONS),
                           12.0 * M, errD, "-", "-", errD < 1e-4});

        CUDA_CHECK(cudaFree(d_tensors)); CUDA_CHECK(cudaFree(d_chunks)); CUDA_CHECK(cudaFree(d_tsq));
    }

    // ---------------- 10. Row-wise L2 normalize ----------------
    {
        auto run = [&]() {
            row_l2_normalize<<<(ROWS + BLOCK / 32 - 1) / (BLOCK / 32), BLOCK>>>(d_x, d_tmp, ROWS, COLS);
        };
        fill_nan(d_tmp, (size_t)ROWS * COLS * sizeof(float));
        run(); CUDA_KERNEL_CHECK();
        std::vector<float> y((size_t)ROWS * COLS);
        CUDA_CHECK(cudaMemcpy(y.data(), d_tmp, y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double worst = 0.0;
        for (int r = 0; r < ROWS; ++r) {
            const double nr = cpu_norm(h_x.data() + (size_t)r * COLS, COLS);
            for (int c = 0; c < COLS; ++c) {
                const size_t i = (size_t)r * COLS + c;
                worst = std::max(worst, std::fabs((double)y[i] - h_x[i] / nr));
            }
        }
        const bool ok = std::isfinite(worst) && worst < 1e-6;
        results.push_back({"10. Row L2 normalize, warp per row", benchmark(run, ITERATIONS),
                           8.0 * ROWS * COLS, worst, "-", "-", ok});
    }

    // ---------------- 11. FP16 input ----------------
    {
        std::vector<__half> hh(N);
        std::vector<float>  back(N);
        for (int i = 0; i < N; ++i) { hh[i] = __float2half(h_x[i]); back[i] = __half2float(hh[i]); }
        const double ref_h = cpu_norm(back.data(), N);
        __half* d_h = nullptr;
        CUDA_CHECK(cudaMalloc(&d_h, N * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(d_h, hh.data(), N * sizeof(__half), cudaMemcpyHostToDevice));
        auto run = [&]() {
            sumsq_half2<<<G_HALF, BLOCK>>>(d_h, d_pA, N);
            finish_sqrt<<<1, BLOCK>>>(d_pA, d_out, G_HALF);
        };
        fill_nan(d_out, sizeof(float));
        run(); CUDA_KERNEL_CHECK();
        const double err = rel_err(read_float(d_out), ref_h);
        results.push_back({"11. FP16 input, FP32 accumulate", benchmark(run, ITERATIONS),
                           2.0 * N, err, "-", "-", err < TOLERANCE});
        CUDA_CHECK(cudaFree(d_h));
    }

    // ---------------- Results table ----------------
    float base_ms = 0.0f;
    for (const Result& r : results) if (r.name.rfind("2. ", 0) == 0) base_ms = r.ms;

    std::printf("%-40s %9s %8s %7s %9s %9s %6s %6s  %s\n",
                "Strategy", "ms", "GB/s", "%peak", "vs fused", "error", "1e20", "1e-25", "check");
    std::printf("%s\n", std::string(110, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        const double pct = peakGBs > 0.0 ? 100.0 * gbs / peakGBs : 0.0;
        std::printf("%-40s %9.4f %8.1f %6.1f%% %8.2fx %9.1e %6s %6s  %s\n",
                    r.name.c_str(), r.ms, gbs, pct, base_ms > 0.0f ? base_ms / r.ms : 0.0,
                    r.err, r.huge.c_str(), r.tiny.c_str(), r.ok ? "OK" : "FAIL");
        all_ok = all_ok && r.ok;
    }
    std::printf("\nReference norms: normal %.6f, huge %.6e, tiny %.6e\n", ref, ref_huge, ref_tiny);
    std::printf("(the 1e20 / 1e-25 columns show range behaviour; inf / 0 there is the lesson, not a failure)\n");
    std::printf("%s\n", all_ok ? "All strategies correct on normal data." : "SOME STRATEGIES FAILED.");

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_huge)); CUDA_CHECK(cudaFree(d_tiny));
    CUDA_CHECK(cudaFree(d_tmp)); CUDA_CHECK(cudaFree(d_pA)); CUDA_CHECK(cudaFree(d_pB));
    CUDA_CHECK(cudaFree(d_pD)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_scale));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — L2 NORM
// ============================================================================
//
//  #  | Strategy                 | Key idea                              | Memory optimization              | Bytes  | Huge/tiny safe | Use when
//  ---+--------------------------+---------------------------------------+----------------------------------+--------+----------------+-----------------------------
//  0  | memcpy reference         | —                                     | GB/s ceiling                     | 8N     | —              | always, as the bar
//  1  | unfused square/sum/sqrt  | chained generic kernels               | none: squares stored             | 12N    | no             | never
//  2  | fused sumsq + GPU sqrt   | square in registers, finalize on GPU  | FUSION                           | 4N     | no             | DEFAULT, known-safe range
//  3  | float4 + 4 accumulators  | 16-byte loads, ILP                    | fewer instructions               | 4N     | no             | aligned, big GPUs
//  4  | two-pass scaled          | absmax, then sum((x/m)^2)             | 2 reads                          | 8N     | YES            | simple safe code
//  5  | one-pass (scale, ssq)    | running scale, pair merge (BLAS way)  | 1 read, division per element     | 4N     | YES            | safe + long vectors
//  6  | FP64 accumulation        | double squares and sum                | 1 read, FP64 units               | 4N     | YES (FP32 in)  | fast-FP64 GPUs
//  7  | cuBLAS Snrm2             | library, safe by spec                 | tuned                            | 4N     | YES            | real code, one vector
//  8a | multi-tensor, per tensor | 2T+1 launches                         | launch-bound                     | 4M     | no             | never
//  8b | multi-tensor, chunks     | 1 launch over a (tensor, start) table | full GPU, no launch overhead     | 4M     | no             | grad-norm, fused optimizers
//  9a | clip, host sync          | .item() on the norm                   | GPU->CPU->GPU round trip         | 12M    | —              | never in a training loop
//  9b | clip, norm on GPU        | kernel reads the norm pointer         | no sync, graph-capturable        | 12M    | —              | ALWAYS
//  10 | row L2 normalize         | warp per row: reduce, broadcast, map  | 2nd read from cache              | 8RC    | no             | embeddings, RMSNorm skeleton
//  11 | FP16 in, FP32 accum      | squares in FP32 are mandatory         | 2 bytes per element              | 2N     | (FP16 range)   | mixed precision
//
//  THE LESSONS (what L2 Norm adds):
//    1. Intermediates can overflow even when the answer cannot: x^2 doubles
//       the exponent. Scale (two-pass or running) or widen (FP64).
//    2. The finalize step (sqrt, scale) belongs in the last block, on the GPU.
//    3. Many tensors -> ONE launch over a chunk table (multi_tensor_apply).
//    4. Results that steer the next step (clip factor) stay on the GPU:
//       a host read is a full pipeline sync.
//    5. Reduce-then-map on a row (normalize) = one kernel; the second read is
//       a cache hit. Short rows can stay in registers.
// ============================================================================
