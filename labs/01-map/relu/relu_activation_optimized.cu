// ============================================================================
//  ReLU ACTIVATION — OPTIMIZATION STRATEGIES (Map / Transformation pattern)
// ============================================================================
//  Y[i] = max(0, X[i])
//
//  Build:   nvcc -O3 -arch=native -lineinfo relu_activation_optimized.cu -o relu
//  Run:     ./relu
//
//  THE ONE FACT THAT DECIDES EVERYTHING FOR ReLU:
//    Per element (FP32): read 4 bytes, ONE max instruction, write 4 bytes.
//    Arithmetic intensity ~ 1 op / 8 bytes  ->  strongly MEMORY-BOUND.
//    So the speed limit is DRAM bandwidth, and only three things really matter:
//      1. Coalescing  (reach full bandwidth)          -> strategies 1..13 all have it
//      2. Fusion      (fewer bytes per useful result) -> strategy 9
//      3. Precision   (fewer bytes per element)       -> strategies 12, 13
//    Everything else (float4, unrolling, launch bounds, cache hints) is
//    "try it and measure": small gains on some GPUs, none on others.
//
//  Strategy list:
//     0. Copy reference (cudaMemcpy D2D)       -> the speed limit for ReLU
//     1. Baseline: one thread per element
//     2. const + __restrict__
//     3. Grid-stride loop
//     4. Grid-stride + __launch_bounds__
//     5. Grid-stride + manual unroll x4 (loads first)
//     6. float4 + separate scalar tail kernel
//     7. float4 + grid-stride + unroll x4
//     8. float4 + grid-stride + scalar tail in one kernel
//     9. Kernel fusion: scale + ReLU (2 kernels vs 1 fused)
//    10. Read-only data path (__ldg)                  [new]
//    11. Cache policy: streaming loads / stores       [new]
//    12. FP16 (half2)                                 [new]
//    13. BF16 (bfloat162)                             [new]
//
//  Fixes compared with the first version:
//    - Output buffer is filled with NaN before EVERY variant, so a variant
//      that forgets to write some elements now FAILS instead of passing
//      with the previous variant's results.
//    - Grid-stride grid size comes from the occupancy API (fills any GPU),
//      not a hard-coded 128 blocks.
//    - Every variant prints time, GB/s, % of peak bandwidth, speed-up.
//    - Tail handling is tested on many small sizes (1, 3, 5, 255, 257, ...).
//    - float4 variants are used only after a 16-byte alignment check.
//    - The comparison table is inside a comment (it broke compilation before).
//    - The unused solve() / relu_baseline_aligned section was removed.
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

// ============================================================
// CUDA ERROR CHECKING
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

#define CUDA_KERNEL_CHECK() CUDA_CHECK(cudaGetLastError())

// NOTE on indices: kernels use int indices. Valid for N well below 2^31
// (expressions like i + 3 * stride must not overflow). Use size_t / int64
// indices if you need larger arrays.

// NOTE on NaN: fmaxf(0, NaN) returns 0 (fmaxf ignores a NaN operand), while
// PyTorch's ReLU propagates NaN. Choose the semantics your application needs.

// NOTE on in-place ReLU (X == Y): common in deep learning. The kernels below
// mark X and Y __restrict__ (no overlap). In-place use breaks that promise;
// write a separate kernel without __restrict__ for in-place ReLU.


// ============================================================
// 0. COPY REFERENCE (cudaMemcpy device -> device)
// ============================================================
// What:   no kernel; copy N floats from X to Y with cudaMemcpyAsync.
// Memory optimization: none — this IS the memory limit.
// Why it is here: ReLU moves exactly the same bytes as a copy (read 4, write 4).
//   No ReLU kernel can be meaningfully faster than this copy. When a variant
//   reaches ~ the copy's GB/s, stop optimizing the kernel.
// Use when: always, as the "speed of light" line of every memory-bound benchmark.


// ============================================================
// 1. BASELINE: ONE THREAD PER ELEMENT
// ============================================================
// What:   one thread reads one float and writes one float.
// Memory optimization: COALESCING — lane k of a warp reads X[base + k], so a
//   warp reads 32 consecutive floats = 128 bytes = full 32-byte sectors.
// Use when: always as the reference; for ReLU it is usually already at the limit.
// Why:    simplest code, fewest instructions, the compiler handles the rest.
//
// Advantages:
//   - Simple implementation, easy to debug and validate.
//   - Fully coalesced: neighbouring threads access neighbouring elements.
//   - Very low per-thread work and register use → high occupancy.
// Disadvantages:
//   - Needs enough threads to cover the input (grid grows with N).
//   - Does not reuse threads for multiple elements.

__global__ void relu_baseline(const float* X, float* Y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        Y[idx] = fmaxf(0.0f, X[idx]);       // branch-free: one max instruction
    }
}


// ============================================================
// 2. CONST + RESTRICT
// ============================================================
// What:   const: the kernel does not modify X.
//         __restrict__: promise that X and Y do not overlap.
// Memory optimization: READ-ONLY / ALIASING information. The compiler may
//   reorder loads and stores and route loads of X through the read-only
//   (non-coherent) cache path.
// Use when: always, as a habit, when pointers really do not overlap.
// Why:    it costs nothing; sometimes it changes the generated code.
//
// Advantages:
//   - Better compiler alias analysis, more freedom in instruction scheduling.
//   - Documents the memory-access assumptions.
// Disadvantages:
//   - No guaranteed speed-up; often identical machine code for ReLU.
//   - A false non-aliasing promise (e.g. in-place call) is undefined behaviour.

__global__ void relu_restrict(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        Y[idx] = fmaxf(0.0f, X[idx]);
    }
}


// ============================================================
// 3. GRID-STRIDE LOOP
// ============================================================
// What:   a fixed grid (sized to fill the GPU) loops over the data:
//         idx, idx + stride, idx + 2*stride, ...
// Memory optimization: none new — still coalesced in every iteration.
// Use when: N is unknown or huge, or you want to control the number of blocks
//   (e.g. to share the GPU, or to amortize per-block setup in other patterns).
// Why:    flexible work distribution; the base for coarsening and unrolling.
//
// Advantages:
//   - Works for any N with a fixed grid size.
//   - Fewer blocks to schedule; reusable structure for later optimizations.
// Disadvantages:
//   - Loop-control instructions per element.
//   - A badly chosen grid size can under-fill the GPU (hence the occupancy API).
//   - Does not increase memory bandwidth by itself.

__global__ void relu_grid_stride(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) {
        Y[i] = fmaxf(0.0f, X[i]);
    }
}


// ============================================================
// 4. GRID-STRIDE + LAUNCH BOUNDS
// ============================================================
// What:   __launch_bounds__(256, 2): at most 256 threads per block; ask the
//         compiler to fit at least 2 blocks per SM (a register budget hint).
// Memory optimization: indirect — higher possible occupancy means more loads
//   in flight to hide DRAM latency.
// Use when: a kernel uses many registers and occupancy is limited by them.
// Why:    for ReLU registers are already tiny, so expect NO change. Kept to
//   learn the tool and to see "same SASS, same time".
//
// Advantages:
//   - Guides register allocation toward a target occupancy.
// Disadvantages:
//   - Not a runtime occupancy guarantee.
//   - Too tight a budget causes register spilling.
//   - Results depend on architecture and kernel.

__global__ __launch_bounds__(256, 2)
void relu_launch_bounds(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) {
        Y[i] = fmaxf(0.0f, X[i]);
    }
}


// ============================================================
// 5. GRID-STRIDE + MANUAL UNROLL x4 (LOADS FIRST)
// ============================================================
// What:   each iteration handles 4 elements, one stride apart.
//         CHANGE: all 4 loads are issued before any store, so 4 independent
//         memory requests are in flight per thread (real ILP). In the first
//         version loads and stores alternated.
// Memory optimization: MEMORY-LEVEL PARALLELISM (more outstanding loads per
//   thread); still coalesced (each of the 4 accesses is warp-contiguous).
// Use when: the GPU needs more bytes in flight than occupancy alone provides
//   (high-bandwidth GPUs such as A100 / H100), or few blocks are resident.
// Why:    on small GPUs (T4) the baseline already saturates DRAM → little gain.
//
// Advantages:
//   - Less loop overhead; more independent loads in flight.
// Disadvantages:
//   - More registers, larger code, possibly lower occupancy.
//   - Little or no benefit once bandwidth is saturated.

__global__ void relu_unroll4(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    int i = idx;
    for (; i + 3 * stride < N; i += 4 * stride) {
        const float a = X[i];                        // 1. issue all loads
        const float b = X[i + stride];
        const float c = X[i + 2 * stride];
        const float d = X[i + 3 * stride];
        Y[i]              = fmaxf(0.0f, a);          // 2. then all stores
        Y[i + stride]     = fmaxf(0.0f, b);
        Y[i + 2 * stride] = fmaxf(0.0f, c);
        Y[i + 3 * stride] = fmaxf(0.0f, d);
    }
    for (; i < N; i += stride) {                     // remainder
        Y[i] = fmaxf(0.0f, X[i]);
    }
}


// ============================================================
// SCALAR TAIL KERNEL (used by the float4 variants 6, 7, 10, 11)
// ============================================================
// Handles the last N % 4 elements (at most 3) that do not form a full float4.

__global__ void relu_tail(const float* __restrict__ X, float* __restrict__ Y, int start, int N)
{
    const int i = start + threadIdx.x;
    if (i < N) {
        Y[i] = fmaxf(0.0f, X[i]);
    }
}


// ============================================================
// 6. FLOAT4 VECTOR LOAD / STORE (+ separate tail kernel)
// ============================================================
// What:   each thread loads one float4 (16 bytes), applies max to 4 lanes,
//         stores one float4. count = number of float4 vectors (N / 4).
// Memory optimization: VECTORIZED ACCESS + ALIGNMENT — 4x fewer load/store
//   instructions; requires 16-byte aligned X and Y (cudaMalloc guarantees it,
//   an offset pointer such as d_X + 1 does not).
// Use when: instruction issue limits a memory-bound kernel, or on GPUs where
//   each thread must move more bytes to saturate DRAM.
// Why:    same bytes moved as the baseline, so on many GPUs the gain is small.
//
// Advantages:
//   - Fewer memory instructions, 4 elements per thread.
// Disadvantages:
//   - Needs 16-byte alignment and tail handling (extra launch here).
//   - Does NOT reduce the number of bytes transferred.

__global__ void relu_float4(const float4* __restrict__ X, float4* __restrict__ Y, int count)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        const float4 x = X[idx];
        Y[idx] = make_float4(fmaxf(0.0f, x.x), fmaxf(0.0f, x.y),
                             fmaxf(0.0f, x.z), fmaxf(0.0f, x.w));
    }
}


// ============================================================
// 7. FLOAT4 + GRID-STRIDE + UNROLL x4 (LOADS FIRST)
// ============================================================
// What:   up to 4 float4 = 16 floats per thread per iteration, loads first.
// Memory optimization: VECTORIZED ACCESS + MEMORY-LEVEL PARALLELISM.
// Use when: high-bandwidth GPUs where the plain float4 version is below
//   the copy reference.
// Why:    combines the two "more bytes in flight" techniques.
//
// Advantages:
//   - Many independent 16-byte loads in flight; less loop overhead.
// Disadvantages:
//   - Highest register pressure of the FP32 variants; more complex indexing.
//   - Usually no gain once bandwidth is saturated.

__global__ void relu_float4_unroll4(const float4* __restrict__ X, float4* __restrict__ Y, int count)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    int i = idx;
    for (; i + 3 * stride < count; i += 4 * stride) {
        const float4 a = X[i];
        const float4 b = X[i + stride];
        const float4 c = X[i + 2 * stride];
        const float4 d = X[i + 3 * stride];
        Y[i]              = make_float4(fmaxf(0.0f, a.x), fmaxf(0.0f, a.y), fmaxf(0.0f, a.z), fmaxf(0.0f, a.w));
        Y[i + stride]     = make_float4(fmaxf(0.0f, b.x), fmaxf(0.0f, b.y), fmaxf(0.0f, b.z), fmaxf(0.0f, b.w));
        Y[i + 2 * stride] = make_float4(fmaxf(0.0f, c.x), fmaxf(0.0f, c.y), fmaxf(0.0f, c.z), fmaxf(0.0f, c.w));
        Y[i + 3 * stride] = make_float4(fmaxf(0.0f, d.x), fmaxf(0.0f, d.y), fmaxf(0.0f, d.z), fmaxf(0.0f, d.w));
    }
    for (; i < count; i += stride) {                 // remaining full float4
        const float4 x = X[i];
        Y[i] = make_float4(fmaxf(0.0f, x.x), fmaxf(0.0f, x.y), fmaxf(0.0f, x.z), fmaxf(0.0f, x.w));
    }
}


// ============================================================
// 8. FLOAT4 + GRID-STRIDE + SCALAR TAIL (ONE KERNEL)
// ============================================================
// What:   vectorized main loop over N / 4 float4 values, then the (at most 3)
//         remaining floats with scalar accesses — all in one launch.
// Memory optimization: VECTORIZED ACCESS + ALIGNMENT, no extra tail launch.
// Use when: you want float4 for arbitrary N with a single kernel.
// Why:    the production-style form of the float4 idea.
//
// Advantages:
//   - Arbitrary N, no out-of-bounds vector access, one launch.
// Disadvantages:
//   - Extra tail logic; alignment requirement still applies.

__global__ void relu_float4_grid_stride(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const float4* X4 = reinterpret_cast<const float4*>(X);
    float4*       Y4 = reinterpret_cast<float4*>(Y);

    const int vector_count = N / 4;
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int v = idx; v < vector_count; v += stride) {
        const float4 x = X4[v];
        Y4[v] = make_float4(fmaxf(0.0f, x.x), fmaxf(0.0f, x.y),
                            fmaxf(0.0f, x.z), fmaxf(0.0f, x.w));
    }
    const int tail_start = vector_count * 4;               // at most 3 elements
    for (int k = tail_start + idx; k < N; k += stride) {
        Y[k] = fmaxf(0.0f, X[k]);
    }
}


// ============================================================
// 9. KERNEL FUSION: SCALE + ReLU
// ============================================================
// What:   Y = max(0, alpha * X). Unfused = scale kernel writes Temp, ReLU
//         kernel reads Temp. Fused = one kernel, no Temp.
// Memory optimization: TRAFFIC REDUCTION — unfused moves 16 bytes per element
//   (read X, write Temp, read Temp, write Y); fused moves 8. Expect ~2x.
// Use when: ReLU follows (or precedes) another element-wise op, a bias add,
//   or a GEMM epilogue — i.e. almost always in a real network.
// Why:    for memory-bound ops, bytes are time. This is one of the two
//   optimizations that really matter for ReLU.
//
// Advantages:
//   - Removes the intermediate write + read and one kernel launch.
// Disadvantages:
//   - Less reusable kernels; not possible when Temp is needed elsewhere.
//   - Very large fused kernels can hurt occupancy / instruction cache.

__global__ void scale_kernel(const float* __restrict__ X, float* __restrict__ Temp, float alpha, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) Temp[i] = X[i] * alpha;
}

__global__ void relu_after_scale_kernel(const float* __restrict__ Temp, float* __restrict__ Y, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) Y[i] = fmaxf(0.0f, Temp[i]);
}

__global__ void fused_scale_relu(const float* __restrict__ X, float* __restrict__ Y, float alpha, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) Y[i] = fmaxf(0.0f, X[i] * alpha);
}


// ============================================================
// 10. READ-ONLY DATA PATH (__ldg)                           [new]
// ============================================================
// What:   explicit __ldg() load of X through the read-only (non-coherent,
//         texture) data path, on float4.
// Memory optimization: READ-ONLY DATA OPTIMIZATION.
// Use when: data is read-only for the whole kernel and may be read more than
//   once or with a scattered pattern (gathers, stencils, lookup tables).
// Why:    ReLU reads each value once, so there is no reuse to cache: expect
//   the same time as variant 6. With const __restrict__ the compiler often
//   emits the same instruction anyway (LDG.E.CONSTANT).
//
// Advantages:
//   - Explicit, independent of compiler alias analysis.
// Disadvantages:
//   - No benefit without reuse; X must truly be read-only during the kernel.

__global__ void relu_ldg(const float4* __restrict__ X, float4* __restrict__ Y, int count)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        const float4 x = __ldg(X + idx);
        Y[idx] = make_float4(fmaxf(0.0f, x.x), fmaxf(0.0f, x.y),
                             fmaxf(0.0f, x.z), fmaxf(0.0f, x.w));
    }
}


// ============================================================
// 11. CACHE POLICY: STREAMING LOADS / STORES               [new]
// ============================================================
// What:   __ldcs = load with "evict-first" (streaming) policy;
//         __stcs = streaming store. Data used once is marked so it does not
//         push other, more useful data out of L1/L2.
// Memory optimization: CACHE POLICY CONTROL + STREAMING (WRITE-ONLY) STORES.
// Use when: large single-use streams run next to kernels that need the L2
//   (e.g. inside a pipeline, or with concurrent kernels).
// Why:    in an isolated benchmark nothing else uses the cache, so the gain
//   is small or zero; the benefit shows in the NEXT kernel of a real pipeline.
//
// Advantages:
//   - Protects useful cache contents from single-use data.
// Disadvantages:
//   - Hard to measure in isolation; can be slightly slower on some GPUs.

__global__ void relu_streaming(const float4* __restrict__ X, float4* __restrict__ Y, int count)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        const float4 x = __ldcs(X + idx);
        __stcs(Y + idx, make_float4(fmaxf(0.0f, x.x), fmaxf(0.0f, x.y),
                                    fmaxf(0.0f, x.z), fmaxf(0.0f, x.w)));
    }
}


// ============================================================
// 12. FP16 (half2)                                         [new]
// ============================================================
// What:   data stored as 16-bit half; each thread processes one half2
//         (2 values, 4 bytes). The odd last element (N odd) is done by thread 0.
//         Computation converts to float and back: exact for ReLU and works on
//         every architecture (__hmax2 is the native alternative on newer GPUs).
// Memory optimization: PRECISION SELECTION — 2 bytes per element instead of 4,
//   so half the bytes and about half the time.
// Use when: the model / pipeline already stores activations in FP16
//   (inference, mixed-precision training).
// Why:    for a memory-bound op, halving the bytes is the biggest possible win.
//
// Advantages:
//   - ~2x less traffic; ReLU on half values is exact (no extra rounding).
// Disadvantages:
//   - Needs FP16 data in memory (converting FP32 -> FP16 here would cost
//     more than it saves); FP16 range is limited (max ~65504).

__global__ void relu_half2(const __half* __restrict__ X, __half* __restrict__ Y, int N)
{
    const __half2* X2 = reinterpret_cast<const __half2*>(X);
    __half2*       Y2 = reinterpret_cast<__half2*>(Y);
    const int n2  = N / 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n2) {
        const float2 f = __half22float2(X2[idx]);
        Y2[idx] = __floats2half2_rn(fmaxf(0.0f, f.x), fmaxf(0.0f, f.y));
    }
    if ((N & 1) && idx == 0) {                              // odd tail element
        Y[N - 1] = __float2half(fmaxf(0.0f, __half2float(X[N - 1])));
    }
}


// ============================================================
// 13. BF16 (bfloat162)                                     [new]
// ============================================================
// What:   same as 12 with bfloat16: 8 exponent bits (FP32 range), 7 mantissa bits.
// Memory optimization: PRECISION SELECTION — 2 bytes per element.
// Use when: training / inference in BF16 (the default on Ampere / Hopper).
// Why:    same bandwidth win as FP16, without FP16's range problems.
//
// Advantages:
//   - ~2x less traffic; FP32-like range; ReLU is exact.
// Disadvantages:
//   - Needs BF16 data in memory; lower precision than FP16 for other ops.

__global__ void relu_bf16x2(const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y, int N)
{
    const __nv_bfloat162* X2 = reinterpret_cast<const __nv_bfloat162*>(X);
    __nv_bfloat162*       Y2 = reinterpret_cast<__nv_bfloat162*>(Y);
    const int n2  = N / 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n2) {
        const float2 f = __bfloat1622float2(X2[idx]);
        Y2[idx] = __floats2bfloat162_rn(fmaxf(0.0f, f.x), fmaxf(0.0f, f.y));
    }
    if ((N & 1) && idx == 0) {
        Y[N - 1] = __float2bfloat16(fmaxf(0.0f, __bfloat162float(X[N - 1])));
    }
}



//Float4 Vectorization + Manual Unrolling ×4 + Grid-Stride Loop

__device__ __forceinline__
float4 relu4(float4 x)
{
    return make_float4(
        fmaxf(0.0f, x.x),
        fmaxf(0.0f, x.y),
        fmaxf(0.0f, x.z),
        fmaxf(0.0f, x.w)
    );
}

__global__ void relu_float4_unroll4(const float* __restrict__ input,float* __restrict__ output,int N)
{
    const float4* in4 =reinterpret_cast<const float4*>(input);
    float4* out4 =reinterpret_cast<float4*>(output);
    const int count = N / 4;
    const int idx =blockIdx.x * blockDim.x + threadIdx.x;
    const int stride =blockDim.x * gridDim.x;
    int v = idx;

    // Float4 + Manual Unrolling x4
    for (; v + 3 * stride < count; v += 4 * stride)
    {
        float4 x0 = in4[v];
        float4 x1 = in4[v + stride];
        float4 x2 = in4[v + 2 * stride];
        float4 x3 = in4[v + 3 * stride];

        out4[v]              = relu4(x0);
        out4[v + stride]     = relu4(x1);
        out4[v + 2 * stride] = relu4(x2);
        out4[v + 3 * stride] = relu4(x3);
    }

    // Remaining float4 vectors
    for (; v < count; v += stride)
    {
        out4[v] = relu4(in4[v]);
    }

    // Scalar tail
    for (int k = count * 4 + idx; k < N; k += stride)
    {
        output[k] = fmaxf(0.0f, input[k]);
    }
}

// ============================================================
// HOST UTILITIES
// ============================================================

static void initialize_data(std::vector<float>& X)
{
    for (size_t i = 0; i < X.size(); ++i) {
        X[i] = static_cast<float>(static_cast<int>(i % 200) - 100) / 10.0f;   // -10.0 .. 9.9, includes 0
    }
}

// Fill device memory with all-ones bytes = NaN in FP32, FP16 and BF16.
// Any element a variant forgets to write stays NaN and fails validation.
static void fill_nan(void* d_ptr, size_t bytes)
{
    CUDA_CHECK(cudaMemset(d_ptr, 0xFF, bytes));
}

// ReLU is exact, so results are compared exactly (NaN never compares equal).
static bool validate_relu(const std::vector<float>& X, const std::vector<float>& Y, float alpha = 1.0f)
{
    for (size_t i = 0; i < X.size(); ++i) {
        const float expected = std::fmax(0.0f, X[i] * alpha);
        if (!(Y[i] == expected)) {
            std::printf("    mismatch at %zu: got %.8f expected %.8f\n", i, Y[i], expected);
            return false;
        }
    }
    return true;
}

static bool is_aligned16(const void* p)
{
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

template <typename Launcher>
static float benchmark(Launcher launch, int iterations = 100)
{
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < 10; ++i) launch();                  // warm-up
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

// Grid size that exactly fills the GPU for a grid-stride kernel.
template <typename Kernel>
static int occupancy_grid(Kernel kernel, int threads, int numSMs)
{
    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, kernel, threads, 0));
    return std::max(1, numSMs * perSM);
}

struct Result {
    const char* name;
    float       ms;
    double      bytes;     // logical bytes moved per run
    bool        ok;
};

// An FP32 variant: launches the full computation for any N on (X, Y).
struct FloatVariant {
    const char* name;
    bool        needs_align16;
    std::function<void(const float*, float*, int)> launch;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int   N          = (1 << 24) + 3;     // not a multiple of 4: exercises tails
    const int   THREADS    = 256;
    const float ALPHA      = 1.5f;
    const int   ITERATIONS = 100;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);      // may be 0 on some systems
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;    // DDR: 2 transfers per clock

    // Grid sizes from the occupancy API (fill the GPU, no hard-coded 128).
    const int G_GRID   = occupancy_grid(relu_grid_stride,        THREADS, numSMs);
    const int G_LB     = occupancy_grid(relu_launch_bounds,      THREADS, numSMs);
    const int G_UNR    = occupancy_grid(relu_unroll4,            THREADS, numSMs);
    const int G_F4UNR  = occupancy_grid(relu_float4_unroll4,     THREADS, numSMs);
    const int G_F4GS   = occupancy_grid(relu_float4_grid_stride, THREADS, numSMs);
    const int G_SCALE  = occupancy_grid(scale_kernel,            THREADS, numSMs);
    const int G_RELU2  = occupancy_grid(relu_after_scale_kernel, THREADS, numSMs);
    const int G_FUSED  = occupancy_grid(fused_scale_relu,        THREADS, numSMs);

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d floats (N %% 4 = %d), threads per block = %d\n\n", N, N % 4, THREADS);

    auto blocks_for = [&](int work) { return std::max(1, (work + THREADS - 1) / THREADS); };

    // ---------------- FP32 variants (all share one launcher signature) ----------------
    std::vector<FloatVariant> variants = {
        {"1. Baseline", false, [&](const float* x, float* y, int n) {
            relu_baseline<<<blocks_for(n), THREADS>>>(x, y, n); }},
        {"2. const + __restrict__", false, [&](const float* x, float* y, int n) {
            relu_restrict<<<blocks_for(n), THREADS>>>(x, y, n); }},
        {"3. Grid-stride", false, [&](const float* x, float* y, int n) {
            relu_grid_stride<<<G_GRID, THREADS>>>(x, y, n); }},
        {"4. Grid-stride + launch bounds", false, [&](const float* x, float* y, int n) {
            relu_launch_bounds<<<G_LB, THREADS>>>(x, y, n); }},
        {"5. Grid-stride + unroll x4", false, [&](const float* x, float* y, int n) {
            relu_unroll4<<<G_UNR, THREADS>>>(x, y, n); }},
        {"6. float4 + tail kernel", true, [&](const float* x, float* y, int n) {
            const int c = n / 4;
            if (c > 0) relu_float4<<<blocks_for(c), THREADS>>>(
                reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(y), c);
            if (n % 4) relu_tail<<<1, 32>>>(x, y, c * 4, n); }},
        {"7. float4 + grid-stride + unroll x4", true, [&](const float* x, float* y, int n) {
            const int c = n / 4;
            if (c > 0) relu_float4_unroll4<<<G_F4UNR, THREADS>>>(
                reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(y), c);
            if (n % 4) relu_tail<<<1, 32>>>(x, y, c * 4, n); }},
        {"8. float4 + grid-stride + tail", true, [&](const float* x, float* y, int n) {
            relu_float4_grid_stride<<<G_F4GS, THREADS>>>(x, y, n); }},
        {"10. Read-only __ldg (float4)", true, [&](const float* x, float* y, int n) {
            const int c = n / 4;
            if (c > 0) relu_ldg<<<blocks_for(c), THREADS>>>(
                reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(y), c);
            if (n % 4) relu_tail<<<1, 32>>>(x, y, c * 4, n); }},
        {"11. Streaming __ldcs/__stcs (float4)", true, [&](const float* x, float* y, int n) {
            const int c = n / 4;
            if (c > 0) relu_streaming<<<blocks_for(c), THREADS>>>(
                reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(y), c);
            if (n % 4) relu_tail<<<1, 32>>>(x, y, c * 4, n); }},
    };

    // ---------------- Host / device buffers ----------------
    std::vector<float> h_X(N), h_Y(N);
    initialize_data(h_X);

    float *d_X = nullptr, *d_Y = nullptr, *d_Temp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X,    N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y,    N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Temp, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    const bool aligned = is_aligned16(d_X) && is_aligned16(d_Y);

    std::vector<Result> results;
    const double fp32Bytes = 2.0 * N * sizeof(float);       // read X + write Y

    // ---------------- 0. Copy reference ----------------
    {
        const float ms = benchmark([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_Y, d_X, N * sizeof(float), cudaMemcpyDeviceToDevice));
        }, ITERATIONS);
        results.push_back({"0. Copy reference (memcpy D2D)", ms, fp32Bytes, true});
    }

    // ---------------- FP32 variants 1-8, 10, 11 ----------------
    for (const FloatVariant& v : variants) {
        if (v.needs_align16 && !aligned) {
            std::printf("skip %s: pointers not 16-byte aligned\n", v.name);
            continue;
        }
        fill_nan(d_Y, N * sizeof(float));                    // fresh output: no stale results
        v.launch(d_X, d_Y, N);
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, N * sizeof(float), cudaMemcpyDeviceToHost));
        const bool ok = validate_relu(h_X, h_Y);

        const float ms = benchmark([&]() { v.launch(d_X, d_Y, N); }, ITERATIONS);
        results.push_back({v.name, ms, fp32Bytes, ok});
    }

    // ---------------- 9. Fusion: 2 kernels vs fused ----------------
    {
        auto two_kernels = [&]() {
            scale_kernel<<<G_SCALE, THREADS>>>(d_X, d_Temp, ALPHA, N);
            relu_after_scale_kernel<<<G_RELU2, THREADS>>>(d_Temp, d_Y, N);
        };
        fill_nan(d_Y, N * sizeof(float));
        two_kernels();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, N * sizeof(float), cudaMemcpyDeviceToHost));
        const bool ok2 = validate_relu(h_X, h_Y, ALPHA);
        const float ms2 = benchmark(two_kernels, ITERATIONS);
        results.push_back({"9a. Scale + ReLU (2 kernels)", ms2, 4.0 * N * sizeof(float), ok2});

        auto fused = [&]() { fused_scale_relu<<<G_FUSED, THREADS>>>(d_X, d_Y, ALPHA, N); };
        fill_nan(d_Y, N * sizeof(float));
        fused();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, N * sizeof(float), cudaMemcpyDeviceToHost));
        const bool okF = validate_relu(h_X, h_Y, ALPHA);
        const float msF = benchmark(fused, ITERATIONS);
        results.push_back({"9b. Fused scale + ReLU", msF, fp32Bytes, okF});
    }

    // ---------------- 12. FP16 and 13. BF16 ----------------
    {
        std::vector<__half>        h_Xh(N), h_Yh(N);
        std::vector<__nv_bfloat16> h_Xb(N), h_Yb(N);
        std::vector<float> xh(N), xb(N), yh(N), yb(N);
        for (int i = 0; i < N; ++i) {
            h_Xh[i] = __float2half(h_X[i]);        xh[i] = __half2float(h_Xh[i]);
            h_Xb[i] = __float2bfloat16(h_X[i]);    xb[i] = __bfloat162float(h_Xb[i]);
        }
        __half *d_Xh = nullptr, *d_Yh = nullptr;
        __nv_bfloat16 *d_Xb = nullptr, *d_Yb = nullptr;
        CUDA_CHECK(cudaMalloc(&d_Xh, N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_Yh, N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_Xb, N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Yb, N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_Xh, h_Xh.data(), N * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Xb, h_Xb.data(), N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        const int blocks2 = blocks_for(std::max(1, N / 2));
        const double halfBytes = 2.0 * N * 2;               // 2 bytes read + 2 bytes written

        auto run_half = [&]() { relu_half2<<<blocks2, THREADS>>>(d_Xh, d_Yh, N); };
        fill_nan(d_Yh, N * sizeof(__half));
        run_half();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_Yh.data(), d_Yh, N * sizeof(__half), cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; ++i) yh[i] = __half2float(h_Yh[i]);
        const bool okH = validate_relu(xh, yh);              // exact: reference uses the same half inputs
        results.push_back({"12. FP16 half2", benchmark(run_half, ITERATIONS), halfBytes, okH});

        auto run_bf16 = [&]() { relu_bf16x2<<<blocks2, THREADS>>>(d_Xb, d_Yb, N); };
        fill_nan(d_Yb, N * sizeof(__nv_bfloat16));
        run_bf16();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_Yb.data(), d_Yb, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; ++i) yb[i] = __bfloat162float(h_Yb[i]);
        const bool okB = validate_relu(xb, yb);
        results.push_back({"13. BF16 bfloat162", benchmark(run_bf16, ITERATIONS), halfBytes, okB});

        CUDA_CHECK(cudaFree(d_Xh)); CUDA_CHECK(cudaFree(d_Yh));
        CUDA_CHECK(cudaFree(d_Xb)); CUDA_CHECK(cudaFree(d_Yb));
    }

    // ---------------- Results table ----------------
    float base_ms = 0.0f;
    for (const Result& r : results) if (r.name[0] == '1' && r.name[1] == '.') base_ms = r.ms;

    std::printf("%-40s %9s %9s %7s %9s  %s\n", "Strategy", "ms", "GB/s", "%peak", "vs base", "check");
    std::printf("%s\n", std::string(88, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        all_ok = all_ok && r.ok;
        std::printf("%-40s %9.4f %9.1f %6.1f%% %8.2fx  %s\n",
                    r.name, r.ms, gbs, peakGBs > 0 ? 100.0 * gbs / peakGBs : 0.0,
                    base_ms > 0 ? base_ms / r.ms : 0.0, r.ok ? "PASS" : "FAIL");
    }
    std::printf("\nGB/s = logical bytes (reads + writes the algorithm needs) / time.\n");
    std::printf("9a counts the intermediate Temp traffic (16 bytes/element), the others 8 (FP32) or 4 (FP16/BF16).\n");

    // ---------------- Tail-handling tests on small sizes ----------------
    std::printf("\nTail tests (sizes 1, 2, 3, 4, 5, 7, 31, 32, 33, 255, 256, 257, 1023, 1025):\n");
    const int sizes[] = {1, 2, 3, 4, 5, 7, 31, 32, 33, 255, 256, 257, 1023, 1025};
    for (const FloatVariant& v : variants) {
        if (v.needs_align16 && !aligned) continue;
        bool ok = true;
        for (int n : sizes) {
            std::vector<float> x(n), y(n);
            initialize_data(x);
            CUDA_CHECK(cudaMemcpy(d_X, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            fill_nan(d_Y, n * sizeof(float));
            v.launch(d_X, d_Y, n);
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaMemcpy(y.data(), d_Y, n * sizeof(float), cudaMemcpyDeviceToHost));
            if (!validate_relu(x, y)) { ok = false; std::printf("    %s failed at n = %d\n", v.name, n); break; }
        }
        all_ok = all_ok && ok;
        std::printf("  %-40s %s\n", v.name, ok ? "PASS" : "FAIL");
    }

    std::printf("\nOverall validation: %s\n", all_ok ? "ALL PASS" : "SOME TESTS FAILED");

    CUDA_CHECK(cudaFree(d_Temp));
    CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_X));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


/* ============================================================================
   COMPARISON OF ALL STRATEGIES — ReLU ONLY
   ============================================================================

   Strategy                     What it contains                     Memory optimization applied            Use it when / why                           Expected effect on ReLU
   ---------------------------  -----------------------------------  -------------------------------------  ------------------------------------------  ------------------------------------
   0. Copy reference            cudaMemcpy D2D, same bytes as ReLU   None: it IS the bandwidth limit         Always: the target line                      The fastest possible FP32 time
   1. Baseline                  1 thread / element, fmaxf            Coalescing                             Always first; often already optimal          ~ copy reference (memory-bound)
   2. const + __restrict__      Aliasing + read-only hints           Read-only / aliasing info              Always, as a habit (no in-place)             Same as baseline (± noise)
   3. Grid-stride               Fixed grid, loop over data           None new (still coalesced)             Unknown / huge N, control of block count      Same as baseline
   4. + __launch_bounds__       Register budget hint                 Indirect: occupancy                    Register-limited kernels                     No change (ReLU uses few registers)
   5. + unroll x4 (loads first) 4 independent loads per iteration    Memory-level parallelism (ILP)         High-bandwidth GPUs, low occupancy            0–5 %, GPU-dependent
   6. float4 + tail kernel      16-byte vector loads/stores          Vectorized access + alignment          Instruction-limited or very fast DRAM         0–5 %, GPU-dependent
   7. float4 + unroll x4        16 floats per thread per iteration   Vectorized access + MLP                Very high-bandwidth GPUs                      0–5 %, may lose (registers)
   8. float4 + tail (1 kernel)  float4 main loop + scalar tail       Vectorized access + alignment          Production float4 for any N                  0–5 %, GPU-dependent
   9. Fusion (scale + ReLU)     One kernel instead of two            Traffic reduction (no Temp array)      ReLU next to another element-wise op/GEMM    ~2x vs the 2-kernel pipeline   <-- BIG
  10. __ldg (float4)            Explicit read-only cache path        Read-only data optimization            Read-only data WITH reuse (gathers, LUTs)    Same as 6: no reuse in ReLU
  11. __ldcs / __stcs           Streaming (evict-first) policy       Cache policy + streaming stores        Single-use streams next to cache users       ~0 alone; helps the NEXT kernel
  12. FP16 half2                2-byte elements, 2 per thread        Precision selection (half the bytes)   Data already FP16 (inference, AMP)           ~2x vs FP32                    <-- BIG
  13. BF16 bfloat162            2-byte elements, FP32-like range     Precision selection (half the bytes)   BF16 training / inference (Ampere+)          ~2x vs FP32                    <-- BIG

   SUMMARY FOR ReLU
     Must have:          Coalescing (1)            -> reaches the copy-reference bandwidth.
     Big wins:           Fusion (9), FP16/BF16 (12, 13) -> each ~2x, because they REMOVE BYTES.
     Try and measure:    float4, unroll/ILP, launch config, streaming hints (5-8, 10, 11).
     Good habits:        const __restrict__, bounds checks, alignment check, fmaxf (branch-free).
     Not relevant here:  FMA, fast-math intrinsics, warp shuffles, shared memory, tiling,
                         warp specialization — ReLU has no arithmetic, no reuse, no cooperation.

   Rule: for a memory-bound kernel, only an optimization that moves FEWER BYTES
   (or reaches a higher fraction of peak bandwidth) can make it faster.
   ============================================================================ */
