// ============================================================================
//  VECTOR ADD — OPTIMIZATION STRATEGIES (Map / Transformation pattern)
// ============================================================================
//  C[i] = A[i] + B[i]
//
//  Build:   nvcc -O3 -arch=native -lineinfo vector_add_optimized.cu -o vadd
//  Run:     ./vadd
//
//  THE ONE FACT THAT DECIDES EVERYTHING FOR VECTOR ADD:
//    Per element (FP32): read 8 bytes (A and B), ONE add, write 4 bytes (C).
//    12 bytes per FLOP  ->  arithmetic intensity ~0.083 FLOP/byte.
//    Even more memory-bound than ReLU (8 bytes per op). The speed limit is
//    DRAM bandwidth; the time is simply  12 * N bytes / bandwidth.
//
//    So, exactly like ReLU, only three things really matter:
//      1. Coalescing  -> reach full bandwidth             (all strategies have it)
//      2. Fusion      -> fewer bytes per useful result    (strategy 9)
//      3. Precision   -> fewer bytes per element          (strategies 12, 13)
//    float4, unrolling, launch bounds and cache hints: "try and measure".
//
//  What is DIFFERENT from ReLU (and why this file exists):
//    - THREE pointers: A, B, C. All three must be coalesced, all three must be
//      16-byte aligned for float4, and aliasing (C == A, "A += B") is common.
//    - Two loads per element: twice the read traffic, so more bytes must be in
//      flight per thread to saturate DRAM (ILP / float4 matter a bit more).
//    - The real-world fusion is the RESIDUAL ADD: out = relu(x + residual),
//      or x + bias, or (x + y) * scale — almost never a lone vector add.
//    - In-place accumulation (A += B) saves memory, NOT bandwidth.
//
//  Strategy list:
//     0. Bandwidth reference (cudaMemcpy D2D)   -> the GB/s ceiling
//     1. Baseline: one thread per element
//     2. const + __restrict__
//     3. Grid-stride loop
//     4. Grid-stride + __launch_bounds__
//     5. Grid-stride + manual unroll x4 (loads first)
//     6. float4 + separate scalar tail kernel
//     7. float4 + grid-stride + unroll x4  
//     8. float4 + grid-stride + scalar tail in one kernel
//     9. Kernel fusion: residual add + ReLU (2 kernels vs 1 fused)
//    10. Read-only data path (__ldg)
//    11. Cache policy: streaming loads / stores
//    12. FP16 (half2)
//    13. BF16 (bfloat162)
//    14. In-place accumulate A += B (aliasing, no __restrict__)
//    15  Float4 Vectorization + Manual Unrolling ×4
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

// NOTE on indices: int indices, valid for N well below 2^31.
// NOTE on exactness: one IEEE float add gives the same result on CPU and GPU,
//      so results are validated exactly.


// ============================================================
// 0. BANDWIDTH REFERENCE (cudaMemcpy device -> device)
// ============================================================
// What:   a plain device-to-device copy of N floats (8 bytes per element).
// Memory optimization: none — it shows the GB/s the memory system delivers.
// Why it is here: vector add moves 12 bytes per element (not 8), so compare
//   GB/s, not time: a vector add at ~ the memcpy GB/s is at the limit.
// Use when: always, as the ceiling line of every memory-bound benchmark.


// ============================================================
// 1. BASELINE: ONE THREAD PER ELEMENT
// ============================================================
// What:   one thread: load A[i], load B[i], add, store C[i].
// Memory optimization: COALESCING on all three arrays — lane k touches element
//   base + k in A, B and C, so each warp access is 128 contiguous bytes.
// Use when: always, as the reference; on most GPUs it is already at the limit.
// Why:    simplest code; two independent loads per thread already give some
//   memory-level parallelism; the compiler handles the rest.
//
// Advantages:
//   - Simple, easy to validate, fully coalesced, tiny register use.
// Disadvantages:
//   - One element per thread; grid grows with N.
//   - Without __restrict__ the compiler must assume C may overlap A or B.

__global__ void vadd_baseline(const float* A, const float* B, float* C, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}


// ============================================================
// 2. CONST + RESTRICT
// ============================================================
// What:   const A, B (not modified) + __restrict__ on A, B, C (no overlap).
// Memory optimization: READ-ONLY / ALIASING information — matters MORE than in
//   ReLU because there are three pointers: without it, a store to C could
//   change A or B, which limits how the compiler orders loads and stores.
// Use when: always, when C really is a separate buffer.
// Why:    free; may let loads of A and B use the read-only path and be
//   scheduled earlier. Never use it for in-place calls (C == A): see 14.
//
// Advantages:
//   - Better alias analysis and scheduling; documents the contract.
// Disadvantages:
//   - No guaranteed speed-up; a false promise is undefined behaviour.
//const	This pointer cannot modify the data through this access path.
//__restrict__	The restricted pointer's accessed memory does not overlap with memory accessed through other relevant restricted pointers, as required by the contract.

__global__ void vadd_restrict(const float* __restrict__ A, const float* __restrict__ B,
                              float* __restrict__ C, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}


// ============================================================
// 3. GRID-STRIDE LOOP
// ============================================================
// What:   grid sized to fill the GPU (occupancy API), loop over the data.
// Memory optimization: none new; coalesced in every iteration.
// Use when: N is huge or unknown; you want a fixed, controllable grid.
// Why:    flexible distribution; base structure for coarsening.
// blockDim.x: num of Threads in Block.
// gridDim.x: Num of  Blocks.
// stride: total numof Threads in the Grid. Stride = blockDim.x * gridDim.x 
// Advantages:
//   - Any N with a fixed grid; fewer blocks to schedule.
// Disadvantages:
//   - Loop overhead; a bad grid size under-fills the GPU.

__global__ void vadd_grid_stride(const float* __restrict__ A, const float* __restrict__ B,float* __restrict__ C, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) {
        C[i] = A[i] + B[i];
    }
}


// ============================================================
// 4. GRID-STRIDE + LAUNCH BOUNDS
// ============================================================
// What:   __launch_bounds__(256, 2): register budget for >= 2 blocks per SM.
// Memory optimization: indirect (occupancy -> more loads in flight).
// Use when: register-limited kernels.
// Why:    vector add uses very few registers: expect NO change. Kept to learn
//   that a tool which targets a non-existent bottleneck does nothing.
//
// Advantages:
//   - Guides register allocation.
// Disadvantages:
//   - No runtime guarantee; can cause spills in heavy kernels.

__global__ __launch_bounds__(256, 2)
void vadd_launch_bounds(const float* __restrict__ A, const float* __restrict__ B,float* __restrict__ C, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) {
        C[i] = A[i] + B[i];
    }
}


// ============================================================
// 5. GRID-STRIDE + MANUAL UNROLL x4 (LOADS FIRST)
// ============================================================
// What:   4 elements per iteration; all 8 loads (4 from A, 4 from B) are
//         issued before any add or store.
// Memory optimization: MEMORY-LEVEL PARALLELISM — 8 independent loads in
//   flight per thread instead of 2.
// Use when: high-bandwidth GPUs (A100 / H100) where resident warps alone do
//   not keep enough requests in flight.
// Why:    vector add reads twice as much as ReLU, so it needs more bytes in
//   flight; still often no gain on small GPUs such as the T4.
//
// Advantages:
//   - More outstanding loads, less loop overhead.
// Disadvantages:
//   - More registers, more code; nothing to gain once DRAM is saturated.

__global__ void vadd_unroll4(const float* __restrict__ A, const float* __restrict__ B,float* __restrict__ C, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    int i = idx;
    for (; i + 3 * stride < N; i += 4 * stride) {
        const float a0 = A[i],              b0 = B[i];
        const float a1 = A[i + stride],     b1 = B[i + stride];
        const float a2 = A[i + 2 * stride], b2 = B[i + 2 * stride];
        const float a3 = A[i + 3 * stride], b3 = B[i + 3 * stride];
        C[i]              = a0 + b0;
        C[i + stride]     = a1 + b1;
        C[i + 2 * stride] = a2 + b2;
        C[i + 3 * stride] = a3 + b3;
    }
    for (; i < N; i += stride) {
        C[i] = A[i] + B[i];
    }
}


// ============================================================
// SCALAR TAIL KERNEL (used by float4 variants 6, 7, 10, 11)
// ============================================================

__global__ void vadd_tail(const float* __restrict__ A, const float* __restrict__ B,float* __restrict__ C, int start, int N)
{
    const int i = start + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

__device__ __forceinline__ float4 add4(const float4 a, const float4 b)
{
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}


// ============================================================
// 6. FLOAT4 VECTOR LOAD / STORE (+ separate tail kernel)
// ============================================================
// What:   each thread: one float4 from A, one from B, one float4 store to C.
// Memory optimization: VECTORIZED ACCESS + ALIGNMENT — 3 memory instructions
//   per 4 elements instead of 12. ALL THREE pointers must be 16-byte aligned.
// Use when: instruction issue limits the kernel, or very fast DRAM.
// Why:    same 12 bytes per element; the gain is fewer instructions and more
//   bytes per request, not fewer bytes.
//
// Advantages:
//   - 4x fewer load/store instructions; 4 elements per thread.
// Disadvantages:
//   - Three alignment requirements; tail handling (extra launch here).

__global__ void vadd_float4(const float4* __restrict__ A, const float4* __restrict__ B,float4* __restrict__ C, int count)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        C[idx] = add4(A[idx], B[idx]);
    }
}


// ============================================================
// 7. FLOAT4 + GRID-STRIDE + UNROLL x4 (LOADS FIRST)
// ============================================================
// What:   up to 4 float4 pairs (16 elements) per thread per iteration;
//         8 x 16-byte loads in flight before any store.
// Memory optimization: VECTORIZED ACCESS + MEMORY-LEVEL PARALLELISM.
// Use when: the plain float4 version is still below the bandwidth reference.
// Why:    maximum bytes in flight per thread.
//
// Advantages:
//   - Many independent wide loads; low loop overhead.
// Disadvantages:
//   - Highest register use (8 float4 = 32 registers of data); may lower
//     occupancy; usually no gain once DRAM is saturated.

__global__ void vadd_float4_unroll4(const float4* __restrict__ A, const float4* __restrict__ B,float4* __restrict__ C, int count)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    int i = idx;
    for (; i + 3 * stride < count; i += 4 * stride) {
        const float4 a0 = A[i],              b0 = B[i];
        const float4 a1 = A[i + stride],     b1 = B[i + stride];
        const float4 a2 = A[i + 2 * stride], b2 = B[i + 2 * stride];
        const float4 a3 = A[i + 3 * stride], b3 = B[i + 3 * stride];
        C[i]              = add4(a0, b0);
        C[i + stride]     = add4(a1, b1);
        C[i + 2 * stride] = add4(a2, b2);
        C[i + 3 * stride] = add4(a3, b3);
    }
    for (; i < count; i += stride) {
        C[i] = add4(A[i], B[i]);
    }
}


// ============================================================
// 8. FLOAT4 + GRID-STRIDE + SCALAR TAIL (ONE KERNEL)
// ============================================================
// What:   vectorized main loop over N / 4 float4, scalar loop for the last
//         N % 4 elements, one launch.
// Memory optimization: VECTORIZED ACCESS + ALIGNMENT.
// Use when: production float4 for any N.
// Why:    the clean single-kernel form.
//
// Advantages:
//   - Arbitrary N, one launch, no out-of-bounds vector access.
// Disadvantages:
//   - Tail logic; alignment of A, B and C still required.

__global__ void vadd_float4_grid_stride(const float* __restrict__ A, const float* __restrict__ B,
                                        float* __restrict__ C, int N)
{
    const float4* A4 = reinterpret_cast<const float4*>(A);
    const float4* B4 = reinterpret_cast<const float4*>(B);
    float4*       C4 = reinterpret_cast<float4*>(C);

    const int count  = N / 4;
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int v = idx; v < count; v += stride) {
        C4[v] = add4(A4[v], B4[v]);
    }
    for (int k = count * 4 + idx; k < N; k += stride) {   // at most 3 elements
        C[k] = A[k] + B[k];
    }
}


// ============================================================
// 9. KERNEL FUSION: RESIDUAL ADD + ReLU
// ============================================================
// What:   Y = max(0, A + B)  — the residual connection followed by an
//         activation, found in ResNets and transformer blocks.
//         Unfused: add kernel writes T, ReLU kernel reads T.
//         Fused:   one kernel, T never exists.
// Memory optimization: TRAFFIC REDUCTION.
//         Unfused: read A, read B, write T, read T, write Y = 20 bytes/element.
//         Fused:   read A, read B, write Y                = 12 bytes/element.
//         Expected speed-up ~ 20 / 12 = 1.67x (plus one launch saved).
// Use when: the add is followed or preceded by any element-wise op (bias,
//   scale, activation, dropout) — i.e. almost always in a real network.
// Why:    for memory-bound kernels, bytes are time.
//
// Advantages:
//   - Removes the intermediate array (memory AND bandwidth) and one launch.
// Disadvantages:
//   - Less reusable kernels; impossible if T is needed later (e.g. backward pass
//     sometimes needs it — then store a 1-bit mask instead of T).

__global__ void add_kernel(const float* __restrict__ A, const float* __restrict__ B,
                           float* __restrict__ T, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) T[i] = A[i] + B[i];
}

__global__ void relu_kernel(const float* __restrict__ T, float* __restrict__ Y, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) Y[i] = fmaxf(0.0f, T[i]);
}

__global__ void fused_add_relu(const float* __restrict__ A, const float* __restrict__ B,
                               float* __restrict__ Y, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) Y[i] = fmaxf(0.0f, A[i] + B[i]);
}


// ============================================================
// 10. READ-ONLY DATA PATH (__ldg)
// ============================================================
// What:   explicit __ldg() loads of A and B (float4).
// Memory optimization: READ-ONLY DATA OPTIMIZATION.
// Use when: read-only data with reuse or scattered access.
// Why:    vector add reads each element once: no reuse, expect the same time
//   as variant 6. const __restrict__ often generates the same instruction.
//
// Advantages:
//   - Explicit, independent of alias analysis.
// Disadvantages:
//   - No benefit without reuse.

__global__ void vadd_ldg(const float4* __restrict__ A, const float4* __restrict__ B,
                         float4* __restrict__ C, int count)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        C[idx] = add4(__ldg(A + idx), __ldg(B + idx));
    }
}


// ============================================================
// 11. CACHE POLICY: STREAMING LOADS / STORES
// ============================================================
// What:   __ldcs (evict-first loads) for A and B, __stcs (streaming store) for C.
// Memory optimization: CACHE POLICY CONTROL + STREAMING STORES.
// Use when: big single-use streams run next to kernels that rely on L2.
// Why:    alone, nothing else uses the cache, so ~0 gain; in a pipeline it
//   keeps 3 x N x 4 bytes of single-use data from evicting useful data.
//
// Advantages:
//   - Protects useful cache contents.
// Disadvantages:
//   - Hard to measure in isolation; can be slightly slower on some GPUs.
//   - Wrong choice if C is read again right away by the next kernel
//     (then you WANT it in L2).

__global__ void vadd_streaming(const float4* __restrict__ A, const float4* __restrict__ B,
                               float4* __restrict__ C, int count)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        __stcs(C + idx, add4(__ldcs(A + idx), __ldcs(B + idx)));
    }
}


// ============================================================
// 12. FP16 (half2)
// ============================================================
// What:   A, B, C stored as 16-bit half; one half2 (2 elements) per thread;
//         thread 0 handles the odd last element. Math done in FP32 then
//         rounded once (the native __hadd2 is the alternative).
// Memory optimization: PRECISION SELECTION — 6 bytes per element instead of 12.
// Use when: activations / weights already stored in FP16.
// Why:    half the bytes -> about half the time.
//
// Advantages:
//   - ~2x less traffic.
// Disadvantages:
//   - Rounding: the result is rounded to half (not exact vs FP32);
//     FP16 overflows above ~65504 (a + b can overflow even if a and b fit).

__global__ void vadd_half2(const __half* __restrict__ A, const __half* __restrict__ B,
                           __half* __restrict__ C, int N)
{
    const __half2* A2 = reinterpret_cast<const __half2*>(A);
    const __half2* B2 = reinterpret_cast<const __half2*>(B);
    __half2*       C2 = reinterpret_cast<__half2*>(C);
    const int n2  = N / 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n2) {
        const float2 a = __half22float2(A2[idx]);
        const float2 b = __half22float2(B2[idx]);
        C2[idx] = __floats2half2_rn(a.x + b.x, a.y + b.y);
    }
    if ((N & 1) && idx == 0) {
        C[N - 1] = __float2half(__half2float(A[N - 1]) + __half2float(B[N - 1]));
    }
}


// ============================================================
// 13. BF16 (bfloat162)
// ============================================================
// What:   same as 12 with bfloat16 (FP32 range, 8-bit mantissa).
// Memory optimization: PRECISION SELECTION — 6 bytes per element.
// Use when: BF16 training / inference (Ampere, Hopper).
// Why:    same bandwidth win as FP16 without the overflow problem.
//
// Advantages:
//   - ~2x less traffic; no overflow at 65504.
// Disadvantages:
//   - Only ~3 significant decimal digits: adding a small number to a large
//     one can lose the small one entirely (e.g. 256 + 1 = 256 in BF16).

__global__ void vadd_bf16x2(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
                            __nv_bfloat16* __restrict__ C, int N)
{
    const __nv_bfloat162* A2 = reinterpret_cast<const __nv_bfloat162*>(A);
    const __nv_bfloat162* B2 = reinterpret_cast<const __nv_bfloat162*>(B);
    __nv_bfloat162*       C2 = reinterpret_cast<__nv_bfloat162*>(C);
    const int n2  = N / 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n2) {
        const float2 a = __bfloat1622float2(A2[idx]);
        const float2 b = __bfloat1622float2(B2[idx]);
        C2[idx] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
    }
    if ((N & 1) && idx == 0) {
        C[N - 1] = __float2bfloat16(__bfloat162float(A[N - 1]) + __bfloat162float(B[N - 1]));
    }
}


// ============================================================
// 14. IN-PLACE ACCUMULATE  A += B  (no __restrict__)
// ============================================================
// What:   the output overwrites A. Same 12 bytes per element (read A, read B,
//         write A). NO __restrict__: A is both read and written.
// Memory optimization: CAPACITY, not bandwidth — saves one N-element buffer.
// Use when: gradient accumulation, residual updates, optimizer steps, any
//   time memory is tight and the old A is not needed.
// Why:    expect the SAME time as the baseline; it is about memory size.
//   Each thread reads and writes only its own element, so in-place is safe.
//
// Advantages:
//   - No third buffer (saves N * 4 bytes); common in real code.
// Disadvantages:
//   - Destroys the input; cannot use __restrict__ on A.

__global__ void vadd_inplace(float* A, const float* __restrict__ B, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        A[idx] = A[idx] + B[idx];
    }
}


// =============================================================
// ------------------------------------------------------------
// Vectorized + unrolled kernel. U = float4 vectors per thread per iteration.
// Requires A, B, C 16-byte aligned (checked on the host).
// ------------------------------------------------------------
//==============================================================
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

__device__ __forceinline__ float4 add4(const float4 a, const float4 b)
{
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// =====================================================================
// Kernel: float4 + unroll x4
// =====================================================================
__global__ void vadd_float4_unroll4(const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C,long long N)                  // NEW: long long instead int
{
    const float4* A4 = reinterpret_cast<const float4*>(A);
    const float4* B4 = reinterpret_cast<const float4*>(B);
    float4* C4 = reinterpret_cast<float4*>(C);

    const long long count  = N / 4;                // عدد الـ float4 الكاملة
    const long long idx    = (long long)blockIdx.x * blockDim.x + threadIdx.x;   // NEW: cast قبل الضرب
    const long long stride = (long long)blockDim.x * gridDim.x;

    long long v = idx;

    // ---------- 1) Main loop: every loop 4 float4 = 16 float ----------
    for (; v + 3 * stride < count; v += 4 * stride) {


        const float4 a0 = A4[v];
        const float4 b0 = B4[v];

        const float4 a1 = A4[v + stride];
        const float4 b1 = B4[v + stride];

        const float4 a2 = A4[v + 2 * stride];
        const float4 b2 = B4[v + 2 * stride];

        const float4 a3 = A4[v + 3 * stride];
        const float4 b3 = B4[v + 3 * stride];

        C4[v]              = add4(a0, b0);
        C4[v + stride]     = add4(a1, b1);
        C4[v + 2 * stride] = add4(a2, b2);
        C4[v + 3 * stride] = add4(a3, b3);
    }

    for (; v < count; v += stride) {
        C4[v] = add4(A4[v], B4[v]);
    }


    const long long t = count * 4 + idx;           
    if (t < N) {
        C[t] = A[t] + B[t];
    }
}

// =====================================================================
// Fallback: لو الـ pointers مش aligned على 16 byte
// =====================================================================
__global__ void vadd_scalar(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    long long N)
{
    const long long idx    = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;

    for (long long i = idx; i < N; i += stride) {
        C[i] = A[i] + B[i];
    }
}

// =====================================================================
// Host: بيختار الـ kernel وحجم الـ grid
// =====================================================================
cudaError_t vector_add(const float* A, const float* B, float* C,long long N, cudaStream_t stream = 0)
{
    if (N <= 0) return cudaSuccess;

    const int threads = 256;

    // (أ) عدد الـ SMs في الكارت
    int dev = 0, numSMs = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev);

    // (ب) هل الـ 3 pointers aligned على 16 byte؟
    const bool aligned =
        (reinterpret_cast<uintptr_t>(A) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(B) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(C) % 16 == 0);

    if (aligned) {
        // كام block يقدر يعيش على الـ SM مرة واحدة
        int blocksPerSM = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, vadd_float4_unroll4, threads, 0);

        long long fullGPU = (long long)numSMs * blocksPerSM;                // يملا الكارت بالظبط
        long long needed  = std::max(1LL, (N / 4 + threads - 1) / threads); // لو N صغير
        int blocks = (int)std::min(fullGPU, needed);

        vadd_float4_unroll4<<<blocks, threads, 0, stream>>>(A, B, C, N);
    }
    else {
        int blocksPerSM = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, vadd_scalar, threads, 0);

        long long fullGPU = (long long)numSMs * blocksPerSM;
        long long needed  = (N + threads - 1) / threads;
        int blocks = (int)std::min(fullGPU, needed);

        vadd_scalar<<<blocks, threads, 0, stream>>>(A, B, C, N);
    }

    return cudaGetLastError();    // من غير cudaDeviceSynchronize
}
// ------------------------------------------------------------
// Library-style entry point: any N, any alignment, any stream.
// Asynchronous: does NOT synchronize. Returns the launch error.
// ------------------------------------------------------------
cudaError_t vector_add(const float* A, const float* B, float* C, long long N, cudaStream_t stream = 0)
{
    if (N <= 0) return cudaSuccess;
    constexpr int THREADS = 256, U = 4;

    const bool aligned =
        ((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(B) |
          reinterpret_cast<uintptr_t>(C)) & 15) == 0;

    if (aligned) {
        static const int full = fill_gpu_blocks(vadd_vec4_unroll<U>, THREADS);
        const long long need  = std::max(1LL, ((N >> 2) + THREADS - 1) / THREADS);
        const int blocks      = (int)std::min<long long>(full, need);   // small N → fewer blocks
        vadd_vec4_unroll<U><<<blocks, THREADS, 0, stream>>>(A, B, C, N);
    } else {
        static const int full = fill_gpu_blocks(vadd_scalar, THREADS);
        const long long need  = (N + THREADS - 1) / THREADS;
        const int blocks      = (int)std::min<long long>(full, need);
        vadd_scalar<<<blocks, THREADS, 0, stream>>>(A, B, C, N);
    }
    return cudaGetLastError();
}
// ============================================================
// HOST UTILITIES
// ============================================================

static void initialize_data(std::vector<float>& A, std::vector<float>& B)
{
    for (size_t i = 0; i < A.size(); ++i) {
        A[i] = static_cast<float>(static_cast<int>(i % 200) - 100) / 10.0f;   // -10.0 .. 9.9
        B[i] = static_cast<float>(static_cast<int>(i % 77) - 38) / 8.0f;      // -4.75 .. 4.75
    }
}

static void fill_nan(void* d_ptr, size_t bytes)                // all-ones bytes = NaN (FP32/FP16/BF16)
{
    CUDA_CHECK(cudaMemset(d_ptr, 0xFF, bytes));
}

// relu = true -> expected = max(0, a + b); otherwise a + b. Compared exactly.
static bool validate(const std::vector<float>& A, const std::vector<float>& B,
                     const std::vector<float>& C, bool relu = false)
{
    for (size_t i = 0; i < A.size(); ++i) {
        float expected = A[i] + B[i];
        if (relu) expected = std::fmax(0.0f, expected);
        if (!(C[i] == expected)) {
            std::printf("    mismatch at %zu: got %.8f expected %.8f\n", i, C[i], expected);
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

struct FloatVariant {
    const char* name;
    bool        needs_align16;
    std::function<void(const float*, const float*, float*, int)> launch;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int N          = (1 << 24) + 3;      // not a multiple of 4: exercises tails
    const int THREADS    = 256;
    const int ITERATIONS = 100;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);     // may be 0 on some systems
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    const int G_GRID  = occupancy_grid(vadd_grid_stride,        THREADS, numSMs);
    const int G_LB    = occupancy_grid(vadd_launch_bounds,      THREADS, numSMs);
    const int G_UNR   = occupancy_grid(vadd_unroll4,            THREADS, numSMs);
    const int G_F4UNR = occupancy_grid(vadd_float4_unroll4,     THREADS, numSMs);
    const int G_F4GS  = occupancy_grid(vadd_float4_grid_stride, THREADS, numSMs);
    const int G_ADD   = occupancy_grid(add_kernel,              THREADS, numSMs);
    const int G_RELU  = occupancy_grid(relu_kernel,             THREADS, numSMs);
    const int G_FUSED = occupancy_grid(fused_add_relu,          THREADS, numSMs);

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d floats (N %% 4 = %d), threads per block = %d\n\n", N, N % 4, THREADS);

    auto blocks_for = [&](int work) { return std::max(1, (work + THREADS - 1) / THREADS); };
    auto f4  = [](const float* p) { return reinterpret_cast<const float4*>(p); };
    auto f4w = [](float* p)       { return reinterpret_cast<float4*>(p); };

    std::vector<FloatVariant> variants = {
        {"1. Baseline", false, [&](const float* a, const float* b, float* c, int n) {
            vadd_baseline<<<blocks_for(n), THREADS>>>(a, b, c, n); }},
        {"2. const + __restrict__", false, [&](const float* a, const float* b, float* c, int n) {
            vadd_restrict<<<blocks_for(n), THREADS>>>(a, b, c, n); }},
        {"3. Grid-stride", false, [&](const float* a, const float* b, float* c, int n) {
            vadd_grid_stride<<<G_GRID, THREADS>>>(a, b, c, n); }},
        {"4. Grid-stride + launch bounds", false, [&](const float* a, const float* b, float* c, int n) {
            vadd_launch_bounds<<<G_LB, THREADS>>>(a, b, c, n); }},
        {"5. Grid-stride + unroll x4", false, [&](const float* a, const float* b, float* c, int n) {
            vadd_unroll4<<<G_UNR, THREADS>>>(a, b, c, n); }},
        {"6. float4 + tail kernel", true, [&](const float* a, const float* b, float* c, int n) {
            const int k = n / 4;
            if (k > 0) vadd_float4<<<blocks_for(k), THREADS>>>(f4(a), f4(b), f4w(c), k);
            if (n % 4) vadd_tail<<<1, 32>>>(a, b, c, k * 4, n); }},
        {"7. float4 + grid-stride + unroll x4", true, [&](const float* a, const float* b, float* c, int n) {
            const int k = n / 4;
            if (k > 0) vadd_float4_unroll4<<<G_F4UNR, THREADS>>>(f4(a), f4(b), f4w(c), k);
            if (n % 4) vadd_tail<<<1, 32>>>(a, b, c, k * 4, n); }},
        {"8. float4 + grid-stride + tail", true, [&](const float* a, const float* b, float* c, int n) {
            vadd_float4_grid_stride<<<G_F4GS, THREADS>>>(a, b, c, n); }},
        {"10. Read-only __ldg (float4)", true, [&](const float* a, const float* b, float* c, int n) {
            const int k = n / 4;
            if (k > 0) vadd_ldg<<<blocks_for(k), THREADS>>>(f4(a), f4(b), f4w(c), k);
            if (n % 4) vadd_tail<<<1, 32>>>(a, b, c, k * 4, n); }},
        {"11. Streaming __ldcs/__stcs (float4)", true, [&](const float* a, const float* b, float* c, int n) {
            const int k = n / 4;
            if (k > 0) vadd_streaming<<<blocks_for(k), THREADS>>>(f4(a), f4(b), f4w(c), k);
            if (n % 4) vadd_tail<<<1, 32>>>(a, b, c, k * 4, n); }},
    };

    // ---------------- Buffers ----------------
    std::vector<float> h_A(N), h_B(N), h_C(N);
    initialize_data(h_A, h_B);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr, *d_T = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_T, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    const bool aligned = is_aligned16(d_A) && is_aligned16(d_B) && is_aligned16(d_C);

    std::vector<Result> results;
    const double fp32Bytes = 3.0 * N * sizeof(float);       // read A + read B + write C

    // ---------------- 0. Bandwidth reference ----------------
    {
        const float ms = benchmark([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_C, d_A, N * sizeof(float), cudaMemcpyDeviceToDevice));
        }, ITERATIONS);
        results.push_back({"0. Bandwidth reference (memcpy D2D)", ms, 2.0 * N * sizeof(float), true});
    }

    // ---------------- FP32 variants ----------------
    for (const FloatVariant& v : variants) {
        if (v.needs_align16 && !aligned) {
            std::printf("skip %s: pointers not 16-byte aligned\n", v.name);
            continue;
        }
        fill_nan(d_C, N * sizeof(float));
        v.launch(d_A, d_B, d_C, N);
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, N * sizeof(float), cudaMemcpyDeviceToHost));
        const bool ok = validate(h_A, h_B, h_C);
        const float ms = benchmark([&]() { v.launch(d_A, d_B, d_C, N); }, ITERATIONS);
        results.push_back({v.name, ms, fp32Bytes, ok});
    }

    // ---------------- 9. Fusion: residual add + ReLU ----------------
    {
        auto unfused = [&]() {
            add_kernel<<<G_ADD, THREADS>>>(d_A, d_B, d_T, N);
            relu_kernel<<<G_RELU, THREADS>>>(d_T, d_C, N);
        };
        fill_nan(d_C, N * sizeof(float));
        unfused();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, N * sizeof(float), cudaMemcpyDeviceToHost));
        const bool okU = validate(h_A, h_B, h_C, true);
        results.push_back({"9a. Add + ReLU (2 kernels)", benchmark(unfused, ITERATIONS),
                           5.0 * N * sizeof(float), okU});

        auto fused = [&]() { fused_add_relu<<<G_FUSED, THREADS>>>(d_A, d_B, d_C, N); };
        fill_nan(d_C, N * sizeof(float));
        fused();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, N * sizeof(float), cudaMemcpyDeviceToHost));
        const bool okF = validate(h_A, h_B, h_C, true);
        results.push_back({"9b. Fused add + ReLU", benchmark(fused, ITERATIONS), fp32Bytes, okF});
    }

    // ---------------- 12. FP16 and 13. BF16 ----------------
    {
        std::vector<__half> hA(N), hB(N), hC(N);
        std::vector<__nv_bfloat16> bA(N), bB(N), bC(N);
        std::vector<float> ah(N), bh(N), ch(N), ab(N), bb(N), cb(N);
        for (int i = 0; i < N; ++i) {
            hA[i] = __float2half(h_A[i]);     hB[i] = __float2half(h_B[i]);
            bA[i] = __float2bfloat16(h_A[i]); bB[i] = __float2bfloat16(h_B[i]);
            ah[i] = __half2float(hA[i]);      bh[i] = __half2float(hB[i]);
            ab[i] = __bfloat162float(bA[i]);  bb[i] = __bfloat162float(bB[i]);
        }
        __half *dhA, *dhB, *dhC;
        __nv_bfloat16 *dbA, *dbB, *dbC;
        CUDA_CHECK(cudaMalloc(&dhA, N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dhB, N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dhC, N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dbA, N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dbB, N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dbC, N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(dhA, hA.data(), N * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dhB, hB.data(), N * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dbA, bA.data(), N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dbB, bB.data(), N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        const int blocks2 = blocks_for(std::max(1, N / 2));
        const double halfBytes = 3.0 * N * 2;

        // Reference = the same FP32 add of the 16-bit inputs, rounded once to 16 bits.
        auto run_half = [&]() { vadd_half2<<<blocks2, THREADS>>>(dhA, dhB, dhC, N); };
        fill_nan(dhC, N * sizeof(__half));
        run_half();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(hC.data(), dhC, N * sizeof(__half), cudaMemcpyDeviceToHost));
        bool okH = true;
        for (int i = 0; i < N && okH; ++i)
            okH = (__half2float(hC[i]) == __half2float(__float2half(ah[i] + bh[i])));
        results.push_back({"12. FP16 half2", benchmark(run_half, ITERATIONS), halfBytes, okH});

        auto run_bf16 = [&]() { vadd_bf16x2<<<blocks2, THREADS>>>(dbA, dbB, dbC, N); };
        fill_nan(dbC, N * sizeof(__nv_bfloat16));
        run_bf16();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(bC.data(), dbC, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        bool okB = true;
        for (int i = 0; i < N && okB; ++i)
            okB = (__bfloat162float(bC[i]) == __bfloat162float(__float2bfloat16(ab[i] + bb[i])));
        results.push_back({"13. BF16 bfloat162", benchmark(run_bf16, ITERATIONS), halfBytes, okB});

        CUDA_CHECK(cudaFree(dhA)); CUDA_CHECK(cudaFree(dhB)); CUDA_CHECK(cudaFree(dhC));
        CUDA_CHECK(cudaFree(dbA)); CUDA_CHECK(cudaFree(dbB)); CUDA_CHECK(cudaFree(dbC));
    }

    // ---------------- 14. In-place A += B ----------------
    {
        float* d_Acc = d_T;                                   // work on a copy, keep d_A intact
        CUDA_CHECK(cudaMemcpy(d_Acc, d_A, N * sizeof(float), cudaMemcpyDeviceToDevice));
        vadd_inplace<<<blocks_for(N), THREADS>>>(d_Acc, d_B, N);
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_Acc, N * sizeof(float), cudaMemcpyDeviceToHost));
        const bool ok = validate(h_A, h_B, h_C);
        // values keep growing during the timing loop; the time does not depend on them
        const float ms = benchmark([&]() { vadd_inplace<<<blocks_for(N), THREADS>>>(d_Acc, d_B, N); },
                                   ITERATIONS);
        results.push_back({"14. In-place A += B", ms, fp32Bytes, ok});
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
    std::printf("\nGB/s = logical bytes / time: 12 B/elem (FP32 add), 20 B/elem (9a, with T),\n");
    std::printf("6 B/elem (FP16/BF16), 8 B/elem (memcpy). Compare GB/s with line 0, not ms.\n");

    // ---------------- Tail-handling tests ----------------
    std::printf("\nTail tests (sizes 1, 2, 3, 4, 5, 7, 31, 32, 33, 255, 256, 257, 1023, 1025):\n");
    const int sizes[] = {1, 2, 3, 4, 5, 7, 31, 32, 33, 255, 256, 257, 1023, 1025};
    for (const FloatVariant& v : variants) {
        if (v.needs_align16 && !aligned) continue;
        bool ok = true;
        for (int n : sizes) {
            std::vector<float> a(n), b(n), c(n);
            initialize_data(a, b);
            CUDA_CHECK(cudaMemcpy(d_A, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_B, b.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            fill_nan(d_C, n * sizeof(float));
            v.launch(d_A, d_B, d_C, n);
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaMemcpy(c.data(), d_C, n * sizeof(float), cudaMemcpyDeviceToHost));
            if (!validate(a, b, c)) { ok = false; std::printf("    %s failed at n = %d\n", v.name, n); break; }
        }
        all_ok = all_ok && ok;
        std::printf("  %-40s %s\n", v.name, ok ? "PASS" : "FAIL");
    }

    std::printf("\nOverall validation: %s\n", all_ok ? "ALL PASS" : "SOME TESTS FAILED");

    CUDA_CHECK(cudaFree(d_T));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_A));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


/* ============================================================================
   COMPARISON OF ALL STRATEGIES — VECTOR ADD ONLY
   ============================================================================

   Strategy                      What it contains                      Memory optimization applied             Use it when / why                            Expected effect on vector add
   ----------------------------  ------------------------------------  --------------------------------------  -------------------------------------------  ---------------------------------------
   0. Bandwidth reference        memcpy D2D (8 B/elem)                 None: shows achievable GB/s             Always: compare GB/s against it              The GB/s ceiling
   1. Baseline                   1 thread/elem, 2 loads + 1 store      Coalescing on A, B and C                Always first; usually already optimal        ~ reference GB/s (measured: 1.17 ms on T4)
   2. const + __restrict__       Aliasing info for 3 pointers          Read-only / aliasing info               Always when C is a separate buffer           Same as baseline (± noise)
   3. Grid-stride                Fixed grid, loop                      None new                                Huge / unknown N, control of block count      Same as baseline
   4. + __launch_bounds__        Register budget hint                  Indirect: occupancy                     Register-limited kernels only                No change
   5. + unroll x4 (loads first)  8 independent loads per iteration     Memory-level parallelism (ILP)          High-bandwidth GPUs                          0–5 %, GPU-dependent (none on T4)
   6. float4 + tail kernel       16-byte loads/stores, 3 aligned ptrs  Vectorized access + alignment           Instruction-limited / very fast DRAM         0–5 % (measured on T4: no gain)
   7. float4 + unroll x4         16 elements per thread                Vectorized access + MLP                 Very high-bandwidth GPUs                     0–5 %, may lose (registers)
   8. float4 + tail (1 kernel)   float4 main loop + scalar tail        Vectorized access + alignment           Production float4 for any N                  0–5 %, GPU-dependent
   9. Fusion: add + ReLU         Residual add + activation, 1 kernel   Traffic reduction: 20 -> 12 B/elem      Add next to any element-wise op (always)     ~1.67x vs 2 kernels            <-- BIG
  10. __ldg (float4)             Explicit read-only path for A, B      Read-only data optimization             Read-only data WITH reuse                    Same as 6 (no reuse)
  11. __ldcs / __stcs            Streaming policy for A, B, C          Cache policy + streaming stores         Single-use streams in a pipeline             ~0 alone; helps neighbouring kernels
  12. FP16 half2                 2-byte elements                       Precision selection: 12 -> 6 B/elem     Data already FP16                            ~2x vs FP32                    <-- BIG
  13. BF16 bfloat162             2-byte elements, FP32 range           Precision selection: 12 -> 6 B/elem     BF16 training / inference                    ~2x vs FP32                    <-- BIG
  14. In-place A += B            Output overwrites A, no __restrict__  Capacity (no 3rd buffer), not bandwidth Memory is tight, old A not needed            Same time; saves N*4 bytes of memory

   SUMMARY FOR VECTOR ADD
     Must have:          Coalescing on all three arrays (1).
     Big wins:           Fusion with the next op (9), FP16 / BF16 (12, 13) — they REMOVE BYTES.
     Try and measure:    float4, unroll/ILP, launch config, streaming hints (5–8, 10, 11).
                         Slightly more useful than for ReLU because there are 2 loads per element,
                         but on a T4 the simple baseline was measured as the fastest (1.17 ms).
     Good habits:        const __restrict__ (but never on an in-place pointer), bounds checks,
                         alignment check on A, B AND C before float4.
     Not relevant here:  FMA (only one add — FMA appears in SAXPY: y = a*x + y), fast-math,
                         warp shuffles, shared memory, tiling, warp specialization.

   Rule: vector add costs 12 bytes per element. The only ways to make it faster
   are to reach a higher fraction of peak bandwidth (already ~reached by the
   baseline) or to move fewer bytes (fusion, lower precision).
   ============================================================================ */
