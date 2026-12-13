// ============================================================================
//  GELU ACTIVATION — OPTIMIZATION STRATEGIES (Map / Transformation pattern)
// ============================================================================
//  Exact GELU:   y = 0.5 * x * (1 + erf(x / sqrt(2)))
//  Tanh approx:  y = 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 x^3) ))
//  Sigmoid approx: y = x * sigmoid(1.702 x)
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo gelu_optimized.cu -o gelu
//           (do NOT add -use_fast_math: this file compares precise vs fast math
//            explicitly, per variant; the flag would change every kernel)
//  Run:     ./gelu
//
//  WHY GELU AFTER ReLU AND VECTOR ADD:
//    ReLU and vector add have ~1 instruction per element: pure memory.
//    GELU has ~20–40 instructions per element (erf or tanh, multiplies, adds).
//    Bytes are the same as ReLU (read 4, write 4), but now ARITHMETIC COSTS
//    SOMETHING. Two questions this file answers by measurement:
//      1. Is GELU still memory-bound on your GPU?
//         -> compare every variant with variant 0 (ReLU: same bytes, no math).
//            If exact GELU is as fast as ReLU, the math is hidden behind memory.
//            If it is slower, the gap IS the compute cost — and the
//            instruction-level strategies (10–14) can remove it.
//      2. What does each speed-up cost in ACCURACY?
//         -> every variant prints its max error vs an exact double-precision GELU.
//    Expect the compute cost to show more clearly in FP16/BF16 (15, 16):
//    half the bytes, the same math -> the math is a bigger share of the time.
//
//  Strategy list:
//     0. Memory reference: ReLU (same bytes, ~no math)    -> the time floor
//     1. Baseline: exact GELU (erff), one thread / element
//     2. const + __restrict__
//     3. Grid-stride loop
//     4. Grid-stride + __launch_bounds__
//     5. Grid-stride + unroll x4 (loads first)
//     6. float4 + tail kernel
//     7. float4 + grid-stride + unroll x4
//     8. float4 + grid-stride + tail (one kernel)
//     9. Kernel fusion: bias + GELU (Linear-layer epilogue)
//    ---- instruction-level / numerical strategies (new for GELU) ----
//    10. Tanh approximation (tanhf)                    [approximate math]
//    11. Algebraic simplification: x * sigmoid(2u)    [simplification + FMA + CSE]
//    12. Fast intrinsics: __expf + __fdividef          [fast math intrinsics]
//    13. Hardware tanh (tanh.approx.f32, sm_75+)       [special-function unit]
//    14. Sigmoid approximation x * sigmoid(1.702 x)    [coarsest approximation]
//    15. FP16 (half2) + fast tanh form                 [precision selection]
//    16. BF16 (bfloat162) + fast tanh form             [precision selection]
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


// ============================================================
// GELU FORMULAS (device functions)
// ============================================================
// Compile-time constants: constexpr lets the compiler fold them into the
// instructions (strategy "compile-time constants").

constexpr float kInvSqrt2   = 0.70710678118654752f;   // 1 / sqrt(2)
constexpr float kSqrt2OverPi = 0.79788456080286536f;  // sqrt(2 / pi)
constexpr float kCubic      = 0.044715f;
constexpr float kSigmoidK   = 1.702f;

// Exact GELU (PyTorch approximate='none'). erff: ~2 ulp accurate, ~20+ instructions.
__device__ __forceinline__ float gelu_exact(float x)
{
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

// Tanh approximation (PyTorch approximate='tanh', used by GPT-2 / BERT code).
__device__ __forceinline__ float gelu_tanh(float x)
{
    const float u = kSqrt2OverPi * (x + kCubic * x * x * x);
    return 0.5f * x * (1.0f + tanhf(u));
}

// Algebraic simplification of the tanh form:
//   0.5 * (1 + tanh(u)) = sigmoid(2u) = 1 / (1 + exp(-2u))
//   => gelu = x / (1 + exp(-2u))
// Common subexpression: x^2 computed once. FMA: u = x * (k0 + k0*k1*x^2).
__device__ __forceinline__ float gelu_tanh_simplified(float x)
{
    constexpr float k0  = kSqrt2OverPi;
    constexpr float k01 = kSqrt2OverPi * kCubic;
    const float x2 = x * x;                              // CSE: computed once
    const float u  = x * fmaf(k01, x2, k0);              // FMA: k0 + k01*x^2 in one instruction
    return x / (1.0f + expf(-2.0f * u));
}

// Same formula with fast intrinsics.
// __expf: hardware exp2 approximation (a few ulp error, much faster than expf).
// __fdividef: fast division; returns 0 when the denominator is above 2^126, so
// the exponent argument is clamped (e^80 ~ 5.5e34 < 2^126) to keep it valid.
__device__ __forceinline__ float gelu_tanh_fast(float x)
{
    constexpr float k0  = kSqrt2OverPi;
    constexpr float k01 = kSqrt2OverPi * kCubic;
    const float x2 = x * x;
    const float u  = x * fmaf(k01, x2, k0);
    const float e  = __expf(fminf(-2.0f * u, 80.0f));
    return __fdividef(x, 1.0f + e);
}

// Hardware tanh: one special-function-unit instruction (Turing sm_75 and newer).
__device__ __forceinline__ float tanh_hw(float v)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
#else
    return tanhf(v);
#endif
}

__device__ __forceinline__ float gelu_tanh_hw(float x)
{
    constexpr float k0  = kSqrt2OverPi;
    constexpr float k01 = kSqrt2OverPi * kCubic;
    const float x2 = x * x;
    const float u  = x * fmaf(k01, x2, k0);
    const float hx = 0.5f * x;
    return fmaf(hx, tanh_hw(u), hx);                     // 0.5x + 0.5x*tanh(u), one FMA
}

// Sigmoid approximation: cheapest, least accurate (max error ~0.02).
__device__ __forceinline__ float gelu_sigmoid(float x)
{
    const float e = __expf(fminf(-kSigmoidK * x, 80.0f));
    return __fdividef(x, 1.0f + e);
}

__device__ __forceinline__ float4 gelu4_exact(const float4 v)
{
    return make_float4(gelu_exact(v.x), gelu_exact(v.y), gelu_exact(v.z), gelu_exact(v.w));
}


// ============================================================
// 0. MEMORY REFERENCE: ReLU (same bytes, ~no math)
// ============================================================
// What:   Y = max(0, X): reads 4 bytes, writes 4 bytes, one instruction.
// Why it is here: GELU moves exactly the same bytes. So:
//   GELU time ~ ReLU time  -> GELU is memory-bound; the math is free (hidden).
//   GELU time >  ReLU time -> the difference is the compute cost; strategies
//                             10–14 attack exactly that difference.

__global__ void relu_reference(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) Y[idx] = fmaxf(0.0f, X[idx]);
}


// ============================================================
// 1. BASELINE: EXACT GELU, ONE THREAD PER ELEMENT
// ============================================================
// What:   one thread computes the exact GELU (erff) of one element.
// Memory optimization: COALESCING.
// Use when: you need PyTorch's default (approximate='none') bit-for-bit
//   behaviour, or as the accuracy reference.
// Why:    correct and simple; tells you whether the erf cost is visible.
//
// Advantages:
//   - Exact (within ~2 ulp of erf); simple; coalesced.
// Disadvantages:
//   - erff costs ~20+ instructions: may no longer be hidden behind memory
//     on GPUs with high bandwidth per FLOP, or in FP16.

__global__ void gelu_baseline(const float* X, float* Y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) Y[idx] = gelu_exact(X[idx]);
}


// ============================================================
// 2. CONST + RESTRICT
// ============================================================
// What:   no-aliasing + read-only promises.
// Memory optimization: read-only / aliasing information.
// Use when: always (not for in-place activation calls).
// Why:    free; usually same code for a one-load one-store kernel.
//
// Advantages:   better alias analysis.
// Disadvantages: no guaranteed gain; false promise = undefined behaviour.

__global__ void gelu_restrict(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) Y[idx] = gelu_exact(X[idx]);
}


// ============================================================
// 3. GRID-STRIDE LOOP
// ============================================================
// What:   occupancy-sized grid looping over the data.
// Memory optimization: none new.
// Use when: huge / unknown N, controlled grid size.
// Why:    with more math per element, each thread now has real work;
//   the loop overhead is relatively smaller than in ReLU.
//
// Advantages:   any N with a fixed grid.
// Disadvantages: loop overhead; grid size must fill the GPU.

__global__ void gelu_grid_stride(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) Y[i] = gelu_exact(X[i]);
}


// ============================================================
// 4. GRID-STRIDE + LAUNCH BOUNDS
// ============================================================
// What:   __launch_bounds__(256, 2) register budget hint.
// Memory optimization: indirect (occupancy).
// Use when: register-limited kernels.
// Why:    erff uses more registers than ReLU, but still few: expect little
//   or no change. Check the register count with -Xptxas -v.
//
// Advantages:   guides register allocation.
// Disadvantages: may cause spills if too tight.

__global__ __launch_bounds__(256, 2)
void gelu_launch_bounds(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) Y[i] = gelu_exact(X[i]);
}


// ============================================================
// 5. GRID-STRIDE + UNROLL x4 (LOADS FIRST)
// ============================================================
// What:   4 loads issued first, then 4 independent GELU computations.
// Memory optimization: memory-level parallelism.
// Instruction optimization: INSTRUCTION-LEVEL PARALLELISM — the 4 erff
//   computations are independent, so the scheduler can interleave them and
//   hide arithmetic latency. This matters MORE for GELU than for ReLU.
// Use when: the kernel is partly compute-latency-bound (GELU vs ReLU gap > 0).
// Why:    more independent work per thread overlaps math with memory.
//
// Advantages:   ILP for both memory and math; less loop overhead.
// Disadvantages: 4x the registers for temporaries; can lower occupancy.

__global__ void gelu_unroll4(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    int i = idx;
    for (; i + 3 * stride < N; i += 4 * stride) {
        const float a = X[i], b = X[i + stride], c = X[i + 2 * stride], d = X[i + 3 * stride];
        Y[i]              = gelu_exact(a);
        Y[i + stride]     = gelu_exact(b);
        Y[i + 2 * stride] = gelu_exact(c);
        Y[i + 3 * stride] = gelu_exact(d);
    }
    for (; i < N; i += stride) Y[i] = gelu_exact(X[i]);
}


// ============================================================
// SCALAR TAIL KERNEL (used by float4 variants 6 and 7)
// ============================================================

__global__ void gelu_tail(const float* __restrict__ X, float* __restrict__ Y, int start, int N)
{
    const int i = start + threadIdx.x;
    if (i < N) Y[i] = gelu_exact(X[i]);
}


// ============================================================
// 6. FLOAT4 + TAIL KERNEL
// ============================================================
// What:   one float4 per thread: 4 elements, 4 independent erff.
// Memory optimization: vectorized access + alignment (16 bytes).
// Instruction optimization: 4 independent computations per thread (ILP).
// Use when: instruction overhead or ILP is the limit.
// Why:    for GELU the 4-wide work per thread helps the math as much as the loads.
//
// Advantages:   fewer memory instructions; built-in ILP.
// Disadvantages: alignment, tail handling, more registers.

__global__ void gelu_float4(const float4* __restrict__ X, float4* __restrict__ Y, int count)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) Y[idx] = gelu4_exact(X[idx]);
}


// ============================================================
// 7. FLOAT4 + GRID-STRIDE + UNROLL x4
// ============================================================
// What:   up to 16 elements per thread per iteration (4 float4), loads first.
// Memory optimization: vectorized access + MLP.
// Instruction optimization: 16 independent erff chains (maximum ILP).
// Use when: the plain float4 version still shows a compute gap.
// Why:    most independent work per thread of all exact variants.
//
// Advantages:   maximum ILP.
// Disadvantages: highest register pressure (likely lower occupancy).

__global__ void gelu_float4_unroll4(const float4* __restrict__ X, float4* __restrict__ Y, int count)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    int i = idx;
    for (; i + 3 * stride < count; i += 4 * stride) {
        const float4 a = X[i], b = X[i + stride], c = X[i + 2 * stride], d = X[i + 3 * stride];
        Y[i]              = gelu4_exact(a);
        Y[i + stride]     = gelu4_exact(b);
        Y[i + 2 * stride] = gelu4_exact(c);
        Y[i + 3 * stride] = gelu4_exact(d);
    }
    for (; i < count; i += stride) Y[i] = gelu4_exact(X[i]);
}


// ============================================================
// 8. FLOAT4 + GRID-STRIDE + TAIL (ONE KERNEL)
// ============================================================
// What:   float4 main loop + scalar tail in one launch.
// Memory optimization: vectorized access + alignment.
// Use when: production float4 for any N.
// Why:    clean single-kernel form.
//
// Advantages:   any N, one launch.
// Disadvantages: tail logic; alignment required.

__global__ void gelu_float4_grid_stride(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const float4* X4 = reinterpret_cast<const float4*>(X);
    float4*       Y4 = reinterpret_cast<float4*>(Y);
    const int count  = N / 4;
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int v = idx; v < count; v += stride) Y4[v] = gelu4_exact(X4[v]);
    for (int k = count * 4 + idx; k < N; k += stride) Y[k] = gelu_exact(X[k]);
}


// ============================================================
// 9. KERNEL FUSION: BIAS + GELU (Linear-layer epilogue)
// ============================================================
// What:   Y[r][c] = gelu(X[r][c] + bias[c]) — the "Linear -> GELU" step of
//         every transformer MLP. Unfused: bias kernel writes T, GELU kernel
//         reads T. Fused: one kernel, T never exists.
// Memory optimization: TRAFFIC REDUCTION: 16 -> 8 bytes per element
//   (the bias vector is tiny and stays in cache). Expect ~2x vs unfused.
// Use when: always in real networks; in practice the fusion goes one step
//   further, into the GEMM epilogue (cuBLASLt / CUTLASS), so X is never
//   written to memory at all.
// Why:    bytes are time — and the GELU math is done once either way.
//
// Advantages:   removes an intermediate array and a launch.
// Disadvantages: less reusable; backward pass may need the pre-activation.
//
// Both versions use the same formula (gelu_tanh_fast), so only fusion differs.

__global__ void bias_add_kernel(const float* __restrict__ X, const float* __restrict__ bias,
                                float* __restrict__ T, int N, int colsMask)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) T[i] = X[i] + bias[i & colsMask];   // cols = power of two
}

__global__ void gelu_after_bias_kernel(const float* __restrict__ T, float* __restrict__ Y, int N)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) Y[i] = gelu_tanh_fast(T[i]);
}

__global__ void fused_bias_gelu(const float* __restrict__ X, const float* __restrict__ bias,
                                float* __restrict__ Y, int N, int colsMask)
{
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) Y[i] = gelu_tanh_fast(X[i] + bias[i & colsMask]);
}


// ============================================================
// 10–14. INSTRUCTION-LEVEL / NUMERICAL STRATEGIES
// ============================================================
// All five use the baseline structure (one thread per element) so that the
// ONLY difference from variant 1 is the formula. Compare each with:
//   - variant 1 (speed gained by cheaper math),
//   - variant 0 (how close to the memory floor),
//   - the error column (accuracy paid).
//
// 10. TANH APPROXIMATION (tanhf)
//   What: the tanh formula used by GPT-2 / BERT reference code.
//   Optimization type: APPROXIMATE MATH (formula-level), precise tanhf.
//   Use when: the model was trained with approximate='tanh' (then it is not an
//     approximation for you, it is the definition).
//   Why: tanhf can be cheaper than erff; error vs exact GELU is small (~1e-3 or less).
//   Disadvantages: not bit-compatible with exact GELU.
//
// 11. ALGEBRAIC SIMPLIFICATION (x * sigmoid(2u)) + FMA + CSE
//   What: 0.5x(1 + tanh(u)) rewritten as x / (1 + exp(-2u)); x^2 computed once;
//     u = x * fma(k0*k1, x^2, k0).
//   Optimization type: ALGEBRAIC SIMPLIFICATION, COMMON SUBEXPRESSION
//     ELIMINATION, FMA, COMPILE-TIME CONSTANTS (k0*k1 folded).
//   Use when: always, before reaching for intrinsics: same math, fewer operations.
//   Why: tanh needs an exp and a division inside anyway; this removes the extra work.
//   Disadvantages: same accuracy as 10 up to rounding; precise expf still used.
//
// 12. FAST INTRINSICS (__expf, __fdividef)
//   What: formula 11 with the hardware exp approximation and fast division.
//   Optimization type: FAST MATH INTRINSICS (per call, not -use_fast_math globally).
//   Use when: a few ulp of extra error are acceptable (almost always for activations).
//   Why: __expf maps to the special-function unit (ex2.approx); expf is a longer
//     accurate sequence. The argument is clamped so __fdividef stays valid.
//   Disadvantages: slightly larger error; behaviour at extreme inputs needs care.
//
// 13. HARDWARE TANH (tanh.approx.f32, sm_75+)
//   What: one special-function instruction for tanh; final step as one FMA.
//   Optimization type: FAST INTRINSIC (inline PTX) + FMA.
//   Use when: Turing / Ampere / Hopper and the tanh form is acceptable.
//   Why: the fewest instructions for the tanh form; falls back to tanhf on
//     older GPUs.
//   Disadvantages: relative error ~2^-11 in tanh; inline PTX is less portable.
//
// 14. SIGMOID APPROXIMATION x * sigmoid(1.702x)
//   What: the cheapest GELU-like curve: one exp, one division.
//   Optimization type: APPROXIMATE MATH (coarser formula).
//   Use when: the model was trained with it (some mobile / quantized models),
//     or as a lower bound on the cost.
//   Why: shows the minimum math cost; max error vs exact GELU ~0.02.
//   Disadvantages: too inaccurate as a drop-in replacement for exact GELU.

template <int MODE>
__device__ __forceinline__ float gelu_mode(float x)
{
    if constexpr (MODE == 10) return gelu_tanh(x);
    else if constexpr (MODE == 11) return gelu_tanh_simplified(x);
    else if constexpr (MODE == 12) return gelu_tanh_fast(x);
    else if constexpr (MODE == 13) return gelu_tanh_hw(x);
    else                           return gelu_sigmoid(x);
}

template <int MODE>
__global__ void gelu_formula_kernel(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) Y[idx] = gelu_mode<MODE>(X[idx]);
}


// ============================================================
// 15. FP16 (half2) + FAST TANH FORM
// ============================================================
// What:   half storage (4 bytes per 2 elements); math in FP32 with the fast
//         form (12), rounded once to half. Thread 0 handles an odd last element.
// Memory optimization: PRECISION SELECTION — 4 bytes per element instead of 8.
// Use when: FP16 inference / mixed precision.
// Why:    half the bytes, same math -> the math becomes a larger share of the
//   time. This is where fast math (12, 13) matters most for GELU.
//
// Advantages:   ~2x less traffic.
// Disadvantages: result rounded to half (~3 decimal digits); FP16 range limit.

__global__ void gelu_half2(const __half* __restrict__ X, __half* __restrict__ Y, int N)
{
    const __half2* X2 = reinterpret_cast<const __half2*>(X);
    __half2*       Y2 = reinterpret_cast<__half2*>(Y);
    const int n2  = N / 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        const float2 f = __half22float2(X2[idx]);
        Y2[idx] = __floats2half2_rn(gelu_tanh_fast(f.x), gelu_tanh_fast(f.y));
    }
    if ((N & 1) && idx == 0) Y[N - 1] = __float2half(gelu_tanh_fast(__half2float(X[N - 1])));
}


// ============================================================
// 16. BF16 (bfloat162) + FAST TANH FORM
// ============================================================
// What:   same as 15 in bfloat16 (FP32 range, ~2–3 decimal digits).
// Memory optimization: PRECISION SELECTION.
// Use when: BF16 training / inference.
// Why:    same bandwidth win, no overflow problem.
//
// Advantages:   ~2x less traffic; FP32 range.
// Disadvantages: coarse rounding of the result.

__global__ void gelu_bf16x2(const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y, int N)
{
    const __nv_bfloat162* X2 = reinterpret_cast<const __nv_bfloat162*>(X);
    __nv_bfloat162*       Y2 = reinterpret_cast<__nv_bfloat162*>(Y);
    const int n2  = N / 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        const float2 f = __bfloat1622float2(X2[idx]);
        Y2[idx] = __floats2bfloat162_rn(gelu_tanh_fast(f.x), gelu_tanh_fast(f.y));
    }
    if ((N & 1) && idx == 0) Y[N - 1] = __float2bfloat16(gelu_tanh_fast(__bfloat162float(X[N - 1])));
}


// ============================================================
// HOST UTILITIES
// ============================================================

static void initialize_data(std::vector<float>& X)
{
    // -8.0 .. 7.99 in steps of 1/128: covers the curved region of GELU densely.
    for (size_t i = 0; i < X.size(); ++i)
        X[i] = static_cast<float>(static_cast<int>(i % 2048) - 1024) / 128.0f;
}

static double gelu_ref(double x)                       // exact GELU in double precision
{
    return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
}

static void fill_nan(void* d_ptr, size_t bytes) { CUDA_CHECK(cudaMemset(d_ptr, 0xFF, bytes)); }

static bool is_aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// Max absolute error vs exact GELU; PASS if every |err| <= atol + rtol * |ref|.
struct Accuracy { double maxErr; bool ok; };

static Accuracy check(const std::vector<float>& X, const std::vector<float>& Y,
                      double atol, double rtol, const std::vector<float>* bias = nullptr, int colsMask = 0)
{
    Accuracy a{0.0, true};
    for (size_t i = 0; i < X.size(); ++i) {
        const double x   = bias ? (double)X[i] + (double)(*bias)[i & colsMask] : (double)X[i];
        const double ref = gelu_ref(x);
        const double err = std::fabs((double)Y[i] - ref);
        if (!(err <= atol + rtol * std::fabs(ref))) {         // also catches NaN
            if (a.ok) std::printf("    first failure at %zu: x=%.6f got %.8f ref %.8f\n",
                                  i, x, Y[i], ref);
            a.ok = false;
        }
        if (err > a.maxErr || std::isnan(err)) a.maxErr = std::isnan(err) ? INFINITY : err;
    }
    return a;
}

template <typename Launcher>
static float benchmark(Launcher launch, int iterations = 100)
{
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < 10; ++i) launch();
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
    double      bytes;
    double      maxErr;     // vs exact GELU in double (-1 = not applicable)
    bool        ok;
};

struct FloatVariant {
    const char* name;
    bool        needs_align16;
    double      atol, rtol;
    std::function<void(const float*, float*, int)> launch;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int N          = (1 << 24) + 3;
    const int THREADS    = 256;
    const int ITERATIONS = 100;
    const int COLS       = 4096;                 // bias length for the fusion test (power of two)

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    const int G_GRID  = occupancy_grid(gelu_grid_stride,        THREADS, numSMs);
    const int G_LB    = occupancy_grid(gelu_launch_bounds,      THREADS, numSMs);
    const int G_UNR   = occupancy_grid(gelu_unroll4,            THREADS, numSMs);
    const int G_F4UNR = occupancy_grid(gelu_float4_unroll4,     THREADS, numSMs);
    const int G_F4GS  = occupancy_grid(gelu_float4_grid_stride, THREADS, numSMs);
    const int G_BIAS  = occupancy_grid(bias_add_kernel,         THREADS, numSMs);
    const int G_GELU2 = occupancy_grid(gelu_after_bias_kernel,  THREADS, numSMs);
    const int G_FUSED = occupancy_grid(fused_bias_gelu,         THREADS, numSMs);

    std::printf("GPU: %s (sm_%d%d), %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n",
                prop.name, prop.major, prop.minor, numSMs, peakGBs);
    std::printf("N = %d floats, threads per block = %d\n\n", N, THREADS);

    auto blocks_for = [&](int work) { return std::max(1, (work + THREADS - 1) / THREADS); };
    auto f4  = [](const float* p) { return reinterpret_cast<const float4*>(p); };
    auto f4w = [](float* p)       { return reinterpret_cast<float4*>(p); };

    // Tolerances: exact variants ~1e-6 relative; tanh family 5e-3; sigmoid 3e-2.
    const double EXACT_A = 1e-6, EXACT_R = 1e-5;
    const double TANH_A  = 5e-3, TANH_R  = 1e-3;
    const double SIG_A   = 3e-2, SIG_R   = 1e-2;

    std::vector<FloatVariant> variants = {
        {"1. Baseline (exact erff)", false, EXACT_A, EXACT_R, [&](const float* x, float* y, int n) {
            gelu_baseline<<<blocks_for(n), THREADS>>>(x, y, n); }},
        {"2. const + __restrict__", false, EXACT_A, EXACT_R, [&](const float* x, float* y, int n) {
            gelu_restrict<<<blocks_for(n), THREADS>>>(x, y, n); }},
        {"3. Grid-stride", false, EXACT_A, EXACT_R, [&](const float* x, float* y, int n) {
            gelu_grid_stride<<<G_GRID, THREADS>>>(x, y, n); }},
        {"4. Grid-stride + launch bounds", false, EXACT_A, EXACT_R, [&](const float* x, float* y, int n) {
            gelu_launch_bounds<<<G_LB, THREADS>>>(x, y, n); }},
        {"5. Grid-stride + unroll x4", false, EXACT_A, EXACT_R, [&](const float* x, float* y, int n) {
            gelu_unroll4<<<G_UNR, THREADS>>>(x, y, n); }},
        {"6. float4 + tail kernel", true, EXACT_A, EXACT_R, [&](const float* x, float* y, int n) {
            const int c = n / 4;
            if (c > 0) gelu_float4<<<blocks_for(c), THREADS>>>(f4(x), f4w(y), c);
            if (n % 4) gelu_tail<<<1, 32>>>(x, y, c * 4, n); }},
        {"7. float4 + grid-stride + unroll x4", true, EXACT_A, EXACT_R, [&](const float* x, float* y, int n) {
            const int c = n / 4;
            if (c > 0) gelu_float4_unroll4<<<G_F4UNR, THREADS>>>(f4(x), f4w(y), c);
            if (n % 4) gelu_tail<<<1, 32>>>(x, y, c * 4, n); }},
        {"8. float4 + grid-stride + tail", true, EXACT_A, EXACT_R, [&](const float* x, float* y, int n) {
            gelu_float4_grid_stride<<<G_F4GS, THREADS>>>(x, y, n); }},
        {"10. Tanh approx (tanhf)", false, TANH_A, TANH_R, [&](const float* x, float* y, int n) {
            gelu_formula_kernel<10><<<blocks_for(n), THREADS>>>(x, y, n); }},
        {"11. Simplified x*sigmoid(2u)+FMA", false, TANH_A, TANH_R, [&](const float* x, float* y, int n) {
            gelu_formula_kernel<11><<<blocks_for(n), THREADS>>>(x, y, n); }},
        {"12. Fast intrinsics (__expf)", false, TANH_A, TANH_R, [&](const float* x, float* y, int n) {
            gelu_formula_kernel<12><<<blocks_for(n), THREADS>>>(x, y, n); }},
        {"13. Hardware tanh.approx", false, TANH_A, TANH_R, [&](const float* x, float* y, int n) {
            gelu_formula_kernel<13><<<blocks_for(n), THREADS>>>(x, y, n); }},
        {"14. Sigmoid approx (1.702x)", false, SIG_A, SIG_R, [&](const float* x, float* y, int n) {
            gelu_formula_kernel<14><<<blocks_for(n), THREADS>>>(x, y, n); }},
    };

    // ---------------- Buffers ----------------
    std::vector<float> h_X(N), h_Y(N), h_bias(COLS);
    initialize_data(h_X);
    for (int c = 0; c < COLS; ++c) h_bias[c] = static_cast<float>((c % 64) - 32) / 64.0f;   // -0.5 .. 0.48

    float *d_X = nullptr, *d_Y = nullptr, *d_T = nullptr, *d_bias = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_T, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, COLS * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), COLS * sizeof(float), cudaMemcpyHostToDevice));
    const bool aligned = is_aligned16(d_X) && is_aligned16(d_Y);

    std::vector<Result> results;
    const double fp32Bytes = 2.0 * N * sizeof(float);

    // ---------------- 0. Memory reference (ReLU) ----------------
    results.push_back({"0. Memory reference (ReLU)",
                       benchmark([&]() { relu_reference<<<blocks_for(N), THREADS>>>(d_X, d_Y, N); }, ITERATIONS),
                       fp32Bytes, -1.0, true});

    // ---------------- FP32 variants ----------------
    for (const FloatVariant& v : variants) {
        if (v.needs_align16 && !aligned) { std::printf("skip %s: not 16-byte aligned\n", v.name); continue; }
        fill_nan(d_Y, N * sizeof(float));
        v.launch(d_X, d_Y, N);
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, N * sizeof(float), cudaMemcpyDeviceToHost));
        const Accuracy acc = check(h_X, h_Y, v.atol, v.rtol);
        const float ms = benchmark([&]() { v.launch(d_X, d_Y, N); }, ITERATIONS);
        results.push_back({v.name, ms, fp32Bytes, acc.maxErr, acc.ok});
    }

    // ---------------- 9. Fusion: bias + GELU ----------------
    {
        const int NF = (N / COLS) * COLS;                       // whole rows only
        std::vector<float> xf(h_X.begin(), h_X.begin() + NF), yf(NF);
        auto unfused = [&]() {
            bias_add_kernel<<<G_BIAS, THREADS>>>(d_X, d_bias, d_T, NF, COLS - 1);
            gelu_after_bias_kernel<<<G_GELU2, THREADS>>>(d_T, d_Y, NF);
        };
        auto fused = [&]() { fused_bias_gelu<<<G_FUSED, THREADS>>>(d_X, d_bias, d_Y, NF, COLS - 1); };

        fill_nan(d_Y, N * sizeof(float));
        unfused();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(yf.data(), d_Y, NF * sizeof(float), cudaMemcpyDeviceToHost));
        Accuracy aU = check(xf, yf, TANH_A, TANH_R, &h_bias, COLS - 1);
        results.push_back({"9a. Bias + GELU (2 kernels)", benchmark(unfused, ITERATIONS),
                           4.0 * NF * sizeof(float), aU.maxErr, aU.ok});

        fill_nan(d_Y, N * sizeof(float));
        fused();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(yf.data(), d_Y, NF * sizeof(float), cudaMemcpyDeviceToHost));
        Accuracy aF = check(xf, yf, TANH_A, TANH_R, &h_bias, COLS - 1);
        results.push_back({"9b. Fused bias + GELU", benchmark(fused, ITERATIONS),
                           2.0 * NF * sizeof(float), aF.maxErr, aF.ok});
    }

    // ---------------- 15. FP16 and 16. BF16 ----------------
    {
        std::vector<__half> hx(N), hy(N);
        std::vector<__nv_bfloat16> bx(N), by(N);
        std::vector<float> xh(N), yh(N), xb(N), yb(N);
        for (int i = 0; i < N; ++i) {
            hx[i] = __float2half(h_X[i]);     xh[i] = __half2float(hx[i]);
            bx[i] = __float2bfloat16(h_X[i]); xb[i] = __bfloat162float(bx[i]);
        }
        __half *dhx, *dhy;  __nv_bfloat16 *dbx, *dby;
        CUDA_CHECK(cudaMalloc(&dhx, N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dhy, N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dbx, N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dby, N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(dhx, hx.data(), N * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dbx, bx.data(), N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        const int blocks2 = blocks_for(std::max(1, N / 2));
        const double halfBytes = 2.0 * N * 2;

        auto run_half = [&]() { gelu_half2<<<blocks2, THREADS>>>(dhx, dhy, N); };
        fill_nan(dhy, N * sizeof(__half));
        run_half();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(hy.data(), dhy, N * sizeof(__half), cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; ++i) yh[i] = __half2float(hy[i]);
        Accuracy aH = check(xh, yh, 1e-2, 1e-2);              // half rounding (~1e-3 rel) + tanh form
        results.push_back({"15. FP16 half2 (fast tanh form)", benchmark(run_half, ITERATIONS),
                           halfBytes, aH.maxErr, aH.ok});

        auto run_bf16 = [&]() { gelu_bf16x2<<<blocks2, THREADS>>>(dbx, dby, N); };
        fill_nan(dby, N * sizeof(__nv_bfloat16));
        run_bf16();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(by.data(), dby, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; ++i) yb[i] = __bfloat162float(by[i]);
        Accuracy aB = check(xb, yb, 3e-2, 1e-2);              // bf16 rounding (~4e-3 rel) + tanh form
        results.push_back({"16. BF16 bfloat162 (fast tanh form)", benchmark(run_bf16, ITERATIONS),
                           halfBytes, aB.maxErr, aB.ok});

        CUDA_CHECK(cudaFree(dhx)); CUDA_CHECK(cudaFree(dhy));
        CUDA_CHECK(cudaFree(dbx)); CUDA_CHECK(cudaFree(dby));
    }

    // ---------------- Results table ----------------
    float base_ms = 0.0f, relu_ms = results.front().ms;
    for (const Result& r : results) if (r.name[0] == '1' && r.name[1] == '.') base_ms = r.ms;

    std::printf("%-40s %8s %8s %7s %8s %8s %11s  %s\n",
                "Strategy", "ms", "GB/s", "%peak", "vs base", "vs ReLU", "max error", "check");
    std::printf("%s\n", std::string(106, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        all_ok = all_ok && r.ok;
        char err[32];
        if (r.maxErr < 0) std::snprintf(err, sizeof(err), "%11s", "-");
        else              std::snprintf(err, sizeof(err), "%11.2e", r.maxErr);
        std::printf("%-40s %8.4f %8.1f %6.1f%% %7.2fx %7.2fx %s  %s\n",
                    r.name, r.ms, gbs, peakGBs > 0 ? 100.0 * gbs / peakGBs : 0.0,
                    base_ms > 0 ? base_ms / r.ms : 0.0, r.ms / relu_ms, err, r.ok ? "PASS" : "FAIL");
    }
    std::printf("\nvs ReLU = time / ReLU time. ~1.00x means the GELU math is hidden behind memory.\n");
    std::printf("max error = max |result - exact GELU (double)|; approximations are SUPPOSED to differ.\n");

    // ---------------- Tail tests ----------------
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
            if (!check(x, y, v.atol, v.rtol).ok) { ok = false; std::printf("    %s failed at n = %d\n", v.name, n); break; }
        }
        all_ok = all_ok && ok;
        std::printf("  %-40s %s\n", v.name, ok ? "PASS" : "FAIL");
    }

    std::printf("\nOverall validation: %s\n", all_ok ? "ALL PASS" : "SOME TESTS FAILED");

    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_T));
    CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_X));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


/* ============================================================================
   COMPARISON OF ALL STRATEGIES — GELU ONLY
   ============================================================================

   Strategy                        What it contains                         Optimization type                         Use it when / why                                 Expected effect on GELU
   ------------------------------  ---------------------------------------  ----------------------------------------  ------------------------------------------------  ------------------------------------------
   0. ReLU reference               Same bytes, no math                      None: the memory floor                    Always: shows if GELU math is visible             The fastest possible FP32 time
   1. Baseline (exact erff)        1 thread/elem, erff                      Coalescing                                Exact GELU needed (PyTorch default)               = ReLU if memory-bound; slower if not
   2. const + __restrict__         Aliasing info                            Read-only / aliasing                      Always (not in-place)                             Same as 1
   3. Grid-stride                  Fixed grid, loop                         Work distribution                         Huge / unknown N                                  Same as 1
   4. + __launch_bounds__          Register budget                          Occupancy hint                            Register-limited kernels                          Little or none (check -Xptxas -v)
   5. + unroll x4 (loads first)    4 independent erff chains                MLP + INSTRUCTION-LEVEL PARALLELISM       GELU slower than ReLU (math latency visible)      Can help more than for ReLU
   6. float4 + tail kernel         4 elements / thread                      Vectorized access + ILP                   Instruction overhead visible                      Small gain, GPU-dependent
   7. float4 + unroll x4           16 elements / thread                     Vectorized access + max ILP               Compute gap still visible after 6                 Small gain or loss (registers)
   8. float4 + tail (1 kernel)     float4 loop + scalar tail                Vectorized access                         Production float4 for any N                       Same as 6
   9. Fusion: bias + GELU          Linear epilogue in one kernel            TRAFFIC REDUCTION 16 -> 8 B/elem          Always in an MLP (better: inside the GEMM)        ~2x vs 2 kernels                  <-- BIG
  10. Tanh approx (tanhf)          GPT-2 / BERT formula                     APPROXIMATE MATH                          Model trained with approximate='tanh'             Faster than erff if math is visible; err small
  11. Simplified x*sigmoid(2u)     Rewritten formula, x^2 once, FMA         ALGEBRAIC SIMPLIFICATION + CSE + FMA      Always before intrinsics: fewer operations        Faster than 10, same accuracy
  12. Fast intrinsics              __expf, __fdividef (clamped)             FAST MATH INTRINSICS                      A few ulp extra error acceptable                  Faster than 11; tiny extra error
  13. Hardware tanh.approx         1 SFU instruction + 1 FMA (sm_75+)       FAST INTRINSIC (PTX) + FMA                Turing+ and tanh form acceptable                  Fewest instructions of the tanh family
  14. Sigmoid approx               x * sigmoid(1.702x)                      APPROXIMATE MATH (coarse)                 Model trained with it; cost lower bound           Cheapest; error ~2e-2 (not a drop-in)
  15. FP16 half2 + fast form       2-byte storage, FP32 math                PRECISION SELECTION 8 -> 4 B/elem         FP16 inference / AMP                              ~2x vs FP32 if the math keeps up  <-- BIG
  16. BF16 + fast form             2-byte storage, FP32 range               PRECISION SELECTION 8 -> 4 B/elem         BF16 training / inference                         ~2x vs FP32 if the math keeps up  <-- BIG

   WHAT IS NEW COMPARED WITH ReLU / VECTOR ADD
     - Instruction-level strategies finally matter: approximate math (10, 14), algebraic simplification,
       CSE and FMA (11), fast intrinsics (12, 13), ILP from unrolling / float4 (5–7).
     - Every speed-up has an ACCURACY price: read the "max error" column next to the time.
     - The "vs ReLU" column is the key diagnostic:
         ~1.0x  -> memory-bound: only fusion and precision help (same as ReLU).
         >1.0x  -> the math is visible: 10–14 and ILP close the gap toward 1.0x.
     - In FP16 / BF16 the bytes halve but the math does not, so the math share grows:
       that is where the fast formulas (12, 13) pay off most.

   SUMMARY FOR GELU
     Must have:        Coalescing (1).
     Big wins:         Fusion into the previous op / GEMM epilogue (9); FP16 / BF16 (15, 16).
     Math wins:        Simplified formula + FMA (11), then fast intrinsics or hardware tanh (12, 13),
                       IF the "vs ReLU" column shows the math is visible on your GPU.
     Accuracy rule:    use the formula the model was TRAINED with (exact vs tanh);
                       fast intrinsics on top are almost always acceptable for activations.
     Do not:           compile the whole program with -use_fast_math to "speed up GELU":
                       it changes every kernel's math; choose fast functions per call instead.
   ============================================================================ */
