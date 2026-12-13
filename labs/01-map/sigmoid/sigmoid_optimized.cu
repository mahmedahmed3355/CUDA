// ============================================================================
//  SIGMOID ACTIVATION — OPTIMIZATION STRATEGIES (Map / Transformation pattern)
// ============================================================================
//  y = sigmoid(x) = 1 / (1 + exp(-x))
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo sigmoid_optimized.cu -o sigmoid
//           (no -use_fast_math: precise vs fast math is compared per variant)
//  Run:     ./sigmoid
//
//  WHERE SIGMOID SITS BETWEEN ReLU AND GELU:
//    Bytes: same as ReLU (read 4, write 4).
//    Math:  one exp + one division  (~10–20 instructions with precise expf and
//           IEEE division) — more than ReLU (1), less than exact GELU (erf).
//    So it is usually still memory-bound in FP32, but the exp and the division
//    are visible on some GPUs and clearly visible in FP16 / BF16.
//
//  WHAT IS SPECIAL ABOUT SIGMOID (and why this file exists):
//    - The output is BOUNDED in (0, 1): the tails approach 0 and 1, so
//      absolute error is small but RELATIVE error in the left tail matters
//      (sigmoid(-20) ~ 2e-9) — e.g. for losses; that is why log-sigmoid and
//      BCE-with-logits exist.
//    - Exact identity: sigmoid(x) = 0.5 + 0.5 * tanh(x / 2)
//      -> the hardware tanh instruction gives a 3-instruction sigmoid.
//    - Saturation intrinsic: __saturatef(v) clamps to [0, 1] for free,
//      ideal for the "hard sigmoid" approximation.
//    - Native half2 math: h2exp / h2rcp compute 2 values per instruction in FP16.
//    - Real-world fusion: SiLU / Swish = x * sigmoid(x), and SwiGLU =
//      silu(gate) * up — the MLP activation of LLaMA-style models.
//
//  Strategy list:
//     0. Memory reference: ReLU (same bytes, ~no math)
//     1. Baseline: 1 / (1 + expf(-x)), one thread / element
//     2. const + __restrict__
//     3. Grid-stride loop
//     4. Grid-stride + __launch_bounds__
//     5. Grid-stride + unroll x4 (loads first)
//     6. float4 + tail kernel
//     7. float4 + grid-stride + unroll x4
//     8. float4 + grid-stride + tail (one kernel)
//     9. Kernel fusion: SwiGLU = silu(gate) * up (3 kernels vs 1)
//    ---- instruction-level / numerical strategies ----
//    10. Branch-free stable form (predicated select)
//    11. Fast intrinsics: __expf + __fdividef
//    12. Hardware tanh form: 0.5 + 0.5 * tanh.approx(x/2)
//    13. Hard sigmoid with __saturatef (saturation / clamping)
//    14. FP16 native half2 math (h2exp, h2rcp)
//    15. BF16 (bfloat162), math in FP32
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
// SIGMOID FORMULAS (device functions)
// ============================================================

// Precise: expf (accurate, ~10 instructions) + IEEE division.
// IEEE float handles the extremes correctly: expf(100) = inf -> 1/inf = 0.
__device__ __forceinline__ float sigmoid_precise(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

// Branch-free numerically stable form:
//   x >= 0:  1 / (1 + e^-x)
//   x <  0:  e^x / (1 + e^x)          (same value, exp never overflows)
// With e = exp(-|x|) <= 1, both cases share one exp and one division; the
// choice compiles to a SELECT (predicated), not a divergent branch.
__device__ __forceinline__ float sigmoid_stable(float x)
{
    const float e = expf(-fabsf(x));
    const float r = 1.0f / (1.0f + e);
    return (x >= 0.0f) ? r : e * r;
}

// Fast intrinsics: hardware exp approximation + fast division.
// __fdividef returns 0 for denominators above 2^126, so the exponent is
// clamped at 80 (e^80 ~ 5.5e34): sigmoid(-80) ~ 1.8e-35, effectively 0.
__device__ __forceinline__ float sigmoid_fast(float x)
{
    return __fdividef(1.0f, 1.0f + __expf(fminf(-x, 80.0f)));
}

// Hardware tanh (Turing sm_75 and newer); falls back to tanhf.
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

// Exact identity sigmoid(x) = 0.5 + 0.5 * tanh(x / 2): MUL + MUFU.TANH + FMA.
__device__ __forceinline__ float sigmoid_tanh_hw(float x)
{
    return fmaf(0.5f, tanh_hw(0.5f * x), 0.5f);
}

// Hard sigmoid (PyTorch nn.Hardsigmoid): clamp(x / 6 + 0.5, 0, 1).
// __saturatef clamps to [0, 1] as part of the instruction: FMA + saturate.
__device__ __forceinline__ float sigmoid_hard(float x)
{
    return __saturatef(fmaf(x, 1.0f / 6.0f, 0.5f));
}

__device__ __forceinline__ float4 sigmoid4(const float4 v)
{
    return make_float4(sigmoid_precise(v.x), sigmoid_precise(v.y),
                       sigmoid_precise(v.z), sigmoid_precise(v.w));
}


// ============================================================
// 0. MEMORY REFERENCE: ReLU
// ============================================================
// Same bytes as sigmoid, ~no math. "vs ReLU" ~1.0x means the exp and the
// division are hidden behind memory; > 1.0x means the math is visible.

__global__ void relu_reference(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) Y[idx] = fmaxf(0.0f, X[idx]);
}


// ============================================================
// 1. BASELINE: PRECISE SIGMOID, ONE THREAD PER ELEMENT
// ============================================================
// What:   1 / (1 + expf(-x)) per element.
// Memory optimization: COALESCING.
// Use when: reference behaviour (matches torch.sigmoid in FP32 closely).
// Why:    accurate (a few ulp), simple; shows whether exp + division cost shows.
//
// Advantages:   accurate, simple, coalesced; IEEE handles both tails.
// Disadvantages: precise expf + IEEE division ~ 10–20 instructions.

__global__ void sigmoid_baseline(const float* X, float* Y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) Y[idx] = sigmoid_precise(X[idx]);
}


// ============================================================
// 2. CONST + RESTRICT
// ============================================================
// What:   aliasing / read-only promises.  Memory optimization: read-only info.
// Use when: always (not for in-place calls).  Why: free.
// Advantages: alias analysis.  Disadvantages: no guaranteed gain.

__global__ void sigmoid_restrict(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) Y[idx] = sigmoid_precise(X[idx]);
}


// ============================================================
// 3. GRID-STRIDE LOOP
// ============================================================
// What:   occupancy-sized grid looping over the data.
// Use when: huge / unknown N.  Why: flexible, base for coarsening.
// Advantages: any N with a fixed grid.  Disadvantages: loop overhead.

__global__ void sigmoid_grid_stride(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) Y[i] = sigmoid_precise(X[i]);
}


// ============================================================
// 4. GRID-STRIDE + LAUNCH BOUNDS
// ============================================================
// What:   register budget hint.  Use when: register-limited kernels.
// Why:    sigmoid uses few registers: expect no change.
// Advantages: guides allocation.  Disadvantages: possible spills when too tight.

__global__ __launch_bounds__(256, 2)
void sigmoid_launch_bounds(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) Y[i] = sigmoid_precise(X[i]);
}


// ============================================================
// 5. GRID-STRIDE + UNROLL x4 (LOADS FIRST)
// ============================================================
// What:   4 loads first, then 4 independent exp + division chains.
// Optimization: memory-level parallelism + INSTRUCTION-LEVEL PARALLELISM
//   (the division has long latency; independent chains hide it).
// Use when: "vs ReLU" > 1.0x.  Why: overlaps math latency.
// Advantages: ILP for loads and math.  Disadvantages: more registers.

__global__ void sigmoid_unroll4(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    int i = idx;
    for (; i + 3 * stride < N; i += 4 * stride) {
        const float a = X[i], b = X[i + stride], c = X[i + 2 * stride], d = X[i + 3 * stride];
        Y[i]              = sigmoid_precise(a);
        Y[i + stride]     = sigmoid_precise(b);
        Y[i + 2 * stride] = sigmoid_precise(c);
        Y[i + 3 * stride] = sigmoid_precise(d);
    }
    for (; i < N; i += stride) Y[i] = sigmoid_precise(X[i]);
}


// ============================================================
// SCALAR TAIL KERNEL (float4 variants 6 and 7)
// ============================================================

__global__ void sigmoid_tail(const float* __restrict__ X, float* __restrict__ Y, int start, int N)
{
    const int i = start + threadIdx.x;
    if (i < N) Y[i] = sigmoid_precise(X[i]);
}


// ============================================================
// 6. FLOAT4 + TAIL KERNEL
// ============================================================
// What:   4 elements per thread with 16-byte loads/stores.
// Optimization: vectorized access + alignment + ILP (4 independent chains).
// Use when: instruction overhead visible.  Why: fewer memory instructions.
// Advantages: fewer instructions, built-in ILP.  Disadvantages: alignment, tail.

__global__ void sigmoid_float4(const float4* __restrict__ X, float4* __restrict__ Y, int count)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) Y[idx] = sigmoid4(X[idx]);
}


// ============================================================
// 7. FLOAT4 + GRID-STRIDE + UNROLL x4
// ============================================================
// What:   16 elements per thread per iteration, loads first.
// Optimization: vectorized access + max ILP.
// Use when: the compute gap remains after 6.  Disadvantages: register pressure.

__global__ void sigmoid_float4_unroll4(const float4* __restrict__ X, float4* __restrict__ Y, int count)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    int i = idx;
    for (; i + 3 * stride < count; i += 4 * stride) {
        const float4 a = X[i], b = X[i + stride], c = X[i + 2 * stride], d = X[i + 3 * stride];
        Y[i] = sigmoid4(a);  Y[i + stride] = sigmoid4(b);
        Y[i + 2 * stride] = sigmoid4(c);  Y[i + 3 * stride] = sigmoid4(d);
    }
    for (; i < count; i += stride) Y[i] = sigmoid4(X[i]);
}


// ============================================================
// 8. FLOAT4 + GRID-STRIDE + TAIL (ONE KERNEL)
// ============================================================
// What:   float4 loop + scalar tail in one launch.  Use when: production float4.

__global__ void sigmoid_float4_grid_stride(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const float4* X4 = reinterpret_cast<const float4*>(X);
    float4*       Y4 = reinterpret_cast<float4*>(Y);
    const int count = N / 4, idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (int v = idx; v < count; v += stride) Y4[v] = sigmoid4(X4[v]);
    for (int k = count * 4 + idx; k < N; k += stride) Y[k] = sigmoid_precise(X[k]);
}


// ============================================================
// 9. KERNEL FUSION: SwiGLU = silu(gate) * up
// ============================================================
// What:   the MLP activation of LLaMA-style models:
//           silu(g) = g * sigmoid(g)          (also called Swish)
//           Y      = silu(G) * U
//         Unfused (3 kernels):  S = sigmoid(G)   T = G * S   Y = T * U
//         Fused   (1 kernel):   Y = G * sigmoid(G) * U
// Memory optimization: TRAFFIC REDUCTION.
//   Unfused: 8 + 12 + 12 = 32 bytes per element (two temporaries S and T).
//   Fused:   read G, read U, write Y = 12 bytes per element.
//   Expected ~2.7x — the largest fusion gain in this series.
// Use when: always in gated MLPs (often fused further into the GEMM epilogue).
// Why:    three memory-bound passes collapse into one.
//
// Advantages:   removes two temporaries, two launches, 20 bytes per element.
// Disadvantages: the backward pass needs G (and recomputes sigmoid) — usually
//   cheaper than storing S and T.

__global__ void sigmoid_pass(const float* __restrict__ G, float* __restrict__ S, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) S[i] = sigmoid_precise(G[i]);
}

__global__ void mul_pass(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) C[i] = A[i] * B[i];
}

__global__ void fused_swiglu(const float* __restrict__ G, const float* __restrict__ U,
                             float* __restrict__ Y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) {
        const float g = G[i];
        Y[i] = (g * sigmoid_precise(g)) * U[i];          // same operation order as the 3 kernels
    }
}


// ============================================================
// 10–13. INSTRUCTION-LEVEL / NUMERICAL STRATEGIES
// ============================================================
// Same structure as the baseline (one thread per element); only the formula
// changes. Compare speed with 1 and 0, and read the error column.
//
// 10. BRANCH-FREE STABLE FORM (predicated select)
//   What: e = exp(-|x|); r = 1/(1+e); y = x >= 0 ? r : e*r.
//   Optimization type: BRANCH ELIMINATION / PREDICATED EXECUTION (the ternary
//     compiles to a select, no warp divergence even with mixed signs).
//   Use when: building log-sigmoid, softplus, BCE-with-logits, where the naive
//     form overflows or loses precision. For plain sigmoid in IEEE float the
//     naive form is already safe (exp -> inf -> 1/inf = 0), so expect the same
//     accuracy and a slightly higher cost (fabs, select, extra multiply).
//   Disadvantages: a few extra instructions for no gain in plain sigmoid.
//
// 11. FAST INTRINSICS (__expf, __fdividef)
//   What: hardware exp approximation + fast division, exponent clamped at 80.
//   Optimization type: FAST MATH INTRINSICS (per call).
//   Use when: a few ulp extra error is fine (activations: almost always).
//   Why: the precise expf and the IEEE division are the whole math cost.
//   Disadvantages: slightly larger relative error, especially in the far left tail.
//
// 12. HARDWARE TANH FORM: 0.5 + 0.5 * tanh.approx(x / 2)
//   What: exact identity, evaluated with ONE special-function instruction
//     plus one multiply and one FMA. No exp, no division at all.
//   Optimization type: ALGEBRAIC IDENTITY + FAST INTRINSIC (PTX) + FMA.
//   Use when: Turing+ (sm_75), and absolute error ~1e-4 is fine (activations).
//   Why: the fewest instructions of any accurate-enough sigmoid.
//   Disadvantages: tanh.approx relative error ~2^-11 -> absolute error ~1e-4;
//     poor RELATIVE accuracy in the far left tail (values near 0).
//
// 13. HARD SIGMOID with __saturatef
//   What: clamp(x/6 + 0.5, 0, 1) as one FMA with saturation.
//   Optimization type: SATURATION / CLAMPING + APPROXIMATE MATH.
//   Use when: the model uses Hardsigmoid / Hardswish (MobileNetV3, quantized
//     and mobile models) — then it is the definition, not an approximation.
//   Why: the cheapest possible bounded curve, exact in INT8 pipelines.
//   Disadvantages: max error vs real sigmoid ~0.07 — not a drop-in replacement.

template <int MODE>
__device__ __forceinline__ float sigmoid_mode(float x)
{
    if constexpr (MODE == 10) return sigmoid_stable(x);
    else if constexpr (MODE == 11) return sigmoid_fast(x);
    else if constexpr (MODE == 12) return sigmoid_tanh_hw(x);
    else                           return sigmoid_hard(x);
}

template <int MODE>
__global__ void sigmoid_formula_kernel(const float* __restrict__ X, float* __restrict__ Y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) Y[idx] = sigmoid_mode<MODE>(X[idx]);
}


// ============================================================
// 14. FP16 NATIVE half2 MATH (h2exp, h2rcp)
// ============================================================
// What:   storage AND math in FP16: each instruction processes 2 values
//         (h2exp, __hadd2, h2rcp). Thread 0 handles an odd last element.
// Memory optimization: PRECISION SELECTION — 4 bytes per element instead of 8.
// Instruction optimization: PACKED (SIMD) HALF2 ARITHMETIC — half the
//   instructions of the FP32 path.
// Use when: FP16 inference; sigmoid outputs in (0,1) fit FP16 well.
// Why:    halves bytes AND instructions; h2exp overflows to inf for x < ~-11,
//   and h2rcp(inf) = 0, which is the correct limit.
//
// Advantages:   ~2x less traffic, ~2x fewer math instructions.
// Disadvantages: FP16 precision (~3 decimal digits); approximate h2exp / h2rcp.

__global__ void sigmoid_half2(const __half* __restrict__ X, __half* __restrict__ Y, int N)
{
    const __half2* X2 = reinterpret_cast<const __half2*>(X);
    __half2*       Y2 = reinterpret_cast<__half2*>(Y);
    const int n2 = N / 2, idx = blockIdx.x * blockDim.x + threadIdx.x;
    const __half2 one = __float2half2_rn(1.0f);
    if (idx < n2) {
        Y2[idx] = h2rcp(__hadd2(one, h2exp(__hneg2(X2[idx]))));
    }
    if ((N & 1) && idx == 0) {
        Y[N - 1] = __float2half(sigmoid_fast(__half2float(X[N - 1])));
    }
}


// ============================================================
// 15. BF16 (bfloat162), MATH IN FP32
// ============================================================
// What:   bfloat16 storage, math in FP32 with the fast form, rounded once.
//         (Native bf16 math intrinsics need sm_80+; FP32 math is portable.)
// Memory optimization: PRECISION SELECTION — 4 bytes per element.
// Use when: BF16 training / inference.
// Advantages:   ~2x less traffic, FP32 range.
// Disadvantages: bf16 rounding (~2–3 decimal digits).

__global__ void sigmoid_bf16x2(const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y, int N)
{
    const __nv_bfloat162* X2 = reinterpret_cast<const __nv_bfloat162*>(X);
    __nv_bfloat162*       Y2 = reinterpret_cast<__nv_bfloat162*>(Y);
    const int n2 = N / 2, idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        const float2 f = __bfloat1622float2(X2[idx]);
        Y2[idx] = __floats2bfloat162_rn(sigmoid_fast(f.x), sigmoid_fast(f.y));
    }
    if ((N & 1) && idx == 0) Y[N - 1] = __float2bfloat16(sigmoid_fast(__bfloat162float(X[N - 1])));
}


// ============================================================
// HOST UTILITIES
// ============================================================

static void initialize_data(std::vector<float>& X)
{
    // -16.0 .. 15.99 in steps of 1/128: covers both saturated tails.
    for (size_t i = 0; i < X.size(); ++i)
        X[i] = static_cast<float>(static_cast<int>(i % 4096) - 2048) / 128.0f;
}

static double sigmoid_ref(double x) { return 1.0 / (1.0 + std::exp(-x)); }

static void fill_nan(void* d_ptr, size_t bytes) { CUDA_CHECK(cudaMemset(d_ptr, 0xFF, bytes)); }

static bool is_aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

struct Accuracy { double maxAbs; double maxRelLeft; bool ok; };

// PASS if |err| <= atol + rtol*|ref| everywhere. Also reports the worst RELATIVE
// error in the left tail (x < -4, where outputs are tiny) — the weak spot of
// fast and tanh-based forms.
static Accuracy check(const std::vector<float>& X, const std::vector<float>& Y, double atol, double rtol)
{
    Accuracy a{0.0, 0.0, true};
    for (size_t i = 0; i < X.size(); ++i) {
        const double ref = sigmoid_ref(X[i]);
        const double err = std::fabs((double)Y[i] - ref);
        if (!(err <= atol + rtol * std::fabs(ref))) {
            if (a.ok) std::printf("    first failure at %zu: x=%.6f got %.9g ref %.9g\n", i, X[i], Y[i], ref);
            a.ok = false;
        }
        a.maxAbs = std::isnan(err) ? INFINITY : std::max(a.maxAbs, err);
        if (X[i] < -4.0f && ref > 0) a.maxRelLeft = std::max(a.maxRelLeft, err / ref);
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
    float  ms;
    double bytes;
    double maxAbs;       // -1 = not applicable
    double maxRelLeft;
    bool   ok;
};

struct FloatVariant {
    const char* name;
    bool   needs_align16;
    double atol, rtol;
    std::function<void(const float*, float*, int)> launch;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int N = (1 << 24) + 3, THREADS = 256, ITERATIONS = 100;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    const int G_GRID  = occupancy_grid(sigmoid_grid_stride,        THREADS, numSMs);
    const int G_LB    = occupancy_grid(sigmoid_launch_bounds,      THREADS, numSMs);
    const int G_UNR   = occupancy_grid(sigmoid_unroll4,            THREADS, numSMs);
    const int G_F4UNR = occupancy_grid(sigmoid_float4_unroll4,     THREADS, numSMs);
    const int G_F4GS  = occupancy_grid(sigmoid_float4_grid_stride, THREADS, numSMs);
    const int G_SIG   = occupancy_grid(sigmoid_pass,               THREADS, numSMs);
    const int G_MUL   = occupancy_grid(mul_pass,                   THREADS, numSMs);
    const int G_SWI   = occupancy_grid(fused_swiglu,               THREADS, numSMs);

    std::printf("GPU: %s (sm_%d%d), %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n",
                prop.name, prop.major, prop.minor, numSMs, peakGBs);
    std::printf("N = %d floats, threads per block = %d\n\n", N, THREADS);

    auto blocks_for = [&](int work) { return std::max(1, (work + THREADS - 1) / THREADS); };
    auto f4  = [](const float* p) { return reinterpret_cast<const float4*>(p); };
    auto f4w = [](float* p)       { return reinterpret_cast<float4*>(p); };

    const double PREC_A = 1e-7, PREC_R = 1e-6;     // precise expf + IEEE division
    const double FAST_A = 1e-7, FAST_R = 1e-5;     // __expf + __fdividef
    const double TANH_A = 1e-3, TANH_R = 1e-3;     // tanh.approx
    const double HARD_A = 8e-2, HARD_R = 0.0;      // hard sigmoid (max error ~0.069)

    std::vector<FloatVariant> variants = {
        {"1. Baseline (expf + division)", false, PREC_A, PREC_R, [&](const float* x, float* y, int n) {
            sigmoid_baseline<<<blocks_for(n), THREADS>>>(x, y, n); }},
        {"2. const + __restrict__", false, PREC_A, PREC_R, [&](const float* x, float* y, int n) {
            sigmoid_restrict<<<blocks_for(n), THREADS>>>(x, y, n); }},
        {"3. Grid-stride", false, PREC_A, PREC_R, [&](const float* x, float* y, int n) {
            sigmoid_grid_stride<<<G_GRID, THREADS>>>(x, y, n); }},
        {"4. Grid-stride + launch bounds", false, PREC_A, PREC_R, [&](const float* x, float* y, int n) {
            sigmoid_launch_bounds<<<G_LB, THREADS>>>(x, y, n); }},
        {"5. Grid-stride + unroll x4", false, PREC_A, PREC_R, [&](const float* x, float* y, int n) {
            sigmoid_unroll4<<<G_UNR, THREADS>>>(x, y, n); }},
        {"6. float4 + tail kernel", true, PREC_A, PREC_R, [&](const float* x, float* y, int n) {
            const int c = n / 4;
            if (c > 0) sigmoid_float4<<<blocks_for(c), THREADS>>>(f4(x), f4w(y), c);
            if (n % 4) sigmoid_tail<<<1, 32>>>(x, y, c * 4, n); }},
        {"7. float4 + grid-stride + unroll x4", true, PREC_A, PREC_R, [&](const float* x, float* y, int n) {
            const int c = n / 4;
            if (c > 0) sigmoid_float4_unroll4<<<G_F4UNR, THREADS>>>(f4(x), f4w(y), c);
            if (n % 4) sigmoid_tail<<<1, 32>>>(x, y, c * 4, n); }},
        {"8. float4 + grid-stride + tail", true, PREC_A, PREC_R, [&](const float* x, float* y, int n) {
            sigmoid_float4_grid_stride<<<G_F4GS, THREADS>>>(x, y, n); }},
        {"10. Branch-free stable form", false, PREC_A, PREC_R, [&](const float* x, float* y, int n) {
            sigmoid_formula_kernel<10><<<blocks_for(n), THREADS>>>(x, y, n); }},
        {"11. Fast intrinsics (__expf)", false, FAST_A, FAST_R, [&](const float* x, float* y, int n) {
            sigmoid_formula_kernel<11><<<blocks_for(n), THREADS>>>(x, y, n); }},
        {"12. Hardware tanh form", false, TANH_A, TANH_R, [&](const float* x, float* y, int n) {
            sigmoid_formula_kernel<12><<<blocks_for(n), THREADS>>>(x, y, n); }},
        {"13. Hard sigmoid (__saturatef)", false, HARD_A, HARD_R, [&](const float* x, float* y, int n) {
            sigmoid_formula_kernel<13><<<blocks_for(n), THREADS>>>(x, y, n); }},
    };

    // ---------------- Buffers ----------------
    std::vector<float> h_X(N), h_Y(N), h_U(N);
    initialize_data(h_X);
    for (int i = 0; i < N; ++i) h_U[i] = static_cast<float>((i % 97) - 48) / 16.0f;   // "up" projection values

    float *d_X, *d_Y, *d_U, *d_S, *d_T;
    CUDA_CHECK(cudaMalloc(&d_X, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_U, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_S, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_T, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_U, h_U.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    const bool aligned = is_aligned16(d_X) && is_aligned16(d_Y);

    std::vector<Result> results;
    const double fp32Bytes = 2.0 * N * sizeof(float);

    // ---------------- 0. Memory reference ----------------
    results.push_back({"0. Memory reference (ReLU)",
                       benchmark([&]() { relu_reference<<<blocks_for(N), THREADS>>>(d_X, d_Y, N); }, ITERATIONS),
                       fp32Bytes, -1.0, -1.0, true});

    // ---------------- FP32 variants ----------------
    for (const FloatVariant& v : variants) {
        if (v.needs_align16 && !aligned) { std::printf("skip %s: not 16-byte aligned\n", v.name); continue; }
        fill_nan(d_Y, N * sizeof(float));
        v.launch(d_X, d_Y, N);
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, N * sizeof(float), cudaMemcpyDeviceToHost));
        const Accuracy acc = check(h_X, h_Y, v.atol, v.rtol);
        const float ms = benchmark([&]() { v.launch(d_X, d_Y, N); }, ITERATIONS);
        results.push_back({v.name, ms, fp32Bytes, acc.maxAbs, acc.maxRelLeft, acc.ok});
    }

    // ---------------- 9. Fusion: SwiGLU ----------------
    {
        auto unfused = [&]() {
            sigmoid_pass<<<G_SIG, THREADS>>>(d_X, d_S, N);        // S = sigmoid(G)
            mul_pass<<<G_MUL, THREADS>>>(d_X, d_S, d_T, N);       // T = G * S
            mul_pass<<<G_MUL, THREADS>>>(d_T, d_U, d_Y, N);       // Y = T * U
        };
        auto fused = [&]() { fused_swiglu<<<G_SWI, THREADS>>>(d_X, d_U, d_Y, N); };

        auto check_swiglu = [&]() {
            CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, N * sizeof(float), cudaMemcpyDeviceToHost));
            bool ok = true;  double maxAbs = 0.0;
            for (int i = 0; i < N; ++i) {
                const double g = h_X[i], ref = g * sigmoid_ref(g) * h_U[i];
                const double err = std::fabs((double)h_Y[i] - ref);
                if (!(err <= 1e-5 + 1e-5 * std::fabs(ref))) ok = false;
                maxAbs = std::isnan(err) ? INFINITY : std::max(maxAbs, err);
            }
            return std::make_pair(ok, maxAbs);
        };

        fill_nan(d_Y, N * sizeof(float));
        unfused();
        CUDA_KERNEL_CHECK();
        auto u = check_swiglu();
        results.push_back({"9a. SwiGLU (3 kernels)", benchmark(unfused, ITERATIONS),
                           8.0 * N * sizeof(float), u.second, -1.0, u.first});

        fill_nan(d_Y, N * sizeof(float));
        fused();
        CUDA_KERNEL_CHECK();
        auto f = check_swiglu();
        results.push_back({"9b. Fused SwiGLU", benchmark(fused, ITERATIONS),
                           3.0 * N * sizeof(float), f.second, -1.0, f.first});
    }

    // ---------------- 14. FP16 and 15. BF16 ----------------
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

        auto run_half = [&]() { sigmoid_half2<<<blocks2, THREADS>>>(dhx, dhy, N); };
        fill_nan(dhy, N * sizeof(__half));
        run_half();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(hy.data(), dhy, N * sizeof(__half), cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; ++i) yh[i] = __half2float(hy[i]);
        Accuracy aH = check(xh, yh, 2e-3, 1e-2);             // FP16 rounding + approximate h2exp / h2rcp
        results.push_back({"14. FP16 native half2 math", benchmark(run_half, ITERATIONS),
                           halfBytes, aH.maxAbs, aH.maxRelLeft, aH.ok});

        auto run_bf16 = [&]() { sigmoid_bf16x2<<<blocks2, THREADS>>>(dbx, dby, N); };
        fill_nan(dby, N * sizeof(__nv_bfloat16));
        run_bf16();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(by.data(), dby, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; ++i) yb[i] = __bfloat162float(by[i]);
        Accuracy aB = check(xb, yb, 5e-3, 1e-2);             // BF16 rounding (~4e-3 relative)
        results.push_back({"15. BF16 bfloat162 (FP32 math)", benchmark(run_bf16, ITERATIONS),
                           halfBytes, aB.maxAbs, aB.maxRelLeft, aB.ok});

        CUDA_CHECK(cudaFree(dhx)); CUDA_CHECK(cudaFree(dhy));
        CUDA_CHECK(cudaFree(dbx)); CUDA_CHECK(cudaFree(dby));
    }

    // ---------------- Results table ----------------
    float base_ms = 0.0f;
    const float relu_ms = results.front().ms;
    for (const Result& r : results) if (r.name[0] == '1' && r.name[1] == '.') base_ms = r.ms;

    std::printf("%-36s %8s %8s %7s %8s %8s %10s %12s  %s\n",
                "Strategy", "ms", "GB/s", "%peak", "vs base", "vs ReLU", "max abs", "rel (x<-4)", "check");
    std::printf("%s\n", std::string(116, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        all_ok = all_ok && r.ok;
        char e1[24], e2[24];
        if (r.maxAbs < 0)     std::snprintf(e1, sizeof(e1), "%10s", "-");
        else                  std::snprintf(e1, sizeof(e1), "%10.2e", r.maxAbs);
        if (r.maxRelLeft < 0) std::snprintf(e2, sizeof(e2), "%12s", "-");
        else                  std::snprintf(e2, sizeof(e2), "%12.2e", r.maxRelLeft);
        std::printf("%-36s %8.4f %8.1f %6.1f%% %7.2fx %7.2fx %s %s  %s\n",
                    r.name, r.ms, gbs, peakGBs > 0 ? 100.0 * gbs / peakGBs : 0.0,
                    base_ms > 0 ? base_ms / r.ms : 0.0, r.ms / relu_ms, e1, e2, r.ok ? "PASS" : "FAIL");
    }
    std::printf("\nvs ReLU ~1.00x -> exp + division hidden behind memory; > 1.00x -> math visible.\n");
    std::printf("rel (x<-4) = worst relative error where sigmoid is tiny: matters for losses, not activations.\n");
    std::printf("9a moves 32 B/element (two temporaries), 9b moves 12 B/element.\n");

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
        std::printf("  %-36s %s\n", v.name, ok ? "PASS" : "FAIL");
    }

    std::printf("\nOverall validation: %s\n", all_ok ? "ALL PASS" : "SOME TESTS FAILED");

    CUDA_CHECK(cudaFree(d_T)); CUDA_CHECK(cudaFree(d_S)); CUDA_CHECK(cudaFree(d_U));
    CUDA_CHECK(cudaFree(d_Y)); CUDA_CHECK(cudaFree(d_X));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


/* ============================================================================
   COMPARISON OF ALL STRATEGIES — SIGMOID ONLY
   ============================================================================

   Strategy                        What it contains                          Optimization type                           Use it when / why                                Expected effect on sigmoid
   ------------------------------  ----------------------------------------  ------------------------------------------  -----------------------------------------------  ------------------------------------------
   0. ReLU reference               Same bytes, no math                       None: the memory floor                      Always: shows if exp + division are visible      Fastest FP32 time
   1. Baseline                     1 / (1 + expf(-x))                        Coalescing                                  Accurate reference behaviour                     ~ReLU if memory-bound
   2. const + __restrict__         Aliasing info                             Read-only / aliasing                        Always (not in-place)                            Same as 1
   3. Grid-stride                  Fixed grid, loop                          Work distribution                           Huge / unknown N                                 Same as 1
   4. + __launch_bounds__          Register budget                           Occupancy hint                              Register-limited kernels                         No change
   5. + unroll x4                  4 independent exp/div chains              MLP + ILP (hides division latency)          Math visible (vs ReLU > 1)                       Small gain if math visible
   6. float4 + tail                4 elements / thread                       Vectorized access + ILP                     Instruction overhead visible                     Small, GPU-dependent
   7. float4 + unroll x4           16 elements / thread                      Vectorized access + max ILP                 Gap remains after 6                              Small gain or loss
   8. float4 + tail (1 kernel)     float4 loop + scalar tail                 Vectorized access                           Production float4                                Same as 6
   9. Fusion: SwiGLU               silu(gate) * up in one kernel             TRAFFIC REDUCTION 32 -> 12 B/elem            Gated MLPs (LLaMA-style)                         ~2.7x vs 3 kernels               <-- BIGGEST
  10. Branch-free stable form      exp(-|x|) + select                        BRANCH ELIMINATION / PREDICATION            log-sigmoid, softplus, BCE-with-logits           Same accuracy, slightly slower here
  11. Fast intrinsics              __expf + __fdividef (clamped)             FAST MATH INTRINSICS                        Activations (a few ulp OK)                       Removes most of the math cost
  12. Hardware tanh form           0.5 + 0.5*tanh.approx(x/2)                ALGEBRAIC IDENTITY + PTX INTRINSIC + FMA    Turing+, abs error ~1e-4 OK                      Fewest instructions; weak far-tail rel. error
  13. Hard sigmoid                 __saturatef(x/6 + 0.5)                    SATURATION / CLAMPING + APPROX. MATH        Model trained with Hardsigmoid (MobileNetV3)     Cheapest; error ~0.07 (not a drop-in)
  14. FP16 native half2            h2exp, h2rcp: 2 values per instruction    PRECISION + PACKED HALF2 ARITHMETIC         FP16 inference                                   ~2x bytes AND ~2x fewer math instr.  <-- BIG
  15. BF16 (FP32 math)             bf16 storage, fast FP32 math              PRECISION SELECTION 8 -> 4 B/elem           BF16 training / inference                        ~2x vs FP32 if math keeps up        <-- BIG

   WHAT IS NEW COMPARED WITH ReLU / VECTOR ADD / GELU
     - Bounded output (0, 1): judge accuracy with BOTH absolute error and relative error in the
       left tail. Activations care about absolute error; losses care about the tail.
     - Exact identity sigmoid(x) = 0.5 + 0.5 tanh(x/2) turns an exp + a division into ONE
       special-function instruction (12).
     - Saturation intrinsic __saturatef gives the clamp of the hard sigmoid for free (13).
     - Native packed half2 math (14): FP16 halves the bytes AND the math instructions.
     - Branch-free selection (10): the stable form uses a select, not a divergent branch;
       for plain sigmoid it buys nothing in IEEE float — its place is log-sigmoid / BCE.
     - The biggest fusion of the series: SwiGLU removes two temporaries (32 -> 12 B/element).

   SUMMARY FOR SIGMOID
     Must have:         Coalescing (1).
     Big wins:          Fusion into SiLU / SwiGLU or the GEMM epilogue (9); FP16 / BF16 (14, 15).
     Math wins:         Fast intrinsics (11) or the hardware tanh form (12), if "vs ReLU" > 1.
     Accuracy rule:     activations -> fast forms are fine; losses -> use log-sigmoid /
                        BCE-with-logits with the stable form, never log(sigmoid(x)).
   ============================================================================ */
