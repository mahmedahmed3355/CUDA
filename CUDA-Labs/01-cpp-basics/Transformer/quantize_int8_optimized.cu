// ============================================================================
//  FP32 -> INT8 QUANTIZATION — OPTIMIZATION STRATEGIES (Map pattern)
// ============================================================================
//  Affine quantization:   q = clamp( round(x / scale) + zero_point, -128, 127 )
//  Symmetric (default):   zero_point = 0, scale = absmax / 127
//  Dequantization:        x' = (q - zero_point) * scale
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo quantize_int8_optimized.cu -o quant
//  Run:     ./quant
//
//  THE FACTS THAT DECIDE QUANTIZATION:
//    Per element: read 4 bytes (FP32), write 1 byte (INT8) = 5 bytes.
//    Math: one division (or multiply), one round, one add, one clamp.
//    Memory-bound, with TWO new problems:
//      1. Narrow output: one int8 store per thread = 32 bytes per warp store,
//         tiny transactions -> pack 4 / 16 results into 32 / 128-bit stores.
//      2. Exactness: the result is an INTEGER. Rounding mode (half to even),
//         division vs reciprocal multiply, and saturation must match the
//         reference exactly — off-by-one is a real bug, not noise.
//
//  WHAT IS NEW COMPARED WITH THE OTHER MAP KERNELS:
//    - Rounding (__float2int_rn = round half to even, like std::nearbyint).
//    - Saturation (clamp to [-128, 127]) and the hardware saturating convert.
//    - x / scale vs x * (1 / scale): faster, but DIFFERENT integers for some x.
//    - Scale granularity: per-tensor, per-channel (per row), dynamic (computed
//      on the GPU from the data -> needs a REDUCTION first).
//    - FP8 (E4M3): the floating-point alternative to INT8 on new GPUs.
//
//  Strategy list:
//     0. Bandwidth reference (cudaMemcpy D2D)
//     1. Baseline: x / scale, round, clamp, one int8 store per thread
//     2. const + __restrict__
//     3. Grid-stride loop
//     4. Grid-stride + __launch_bounds__
//     5. Grid-stride + unroll x4 (loads first)
//     6. float4 in, packed char4 out (4 elements / thread)
//     7. 16 elements / thread: 4 x float4 in, one 128-bit store out
//     8. float4 + packed store + scalar tail in one kernel
//     9. Kernel fusion: GELU + quantize (INT8 inference epilogue)
//    10. Reciprocal multiply instead of division
//    11. Hardware saturating convert (cvt.rni.sat.s8.f32)
//    12. Per-channel quantization (one scale per row)
//    13. Dynamic quantization: absmax reduction + quantize (no host sync)
//    14. Dequantization INT8 -> FP32 (the reverse Map)
//    15. FP8 E4M3 quantization
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp8.h>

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


// ============================================================
// QUANTIZATION MATH
// ============================================================

// Division form (reference semantics). __float2int_rn rounds half to even,
// exactly like std::nearbyint in the default rounding mode. NaN -> 0 on the
// GPU: sanitize inputs if NaN can occur.
__device__ __forceinline__ int8_t quant_div(float x, float scale, int zp)
{
    const int q = __float2int_rn(x / scale) + zp;
    return static_cast<int8_t>(max(-128, min(127, q)));
}

// Reciprocal form: x * inv_scale. One multiply instead of a division (a
// division is ~10x the cost). x * (1/scale) is NOT always equal to x / scale
// after rounding, so a few elements land on the neighbouring integer.
__device__ __forceinline__ int8_t quant_mul(float x, float inv_scale, int zp)
{
    const int q = __float2int_rn(x * inv_scale) + zp;
    return static_cast<int8_t>(max(-128, min(127, q)));
}

// Hardware saturating convert: round to nearest even AND clamp to the int8
// range in ONE instruction (the form CUTLASS uses). Symmetric (zp = 0).
__device__ __forceinline__ int8_t quant_sat_hw(float x, float inv_scale)
{
#if defined(__CUDA_ARCH__)
    int r;
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(r) : "f"(x * inv_scale));
    return static_cast<int8_t>(r);
#else
    return 0;
#endif
}

// Pack 4 int8 values into one 32-bit word (little endian: q0 in the low byte).
__device__ __forceinline__ uint32_t pack4(int8_t q0, int8_t q1, int8_t q2, int8_t q3)
{
    return  (uint32_t)(uint8_t)q0        | ((uint32_t)(uint8_t)q1 << 8) |
           ((uint32_t)(uint8_t)q2 << 16) | ((uint32_t)(uint8_t)q3 << 24);
}

__device__ __forceinline__ uint32_t quant4_div(const float4 v, float scale, int zp)
{
    return pack4(quant_div(v.x, scale, zp), quant_div(v.y, scale, zp),
                 quant_div(v.z, scale, zp), quant_div(v.w, scale, zp));
}


// ============================================================
// 0. BANDWIDTH REFERENCE
// ============================================================
// Quantization moves 5 bytes per element; compare GB/s with memcpy.


// ============================================================
// 1. BASELINE: ONE ELEMENT PER THREAD
// ============================================================
// What:   read one float, divide, round, add zero point, clamp, store one byte.
// Memory optimization: coalescing (4-byte loads per lane, 1-byte stores).
// Use when: reference semantics (matches x / scale + nearbyint + clamp).
// Why:    correct and simple; the 1-byte store is the weak point.
//
// Advantages:   exact reference behaviour.
// Disadvantages: one-byte stores (32 bytes per warp instruction); a division
//   per element.

__global__ void quant_baseline(const float* x, int8_t* q, int n, float scale, int zp)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) q[i] = quant_div(x[i], scale, zp);
}


// ============================================================
// 2. CONST + RESTRICT
// ============================================================
// What / Why: aliasing information; usually no change.

__global__ void quant_restrict(const float* __restrict__ x, int8_t* __restrict__ q, int n, float scale, int zp)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) q[i] = quant_div(x[i], scale, zp);
}


// ============================================================
// 3. GRID-STRIDE LOOP
// ============================================================

__global__ void quant_grid_stride(const float* __restrict__ x, int8_t* __restrict__ q, int n, float scale, int zp)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) q[i] = quant_div(x[i], scale, zp);
}


// ============================================================
// 4. GRID-STRIDE + LAUNCH BOUNDS
// ============================================================
// Why: few registers -> expect no change.

__global__ __launch_bounds__(256, 2)
void quant_launch_bounds(const float* __restrict__ x, int8_t* __restrict__ q, int n, float scale, int zp)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) q[i] = quant_div(x[i], scale, zp);
}


// ============================================================
// 5. GRID-STRIDE + UNROLL x4 (LOADS FIRST)
// ============================================================
// What:   4 independent loads, then 4 divisions (division latency overlaps).
// Optimization: MLP + ILP. Stores remain single bytes.

__global__ void quant_unroll4(const float* __restrict__ x, int8_t* __restrict__ q, int n, float scale, int zp)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    int i = idx;
    for (; i + 3 * stride < n; i += 4 * stride) {
        const float a = x[i], b = x[i + stride], c = x[i + 2 * stride], d = x[i + 3 * stride];
        q[i] = quant_div(a, scale, zp);               q[i + stride] = quant_div(b, scale, zp);
        q[i + 2 * stride] = quant_div(c, scale, zp);  q[i + 3 * stride] = quant_div(d, scale, zp);
    }
    for (; i < n; i += stride) q[i] = quant_div(x[i], scale, zp);
}


// ============================================================
// TAIL KERNEL (packed variants 6, 7)
// ============================================================

__global__ void quant_tail(const float* __restrict__ x, int8_t* __restrict__ q, int start, int n, float scale, int zp)
{
    const int i = start + threadIdx.x;
    if (i < n) q[i] = quant_div(x[i], scale, zp);
}


// ============================================================
// 6. float4 IN, PACKED char4 OUT (4 ELEMENTS PER THREAD)
// ============================================================
// What:   one 16-byte load, four quantizations, ONE 32-bit store.
// Memory optimization: VECTORIZED LOAD + PACKED NARROW STORE — the output
//   side is where quantization wastes instructions; 4 results per store.
// Use when: always for narrow outputs (int8, fp8, bytes).
// Why:    a warp store becomes 128 bytes instead of 32.
//
// Advantages:   4x fewer stores, 4x fewer loads.
// Disadvantages: alignment (16 B in, 4 B out); tail for n % 4.

__global__ void quant_float4_pack4(const float4* __restrict__ x4, uint32_t* __restrict__ q4,
                                   int count, float scale, int zp)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) q4[i] = quant4_div(x4[i], scale, zp);
}


// ============================================================
// 7. 16 ELEMENTS PER THREAD: 4 x float4 IN, ONE 128-BIT STORE
// ============================================================
// What:   64 input bytes -> 16 output bytes stored as one uint4.
// Memory optimization: widest packed store (16 bytes) + 4 wide loads in flight.
// Use when: large tensors, fast DRAM.
// Advantages:   minimum memory instructions.  Disadvantages: registers, tail n % 16.

__global__ void quant_16_per_thread(const float4* __restrict__ x4, uint4* __restrict__ q16,
                                    int count16, float scale, int zp)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count16) {
        const float4 a = x4[4 * i], b = x4[4 * i + 1], c = x4[4 * i + 2], d = x4[4 * i + 3];
        q16[i] = make_uint4(quant4_div(a, scale, zp), quant4_div(b, scale, zp),
                            quant4_div(c, scale, zp), quant4_div(d, scale, zp));
    }
}


// ============================================================
// 8. float4 + PACKED STORE + SCALAR TAIL (ONE KERNEL, GRID-STRIDE)
// ============================================================

__global__ void quant_float4_grid_stride(const float* __restrict__ x, int8_t* __restrict__ q,
                                         int n, float scale, int zp)
{
    const float4* x4 = reinterpret_cast<const float4*>(x);
    uint32_t*     q4 = reinterpret_cast<uint32_t*>(q);
    const int count = n / 4, idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (int v = idx; v < count; v += stride) q4[v] = quant4_div(x4[v], scale, zp);
    for (int k = count * 4 + idx; k < n; k += stride) q[k] = quant_div(x[k], scale, zp);
}


// ============================================================
// 9. KERNEL FUSION: GELU + QUANTIZE (INT8 inference epilogue)
// ============================================================
// What:   y = gelu(x) then q = quant(y). Unfused: GELU writes FP32 y, the
//         quantize kernel reads it. Fused: y stays in a register.
// Memory optimization: TRAFFIC REDUCTION.
//   Unfused: (4 + 4) + (4 + 1) = 13 bytes per element.  Fused: 5.  -> ~2.6x.
// Use when: INT8 / FP8 inference: the quantization of the next layer's input
//   is fused into the previous layer's epilogue (TensorRT, CUTLASS).
// Why:    the FP32 activation never touches DRAM.
//
// Advantages:   2.6x less traffic, one launch.
// Disadvantages: the FP32 activation is not available afterwards.

__device__ __forceinline__ float gelu_fast(float v)        // tanh form, x / (1 + exp(-2u))
{
    const float u = v * fmaf(0.79788456f * 0.044715f, v * v, 0.79788456f);
    return __fdividef(v, 1.0f + __expf(fminf(-2.0f * u, 80.0f)));
}

__global__ void gelu_kernel(const float* __restrict__ x, float* __restrict__ y, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = gelu_fast(x[i]);
}

__global__ void fused_gelu_quant(const float* __restrict__ x, int8_t* __restrict__ q, int n, float scale, int zp)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) q[i] = quant_div(gelu_fast(x[i]), scale, zp);
}


// ============================================================
// 10. RECIPROCAL MULTIPLY INSTEAD OF DIVISION
// ============================================================
// What:   inv_scale = 1 / scale computed ONCE on the host; per element x * inv.
// Optimization type: ALGEBRAIC SIMPLIFICATION (division -> multiplication).
// Use when: always for speed, IF the reference uses the same form (many
//   frameworks quantize with x * inv_scale).
// Why:    memory-bound, so the speed gain is small; the important part is that
//   a few elements become a DIFFERENT integer than x / scale. The program
//   counts them. Tests must use the same formula as the implementation.
//
// Advantages:   no division.  Disadvantages: not bit-identical to x / scale.

__global__ void quant_reciprocal(const float* __restrict__ x, int8_t* __restrict__ q, int n, float inv_scale, int zp)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) q[i] = quant_mul(x[i], inv_scale, zp);
}


// ============================================================
// 11. HARDWARE SATURATING CONVERT (cvt.rni.sat.s8.f32)
// ============================================================
// What:   round-to-nearest-even + saturation to int8 in one PTX instruction.
// Optimization type: SATURATION INSTRUCTION (replaces min / max / cast).
// Use when: symmetric quantization (zp = 0); this is what CUTLASS emits.
// Why:    fewer instructions; same result as quant_mul with zp = 0.
// Advantages:   one instruction for round + clamp.
// Disadvantages: inline PTX; symmetric only in this form.

__global__ void quant_hw_saturate(const float* __restrict__ x, int8_t* __restrict__ q, int n, float inv_scale)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) q[i] = quant_sat_hw(x[i], inv_scale);
}


// ============================================================
// 12. PER-CHANNEL QUANTIZATION (one scale per row)
// ============================================================
// What:   a [rows x cols] weight matrix, one scale per row (output channel).
//         2D grid: blockIdx.y = row, so every thread of a block shares the
//         same row scale -> a broadcast read, no division to find the row.
// Optimization type: SCALE GRANULARITY + 2D MAPPING.
// Use when: weight quantization (per-channel is the standard for weights:
//   channels have very different ranges; one tensor scale wastes precision).
// Why:    better accuracy at the same bytes; the per-row scale costs almost nothing.
//
// Advantages:   much smaller error than per-tensor for uneven channels.
// Disadvantages: one scale array per tensor; per-group (e.g. 128 values) is
//   the next step for INT4 / LLM weights.

__global__ void quant_per_channel(const float* __restrict__ x, int8_t* __restrict__ q,
                                  const float* __restrict__ inv_scales, int cols)
{
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < cols) {
        const float inv = __ldg(inv_scales + row);               // same address for the whole block
        const size_t i = (size_t)row * cols + col;
        q[i] = quant_mul(x[i], inv, 0);
    }
}


// ============================================================
// 13. DYNAMIC QUANTIZATION: ABSMAX REDUCTION + QUANTIZE
// ============================================================
// What:   scale = absmax(x) / 127 is computed ON THE GPU from the data:
//         pass 1: per-block max of |x| with warp shuffles, then ONE atomicMax
//                 per block. For non-negative floats the int bit pattern is
//                 ordered like the float, so atomicMax on the bits is a float max.
//         pass 2: quantize, reading absmax from device memory (no host round trip).
// Optimization type: REDUCTION + DEVICE-SIDE SCALAR (SAXPY lesson).
// Use when: dynamic activation quantization (LLM inference, per-token /
//   per-tensor scales unknown in advance).
// Why:    a host sync between the passes would cost more than the passes.
//
// Advantages:   correct scale for every input, no sync.
// Disadvantages: an extra read of x (4 bytes / element) — fusing the absmax
//   into the PREVIOUS kernel removes it. This is the Reduction pattern: next topic.

__global__ void absmax_kernel(const float* __restrict__ x, int n, int* __restrict__ amax_bits)
{
    float m = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        m = fmaxf(m, fabsf(x[i]));
    for (int off = 16; off > 0; off >>= 1)                       // warp max
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    __shared__ float warpMax[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warpMax[warp] = m;
    __syncthreads();
    if (warp == 0) {
        m = (lane < (int)(blockDim.x >> 5)) ? warpMax[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) atomicMax(amax_bits, __float_as_int(m));  // m >= 0: int order == float order
    }
}

__global__ void quant_dynamic(const float* __restrict__ x, int8_t* __restrict__ q, int n,
                              const int* __restrict__ amax_bits)
{
    const float amax  = __int_as_float(__ldg(amax_bits));
    const float scale = (amax > 0.0f) ? amax / 127.0f : 1.0f;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) q[i] = quant_div(x[i], scale, 0);
}


// ============================================================
// 14. DEQUANTIZATION INT8 -> FP32 (reverse Map)
// ============================================================
// What:   4 int8 per thread (one 32-bit load) -> one float4 store.
// Memory optimization: packed narrow LOAD + vector store (mirror of 6).
// Use when: debugging, mixed INT8/FP32 pipelines, weight-only quantization
//   (dequantize inside the GEMM in practice).
// Advantages: 5 bytes per element, wide accesses.  Disadvantages: tail for n % 4.

__global__ void dequant_pack4(const char4* __restrict__ q4, float4* __restrict__ y4, int count, float scale, int zp)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const char4 v = q4[i];
        y4[i] = make_float4((v.x - zp) * scale, (v.y - zp) * scale, (v.z - zp) * scale, (v.w - zp) * scale);
    }
}


// ============================================================
// 15. FP8 E4M3 QUANTIZATION
// ============================================================
// What:   8-bit FLOATING point (4 exponent, 3 mantissa bits, max 448) with a
//         scale: q = fp8(x * inv_scale), saturating to the finite range.
// Optimization type: PRECISION SELECTION (float-like 8-bit format).
// Use when: Hopper / Ada / Blackwell inference and training (FP8 tensor cores);
//   conversion is a hardware instruction on sm_89+, emulated on older GPUs.
// Why:    relative (not absolute) precision: small values keep more detail
//   than INT8; no zero point.
//
// Advantages:   wide dynamic range per byte.
// Disadvantages: only 3 mantissa bits; needs a scale too.

__global__ void quant_fp8_e4m3(const float* __restrict__ x, __nv_fp8_e4m3* __restrict__ q, int n, float inv_scale)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) q[i] = __nv_fp8_e4m3(x[i] * inv_scale);        // round to nearest, saturate to finite
}


// ============================================================
// HOST UTILITIES
// ============================================================

static void initialize_data(std::vector<float>& x)
{
    // -12 .. 12 with fine steps; |x| > 10 saturates when scale = 10/127.
    uint32_t s = 2024u;
    for (size_t i = 0; i < x.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        x[i] = ((s >> 8) * (1.0f / 16777216.0f)) * 24.0f - 12.0f;
    }
}

static int8_t ref_div(float x, float scale, int zp)
{
    const int qv = static_cast<int>(std::nearbyint(x / scale)) + zp;
    return static_cast<int8_t>(std::max(-128, std::min(127, qv)));
}
static int8_t ref_mul(float x, float inv, int zp)
{
    const int qv = static_cast<int>(std::nearbyint(x * inv)) + zp;
    return static_cast<int8_t>(std::max(-128, std::min(127, qv)));
}

static void fill_poison(void* d, size_t bytes) { CUDA_CHECK(cudaMemset(d, 0x5A, bytes)); }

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
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / iterations;
}

template <typename Kernel>
static int occupancy_grid(Kernel kernel, int threads, int numSMs)
{
    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, kernel, threads, 0));
    return std::max(1, numSMs * perSM);
}

struct Result { std::string name; float ms; double bytes; bool ok; };

struct QuantVariant {
    const char* name;
    std::function<void(const float*, int8_t*, int)> launch;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int   N = (1 << 24) + 3, THREADS = 256, ITERATIONS = 100;
    const float SCALE = 10.0f / 127.0f;            // not a power of two: division vs multiply differ
    const float INV   = 1.0f / SCALE;
    const int   ZP    = 0;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;
    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d, scale = %.6f (absmax 10, values up to 12 saturate)\n\n", N, SCALE);

    const int G_GRID = occupancy_grid(quant_grid_stride,        THREADS, numSMs);
    const int G_LB   = occupancy_grid(quant_launch_bounds,      THREADS, numSMs);
    const int G_UNR  = occupancy_grid(quant_unroll4,            THREADS, numSMs);
    const int G_F4GS = occupancy_grid(quant_float4_grid_stride, THREADS, numSMs);
    const int G_AMAX = occupancy_grid(absmax_kernel,            THREADS, numSMs);
    auto blocks_for = [&](int w) { return std::max(1, (w + THREADS - 1) / THREADS); };

    std::vector<float> h_x(N);
    initialize_data(h_x);
    std::vector<int8_t> h_q(N), refD(N), refM(N);
    for (int i = 0; i < N; ++i) { refD[i] = ref_div(h_x[i], SCALE, ZP); refM[i] = ref_mul(h_x[i], INV, ZP); }

    float *d_x, *d_y;  int8_t* d_q;
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, N));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<QuantVariant> variants = {
        {"1. Baseline (x / scale, byte store)", [&](const float* x, int8_t* q, int n) {
            quant_baseline<<<blocks_for(n), THREADS>>>(x, q, n, SCALE, ZP); }},
        {"2. const + __restrict__", [&](const float* x, int8_t* q, int n) {
            quant_restrict<<<blocks_for(n), THREADS>>>(x, q, n, SCALE, ZP); }},
        {"3. Grid-stride", [&](const float* x, int8_t* q, int n) {
            quant_grid_stride<<<G_GRID, THREADS>>>(x, q, n, SCALE, ZP); }},
        {"4. Grid-stride + launch bounds", [&](const float* x, int8_t* q, int n) {
            quant_launch_bounds<<<G_LB, THREADS>>>(x, q, n, SCALE, ZP); }},
        {"5. Grid-stride + unroll x4", [&](const float* x, int8_t* q, int n) {
            quant_unroll4<<<G_UNR, THREADS>>>(x, q, n, SCALE, ZP); }},
        {"6. float4 in, packed char4 out", [&](const float* x, int8_t* q, int n) {
            const int c = n / 4;
            if (c > 0) quant_float4_pack4<<<blocks_for(c), THREADS>>>(
                reinterpret_cast<const float4*>(x), reinterpret_cast<uint32_t*>(q), c, SCALE, ZP);
            if (n % 4) quant_tail<<<1, 32>>>(x, q, c * 4, n, SCALE, ZP); }},
        {"7. 16 elem/thread, 128-bit store", [&](const float* x, int8_t* q, int n) {
            const int c16 = n / 16;
            if (c16 > 0) quant_16_per_thread<<<blocks_for(c16), THREADS>>>(
                reinterpret_cast<const float4*>(x), reinterpret_cast<uint4*>(q), c16, SCALE, ZP);
            if (n % 16) quant_tail<<<1, 32>>>(x, q, c16 * 16, n, SCALE, ZP); }},
        {"8. float4 + packed + tail (1 kernel)", [&](const float* x, int8_t* q, int n) {
            quant_float4_grid_stride<<<G_F4GS, THREADS>>>(x, q, n, SCALE, ZP); }},
    };

    std::vector<Result> results;
    results.push_back({"0. Bandwidth reference (memcpy D2D)",
                       benchmark([&]() { CUDA_CHECK(cudaMemcpyAsync(d_y, d_x, N * sizeof(float),
                                                                    cudaMemcpyDeviceToDevice)); }, ITERATIONS),
                       8.0 * N, true});

    auto run_and_check = [&](const char* name, std::function<void()> launch, const std::vector<int8_t>& ref,
                             double bytes) {
        fill_poison(d_q, N);
        launch();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_q.data(), d_q, N, cudaMemcpyDeviceToHost));
        size_t bad = 0;
        for (int i = 0; i < N; ++i) bad += (h_q[i] != ref[i]);
        if (bad) std::printf("    %s: %zu mismatching integers\n", name, bad);
        results.push_back({name, benchmark(launch, ITERATIONS), bytes, bad == 0});
    };

    for (const QuantVariant& v : variants)
        run_and_check(v.name, [&]() { v.launch(d_x, d_q, N); }, refD, 5.0 * N);

    // ---------------- 9. Fusion: GELU + quantize ----------------
    {
        // Reference: the fused and unfused GPU paths must agree exactly (same
        // device GELU); compare the fused result with the unfused one.
        const float gscale = 10.0f / 127.0f;
        auto unfused = [&]() {
            gelu_kernel<<<blocks_for(N), THREADS>>>(d_x, d_y, N);
            quant_restrict<<<blocks_for(N), THREADS>>>(d_y, d_q, N, gscale, 0);
        };
        auto fused = [&]() { fused_gelu_quant<<<blocks_for(N), THREADS>>>(d_x, d_q, N, gscale, 0); };
        fill_poison(d_q, N);  unfused();  CUDA_KERNEL_CHECK();
        std::vector<int8_t> refFuse(N);
        CUDA_CHECK(cudaMemcpy(refFuse.data(), d_q, N, cudaMemcpyDeviceToHost));
        results.push_back({"9a. GELU + quantize (2 kernels)", benchmark(unfused, ITERATIONS), 13.0 * N, true});
        run_and_check("9b. Fused GELU + quantize", fused, refFuse, 5.0 * N);
    }

    // ---------------- 10. Reciprocal multiply ----------------
    {
        size_t differ = 0;
        for (int i = 0; i < N; ++i) differ += (refD[i] != refM[i]);
        std::printf("10. x * (1/scale) gives a different integer than x / scale for %zu of %d elements.\n",
                    differ, N);
        run_and_check("10. Reciprocal multiply (x * inv)",
                      [&]() { quant_reciprocal<<<blocks_for(N), THREADS>>>(d_x, d_q, N, INV, ZP); }, refM, 5.0 * N);
    }

    // ---------------- 11. Hardware saturating convert ----------------
    run_and_check("11. HW saturating cvt (s8.f32)",
                  [&]() { quant_hw_saturate<<<blocks_for(N), THREADS>>>(d_x, d_q, N, INV); }, refM, 5.0 * N);

    // ---------------- 12. Per-channel ----------------
    {
        const int ROWS = 4096, COLS = 4096, NC = ROWS * COLS;
        std::vector<float> w(NC), invs(ROWS);
        for (int r = 0; r < ROWS; ++r) {                        // channels with very different ranges
            const float range = 0.01f + 10.0f * (float)((r * 37) % 100) / 100.0f;
            float amax = 0.0f;
            for (int c = 0; c < COLS; ++c) {
                w[(size_t)r * COLS + c] = range * h_x[((size_t)r * COLS + c) % N] / 12.0f;
                amax = std::max(amax, std::fabs(w[(size_t)r * COLS + c]));
            }
            invs[r] = 127.0f / std::max(amax, 1e-12f);
        }
        std::vector<int8_t> refC(NC);
        double errPerChan = 0.0, errPerTensor = 0.0;
        float tensorAmax = 0.0f;
        for (float v : w) tensorAmax = std::max(tensorAmax, std::fabs(v));
        const float tinv = 127.0f / tensorAmax;
        for (int r = 0; r < ROWS; ++r)
            for (int c = 0; c < COLS; ++c) {
                const size_t i = (size_t)r * COLS + c;
                refC[i] = ref_mul(w[i], invs[r], 0);
                errPerChan   += std::fabs(refC[i] / invs[r] - w[i]);
                errPerTensor += std::fabs(ref_mul(w[i], tinv, 0) / tinv - w[i]);
            }
        std::printf("12. mean |dequant - x|: per-channel %.3e vs per-tensor %.3e\n",
                    errPerChan / NC, errPerTensor / NC);

        float *d_w, *d_inv;  int8_t* d_qc;
        CUDA_CHECK(cudaMalloc(&d_w, (size_t)NC * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inv, ROWS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qc, NC));
        CUDA_CHECK(cudaMemcpy(d_w, w.data(), (size_t)NC * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inv, invs.data(), ROWS * sizeof(float), cudaMemcpyHostToDevice));
        auto run = [&]() { quant_per_channel<<<dim3(blocks_for(COLS), ROWS), THREADS>>>(d_w, d_qc, d_inv, COLS); };
        CUDA_CHECK(cudaMemset(d_qc, 0x5A, NC));
        run();
        CUDA_KERNEL_CHECK();
        std::vector<int8_t> got(NC);
        CUDA_CHECK(cudaMemcpy(got.data(), d_qc, NC, cudaMemcpyDeviceToHost));
        size_t bad = 0;
        for (int i = 0; i < NC; ++i) bad += (got[i] != refC[i]);
        results.push_back({"12. Per-channel (scale per row)", benchmark(run, ITERATIONS), 5.0 * NC, bad == 0});
        CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_inv)); CUDA_CHECK(cudaFree(d_qc));
    }

    // ---------------- 13. Dynamic: absmax + quantize ----------------
    {
        float amax = 0.0f;
        for (float v : h_x) amax = std::max(amax, std::fabs(v));
        const float dscale = amax / 127.0f;
        std::vector<int8_t> refDyn(N);
        for (int i = 0; i < N; ++i) refDyn[i] = ref_div(h_x[i], dscale, 0);
        int* d_amax;
        CUDA_CHECK(cudaMalloc(&d_amax, sizeof(int)));
        auto run = [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_amax, 0, sizeof(int)));           // 0 bits = 0.0f
            absmax_kernel<<<G_AMAX, THREADS>>>(d_x, N, d_amax);
            quant_dynamic<<<blocks_for(N), THREADS>>>(d_x, d_q, N, d_amax);
        };
        run_and_check("13. Dynamic (absmax + quantize)", run, refDyn, 9.0 * N);
        CUDA_CHECK(cudaFree(d_amax));
    }

    // ---------------- 14. Dequantization ----------------
    {
        quant_restrict<<<blocks_for(N), THREADS>>>(d_x, d_q, N, SCALE, ZP);   // fresh int8 data
        CUDA_KERNEL_CHECK();
        const int c = N / 4;
        auto run = [&]() { dequant_pack4<<<blocks_for(c), THREADS>>>(
            reinterpret_cast<const char4*>(d_q), reinterpret_cast<float4*>(d_y), c, SCALE, ZP); };
        CUDA_CHECK(cudaMemset(d_y, 0xFF, N * sizeof(float)));
        run();
        CUDA_KERNEL_CHECK();
        std::vector<float> y(N);
        CUDA_CHECK(cudaMemcpy(y.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = true;
        double maxErr = 0.0;
        for (int i = 0; i < c * 4 && ok; ++i) {
            ok = (y[i] == (refD[i] - ZP) * SCALE);
            if (std::fabs(h_x[i]) <= 10.0f) maxErr = std::max(maxErr, (double)std::fabs(y[i] - h_x[i]));
        }
        std::printf("14. max |dequant(quant(x)) - x| for in-range x: %.4e (theory: scale/2 = %.4e)\n",
                    maxErr, SCALE / 2);
        results.push_back({"14. Dequantize INT8 -> FP32", benchmark(run, ITERATIONS), 5.0 * c * 4, ok});
    }

    // ---------------- 15. FP8 E4M3 ----------------
    {
        float amax = 0.0f;
        for (float v : h_x) amax = std::max(amax, std::fabs(v));
        const float inv8 = 448.0f / amax;                        // map absmax to the FP8 max
        __nv_fp8_e4m3* d_f8;
        CUDA_CHECK(cudaMalloc(&d_f8, N));
        auto run = [&]() { quant_fp8_e4m3<<<blocks_for(N), THREADS>>>(d_x, d_f8, N, inv8); };
        CUDA_CHECK(cudaMemset(d_f8, 0x5A, N));
        run();
        CUDA_KERNEL_CHECK();
        std::vector<__nv_fp8_e4m3> got(N);
        CUDA_CHECK(cudaMemcpy(got.data(), d_f8, N, cudaMemcpyDeviceToHost));
        size_t bad = 0;
        for (int i = 0; i < N; ++i) {
            const __nv_fp8_e4m3 e(h_x[i] * inv8);                 // same conversion on the host
            bad += (got[i].__x != e.__x);
        }
        results.push_back({"15. FP8 E4M3 (scale to 448)", benchmark(run, ITERATIONS), 5.0 * N, bad == 0});
        CUDA_CHECK(cudaFree(d_f8));
    }

    // ---------------- Results table ----------------
    float base_ms = 0.0f;
    for (const Result& r : results) if (r.name.rfind("1.", 0) == 0) base_ms = r.ms;
    std::printf("\n%-40s %9s %9s %7s %9s  %s\n", "Strategy", "ms", "GB/s", "%peak", "vs base", "check");
    std::printf("%s\n", std::string(88, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        all_ok = all_ok && r.ok;
        std::printf("%-40s %9.4f %9.1f %6.1f%% %8.2fx  %s\n", r.name.c_str(), r.ms, gbs,
                    peakGBs > 0 ? 100.0 * gbs / peakGBs : 0.0, base_ms > 0 ? base_ms / r.ms : 0.0,
                    r.ok ? "PASS" : "FAIL");
    }
    std::printf("\nBytes per element: 5 (FP32 in, INT8 out), 13 for 9a, 9 for 13 (absmax pass + quantize).\n");
    std::printf("All checks are EXACT integer comparisons.\n");

    // ---------------- Tail tests ----------------
    std::printf("\nTail tests (sizes 1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 33, 255, 1023, 1025):\n");
    const int sizes[] = {1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 33, 255, 1023, 1025};
    for (const QuantVariant& v : variants) {
        bool ok = true;
        for (int n : sizes) {
            std::vector<float> x(n);
            initialize_data(x);
            CUDA_CHECK(cudaMemcpy(d_x, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            fill_poison(d_q, n);
            v.launch(d_x, d_q, n);
            CUDA_KERNEL_CHECK();
            std::vector<int8_t> got(n);
            CUDA_CHECK(cudaMemcpy(got.data(), d_q, n, cudaMemcpyDeviceToHost));
            for (int i = 0; i < n && ok; ++i) ok = (got[i] == ref_div(x[i], SCALE, ZP));
            if (!ok) { std::printf("    %s failed at n = %d\n", v.name, n); break; }
        }
        all_ok = all_ok && ok;
        std::printf("  %-40s %s\n", v.name, ok ? "PASS" : "FAIL");
    }

    std::printf("\nOverall validation: %s\n", all_ok ? "ALL PASS" : "SOME TESTS FAILED");
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_x));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


/* ============================================================================
   COMPARISON OF ALL STRATEGIES — FP32 -> INT8 QUANTIZATION ONLY
   ============================================================================

   Strategy                          What it contains                           Optimization type                           Use it when / why                                   Expected effect
   --------------------------------  -----------------------------------------  ------------------------------------------  --------------------------------------------------  ---------------------------------------
   0. Bandwidth reference            memcpy D2D                                 None: achievable GB/s                       Always                                              The ceiling
   1. Baseline                       x / scale, round, clamp, 1-byte store      Coalescing                                  Reference semantics                                 Byte stores limit it
   2. const + __restrict__           Aliasing info                              Read-only path                              Always                                              ~ none
   3. Grid-stride                    Fixed grid, loop                           Work distribution                           Huge / unknown N                                    ~ none
   4. + __launch_bounds__            Register budget                            Occupancy hint                              Register-limited kernels                            No change
   5. + unroll x4                    4 independent divisions                    MLP + ILP                                   Division latency visible                            Small
   6. float4 in, char4 out           16 B load, 4 B packed store                VECTORIZED LOAD + PACKED NARROW STORE       Any narrow output (int8, fp8, bytes)                Clear gain over 1          <-- KEY
   7. 16 elem/thread                 4 x float4 in, 1 x 128-bit store           Widest packed store                         Large tensors, fast DRAM                            Close to the ceiling       <-- KEY
   8. float4 + packed + tail         One kernel, any N                          Vectorized + packed                         Production form                                     ~ 6
   9. Fusion: GELU + quantize        Activation + quantize in the epilogue      TRAFFIC REDUCTION 13 -> 5 B/elem            INT8 / FP8 inference (TensorRT, CUTLASS)            ~2.6x vs 2 kernels         <-- BIG
  10. Reciprocal multiply            x * (1/scale)                              ALGEBRAIC SIMPLIFICATION (div -> mul)       Speed; reference must use the same form             Small speed gain; some integers differ
  11. HW saturating convert          cvt.rni.sat.s8.f32                         SATURATION INSTRUCTION (round + clamp)      Symmetric quantization (CUTLASS style)              Fewer instructions; same result as 10
  12. Per-channel                    One scale per row, 2D grid                 SCALE GRANULARITY + 2D mapping              Weight quantization (standard)                      Same speed; much lower error
  13. Dynamic (absmax + quantize)    Block reduce + atomicMax, device scale     REDUCTION + DEVICE SCALAR (no host sync)    Activations with unknown range (LLM inference)      9 B/elem; fuse absmax upstream
  14. Dequantize                     char4 load -> float4 store                 Packed narrow load + vector store           Reverse path, weight-only quantization              ~ same GB/s as 6
  15. FP8 E4M3                       8-bit float with scale                     PRECISION SELECTION (float-like 8-bit)      Hopper / Ada FP8 inference & training               Same bytes; relative precision

   WHAT IS NEW COMPARED WITH THE OTHER MAP KERNELS
     - The output is an INTEGER: rounding mode, division vs multiply and saturation must match the
       reference EXACTLY. All checks here are exact; off-by-one is a bug.
     - Narrow outputs need PACKED stores (4 or 16 results per store), the mirror of RGB's packed loads.
     - Scale granularity is an accuracy decision at zero bandwidth cost (per-tensor vs per-channel).
     - Dynamic quantization needs a REDUCTION (absmax) before the Map: the bridge to the next pattern.
     - 8-bit formats: INT8 (uniform steps, zero point) vs FP8 (relative steps, no zero point).

   SUMMARY FOR QUANTIZATION
     Must have:          coalesced float4 loads + packed int8 stores (6 or 7).
     Big wins:           fuse quantization into the previous kernel's epilogue (9);
                         fuse the absmax into the previous kernel too (13).
     Exactness:          pick ONE formula (x/scale or x*inv), round half to even, saturate,
                         and use the same formula in the reference.
     Accuracy:           per-channel scales for weights (12); per-token / dynamic for activations (13).
   ============================================================================ */
