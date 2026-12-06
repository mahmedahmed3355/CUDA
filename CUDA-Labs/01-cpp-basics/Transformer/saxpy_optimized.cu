// ============================================================================
//  SAXPY — OPTIMIZATION STRATEGIES (Map / Transformation pattern, BLAS level 1)
// ============================================================================
//  y = a * x + y        (single precision, in place on y)
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo saxpy_optimized.cu -lcublas -o saxpy
//  Run:     ./saxpy
//
//  THE FACTS THAT DECIDE SAXPY:
//    Per element: read x (4 B), read y (4 B), write y (4 B) = 12 bytes,
//    2 FLOPs (one multiply + one add = ONE FMA instruction).
//    0.17 FLOP/byte -> memory-bound, exactly like vector add (same 12 bytes).
//
//  WHAT IS NEW IN SAXPY (and why this file exists):
//    1. FMA: a*x + y is ONE fused multiply-add with ONE rounding. Without FMA
//       it is two instructions with two roundings -> DIFFERENT result bits.
//       Same speed (memory-bound), different numbers: a lesson about
//       reproducibility, not speed (strategy 10).
//    2. In place: y is read and written. __restrict__ is still legal because
//       x and y are different arrays; y itself may be read and written.
//    3. A scalar argument: passed by value (constant bank) or read from GPU
//       memory (a device pointer) when the GPU computed it (strategy 11).
//    4. A library to beat: cublasSaxpy (strategy 12).
//    5. Many SMALL vectors: optimizers update thousands of parameter tensors
//       with SAXPY-like steps; one launch per tensor is launch-bound.
//       Batching them into one launch is the real-world optimization (13).
//    6. Precision costs BYTES in both directions: FP16/BF16 halve them,
//       FP64 (DAXPY) doubles them (14–16).
//
//  Strategy list:
//     0. Bandwidth reference (cudaMemcpy D2D)
//     1. Baseline: one thread per element (compiler emits FMA)
//     2. const + __restrict__
//     3. Grid-stride loop
//     4. Grid-stride + __launch_bounds__
//     5. Grid-stride + unroll x4 (loads first)
//     6. float4 + tail kernel
//     7. float4 + grid-stride + unroll x4
//     8. float4 + grid-stride + tail (one kernel)
//     9. Kernel fusion: scale kernel + add kernel vs fused SAXPY
//    10. FMA control: __fmaf_rn vs separate __fmul_rn + __fadd_rn
//    11. Scalar from device memory (no host round trip)
//    12. cuBLAS cublasSaxpy (library baseline)
//    13. Batched multi-tensor SAXPY (many small vectors, one launch)
//    14. FP16 storage, FP32 math
//    15. BF16 storage, FP32 math
//    16. FP64 (DAXPY)
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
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
                         (int)st__, __FILE__, __LINE__);                     \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

#define CUDA_KERNEL_CHECK() CUDA_CHECK(cudaGetLastError())

// NOTE on FMA: nvcc contracts a * x + y into one FMA by default (-fmad=true).
// The reference on the CPU therefore uses std::fma (one rounding). Strategy 10
// shows what changes when FMA is turned off for one expression.


// ============================================================
// 0. BANDWIDTH REFERENCE (cudaMemcpy D2D)
// ============================================================
// SAXPY moves 12 bytes per element, a copy 8: compare GB/s, not time.


// ============================================================
// 1. BASELINE: ONE THREAD PER ELEMENT
// ============================================================
// What:   y[i] = a * x[i] + y[i]; the compiler emits one FFMA instruction.
// Memory optimization: COALESCING on x and y.
// Instruction optimization: FMA (automatic contraction).
// Use when: always first; usually already at the bandwidth limit.
// Why:    2 loads + 1 store + 1 FMA per element: nothing else to remove.
//
// Advantages:   simple, coalesced, one instruction of math.
// Disadvantages: without __restrict__ the compiler must assume x may alias y.

__global__ void saxpy_baseline(float a, const float* x, float* y, int N)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) y[i] = a * x[i] + y[i];
}


// ============================================================
// 2. CONST + RESTRICT
// ============================================================
// What:   x and y do not overlap. y is still read and written through the same
//         pointer — that is allowed: __restrict__ is about DIFFERENT pointers.
// Memory optimization: read-only / aliasing information.
// Use when: x and y are different arrays (never call saxpy(a, y, y) with it).
// Why:    lets the compiler load x and y early and in any order.
//
// Advantages:   alias analysis.  Disadvantages: no guaranteed gain.

__global__ void saxpy_restrict(float a, const float* __restrict__ x, float* __restrict__ y, int N)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) y[i] = a * x[i] + y[i];
}


// ============================================================
// 3. GRID-STRIDE LOOP
// ============================================================
// What:   occupancy-sized grid, loop over the data.  Use when: huge / unknown N.
// Advantages: any N, fixed grid.  Disadvantages: loop overhead.

__global__ void saxpy_grid_stride(float a, const float* __restrict__ x, float* __restrict__ y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) y[i] = a * x[i] + y[i];
}


// ============================================================
// 4. GRID-STRIDE + LAUNCH BOUNDS
// ============================================================
// What:   register budget hint.  Why: SAXPY uses few registers -> no change.

__global__ __launch_bounds__(256, 2)
void saxpy_launch_bounds(float a, const float* __restrict__ x, float* __restrict__ y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) y[i] = a * x[i] + y[i];
}


// ============================================================
// 5. GRID-STRIDE + UNROLL x4 (LOADS FIRST)
// ============================================================
// What:   8 loads (4 of x, 4 of y) issued before any store.
// Memory optimization: memory-level parallelism.
// Use when: high-bandwidth GPUs.  Why: two loads per element need more in flight.
// Advantages: more outstanding loads.  Disadvantages: registers; no gain once saturated.

__global__ void saxpy_unroll4(float a, const float* __restrict__ x, float* __restrict__ y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    int i = idx;
    for (; i + 3 * stride < N; i += 4 * stride) {
        const float x0 = x[i],              y0 = y[i];
        const float x1 = x[i + stride],     y1 = y[i + stride];
        const float x2 = x[i + 2 * stride], y2 = y[i + 2 * stride];
        const float x3 = x[i + 3 * stride], y3 = y[i + 3 * stride];
        y[i]              = a * x0 + y0;
        y[i + stride]     = a * x1 + y1;
        y[i + 2 * stride] = a * x2 + y2;
        y[i + 3 * stride] = a * x3 + y3;
    }
    for (; i < N; i += stride) y[i] = a * x[i] + y[i];
}


// ============================================================
// TAIL KERNEL + float4 HELPER
// ============================================================

__global__ void saxpy_tail(float a, const float* __restrict__ x, float* __restrict__ y, int start, int N)
{
    const int i = start + threadIdx.x;
    if (i < N) y[i] = a * x[i] + y[i];
}

__device__ __forceinline__ float4 axpy4(float a, const float4 x, const float4 y)
{
    return make_float4(fmaf(a, x.x, y.x), fmaf(a, x.y, y.y), fmaf(a, x.z, y.z), fmaf(a, x.w, y.w));
}


// ============================================================
// 6. FLOAT4 + TAIL KERNEL
// ============================================================
// What:   one float4 of x and one of y per thread, one float4 store.
// Memory optimization: vectorized access + alignment (x and y 16-byte aligned).
// Use when: instruction issue limits, or very fast DRAM.
// Advantages: 3 memory instructions per 4 elements.  Disadvantages: alignment, tail.

__global__ void saxpy_float4(float a, const float4* __restrict__ x, float4* __restrict__ y, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = axpy4(a, x[i], y[i]);
}


// ============================================================
// 7. FLOAT4 + GRID-STRIDE + UNROLL x4
// ============================================================
// What:   16 elements per thread per iteration, loads first.
// Memory optimization: vectorized access + MLP.  Disadvantages: register pressure.

__global__ void saxpy_float4_unroll4(float a, const float4* __restrict__ x, float4* __restrict__ y, int count)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    int i = idx;
    for (; i + 3 * stride < count; i += 4 * stride) {
        const float4 x0 = x[i],              y0 = y[i];
        const float4 x1 = x[i + stride],     y1 = y[i + stride];
        const float4 x2 = x[i + 2 * stride], y2 = y[i + 2 * stride];
        const float4 x3 = x[i + 3 * stride], y3 = y[i + 3 * stride];
        y[i] = axpy4(a, x0, y0);              y[i + stride] = axpy4(a, x1, y1);
        y[i + 2 * stride] = axpy4(a, x2, y2); y[i + 3 * stride] = axpy4(a, x3, y3);
    }
    for (; i < count; i += stride) y[i] = axpy4(a, x[i], y[i]);
}


// ============================================================
// 8. FLOAT4 + GRID-STRIDE + TAIL (ONE KERNEL)
// ============================================================

__global__ void saxpy_float4_grid_stride(float a, const float* __restrict__ x, float* __restrict__ y, int N)
{
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4*       y4 = reinterpret_cast<float4*>(y);
    const int count = N / 4, idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (int v = idx; v < count; v += stride) y4[v] = axpy4(a, x4[v], y4[v]);
    for (int k = count * 4 + idx; k < N; k += stride) y[k] = a * x[k] + y[k];
}


// ============================================================
// 9. KERNEL FUSION: scale + add  ->  SAXPY
// ============================================================
// What:   unfused: T = a * x (kernel 1), y = T + y (kernel 2).
//         fused:   y = a * x + y (one kernel) — SAXPY IS the fused operation.
// Memory optimization: TRAFFIC REDUCTION.
//   Unfused: (read x, write T) + (read T, read y, write y) = 20 bytes/element.
//   Fused:   12 bytes/element  -> ~1.67x.
// Use when: every optimizer step: SGD (w -= lr * g), momentum, Adam are all
//   SAXPY-like updates; fused optimizers do them in one pass.
// Why:    bytes are time.
//
// Advantages:   no temporary, one launch, 8 fewer bytes per element.
// Disadvantages: none for this case.

__global__ void scale_kernel(float a, const float* __restrict__ x, float* __restrict__ T, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) T[i] = a * x[i];
}

__global__ void add_kernel(const float* __restrict__ T, float* __restrict__ y, int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x, stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) y[i] = T[i] + y[i];
}


// ============================================================
// 10. FMA CONTROL: __fmaf_rn vs __fmul_rn + __fadd_rn
// ============================================================
// What:   two kernels that force the two possible computations:
//           saxpy_fma:    one rounding  (fmaf, what nvcc does by default)
//           saxpy_no_fma: two roundings (__fmul_rn / __fadd_rn are never contracted)
// Optimization type: FMA OPTIMIZATION (instruction count + accuracy).
// Use when: you need results that match another implementation bit for bit
//   (CPU reference without FMA, another GPU library), or maximum accuracy.
// Why:    SAXPY is memory-bound, so the TIME is the same. What changes is the
//   RESULT: many elements differ in the last bit. FMA is the more accurate one.
//   Compile with -fmad=false to turn contraction off for the whole file.
//
// Advantages (FMA):     one instruction, one rounding, more accurate.
// Disadvantages (FMA):  results differ from a non-FMA reference -> tests must
//   use a matching reference or a tolerance.

__global__ void saxpy_fma(float a, const float* __restrict__ x, float* __restrict__ y, int N)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) y[i] = __fmaf_rn(a, x[i], y[i]);
}

__global__ void saxpy_no_fma(float a, const float* __restrict__ x, float* __restrict__ y, int N)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) y[i] = __fadd_rn(__fmul_rn(a, x[i]), y[i]);
}


// ============================================================
// 11. SCALAR FROM DEVICE MEMORY
// ============================================================
// What:   `a` lives in GPU memory (e.g. a learning rate computed on the GPU, or
//         a scale from gradient clipping) and is read with __ldg by every thread.
// Memory optimization: READ-ONLY BROADCAST — all threads read the same address:
//   one cached load per warp, served from L1/L2.
// Use when: the scalar was produced by a GPU kernel. Passing it by value would
//   need cudaMemcpy to the host first = a synchronization that stalls the
//   pipeline. This is cuBLAS's CUBLAS_POINTER_MODE_DEVICE.
// Why:    kernel time is the same as 2; the win is the AVOIDED host round trip.
//
// Advantages:   no device->host copy, no sync, works inside CUDA Graphs.
// Disadvantages: one extra (cached) load per thread.

__global__ void saxpy_device_scalar(const float* __restrict__ a_ptr, const float* __restrict__ x,
                                    float* __restrict__ y, int N)
{
    const float a = __ldg(a_ptr);                   // same address for all threads: broadcast
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) y[i] = a * x[i] + y[i];
}


// ============================================================
// 12. cuBLAS cublasSaxpy
// ============================================================
// What:   the library implementation: cublasSaxpy(handle, n, &a, x, 1, y, 1).
// Use when: production code without fusion needs; as the reference to beat.
// Why:    a hand-written kernel should match it; if yours is slower, find out why.
// Note:   cuBLAS cannot fuse SAXPY with your other element-wise work — your own
//   kernel can (strategy 9). That is the usual reason to write it yourself.


// ============================================================
// 13. BATCHED MULTI-TENSOR SAXPY (many small vectors, one launch)
// ============================================================
// What:   K separate tensors of S elements each (like the parameter tensors of
//         a model). Naive: K launches of a SAXPY kernel. Batched: ONE launch,
//         blockIdx.y selects the tensor, pointers come from device arrays.
// Optimization type: LAUNCH OVERHEAD REDUCTION (kernel batching).
// Use when: optimizer steps (PyTorch foreach / fused optimizers, Apex
//   multi_tensor_apply), many small layers.
// Why:    each launch costs a few microseconds of CPU + GPU time. With small S,
//   the kernel itself takes less than that: K launches are launch-bound.
//   (CUDA Graphs are the other fix for the same problem.)
//
// Advantages:   K launches -> 1; the GPU is filled with all tensors at once.
// Disadvantages: needs the pointer arrays on the device; all tensors use the
//   same scalar here (per-tensor scalars need another array).

__global__ void saxpy_multi_tensor(float a, const float* const* __restrict__ xs,
                                   float* const* __restrict__ ys, int S)
{
    const float* x = xs[blockIdx.y];               // tensor chosen by blockIdx.y
    float*       y = ys[blockIdx.y];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < S) y[i] = a * x[i] + y[i];
}


// ============================================================
// 14. FP16 STORAGE, FP32 MATH
// ============================================================
// What:   x and y stored as half (2 per thread via half2); FMA in FP32; y
//         rounded once to half.
// Memory optimization: PRECISION SELECTION — 6 bytes per element instead of 12.
// Use when: FP16 parameters / activations.
// Why:    half the bytes.  NOTE for optimizers: master weights stay FP32 —
//   small updates a*x are lost when added to FP16 weights (swamping).
//
// Advantages: ~2x less traffic.  Disadvantages: precision, overflow > 65504.

__global__ void saxpy_half2(float a, const __half* __restrict__ x, __half* __restrict__ y, int N)
{
    const __half2* x2 = reinterpret_cast<const __half2*>(x);
    __half2*       y2 = reinterpret_cast<__half2*>(y);
    const int n2 = N / 2, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n2) {
        const float2 xf = __half22float2(x2[i]), yf = __half22float2(y2[i]);
        y2[i] = __floats2half2_rn(fmaf(a, xf.x, yf.x), fmaf(a, xf.y, yf.y));
    }
    if ((N & 1) && i == 0) y[N - 1] = __float2half(fmaf(a, __half2float(x[N - 1]), __half2float(y[N - 1])));
}


// ============================================================
// 15. BF16 STORAGE, FP32 MATH
// ============================================================
// What / Why: as 14 with bfloat16 (FP32 range, fewer mantissa bits).
// Use when: BF16 training (again: keep FP32 master weights for the update).

__global__ void saxpy_bf16x2(float a, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int N)
{
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
    __nv_bfloat162*       y2 = reinterpret_cast<__nv_bfloat162*>(y);
    const int n2 = N / 2, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n2) {
        const float2 xf = __bfloat1622float2(x2[i]), yf = __bfloat1622float2(y2[i]);
        y2[i] = __floats2bfloat162_rn(fmaf(a, xf.x, yf.x), fmaf(a, xf.y, yf.y));
    }
    if ((N & 1) && i == 0)
        y[N - 1] = __float2bfloat16(fmaf(a, __bfloat162float(x[N - 1]), __bfloat162float(y[N - 1])));
}


// ============================================================
// 16. FP64 (DAXPY)
// ============================================================
// What:   double precision: 24 bytes per element.
// Memory optimization: precision selection in the OTHER direction.
// Use when: scientific codes that need FP64 accuracy.
// Why:    even on GPUs with slow FP64 math (T4: 1/32 of FP32), DAXPY is still
//   memory-bound: expect ~2x the FP32 time because of 2x the BYTES, not the math.
//
// Advantages: ~16 digits.  Disadvantages: 2x the bytes and memory footprint.

__global__ void daxpy(double a, const double* __restrict__ x, double* __restrict__ y, int N)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) y[i] = fma(a, x[i], y[i]);
}


// ============================================================
// HOST UTILITIES
// ============================================================

// x never equals 0, so an element a kernel forgets to update keeps the old y
// and fails the check (y_new = a*x + y differs from y).
static void initialize_data(std::vector<float>& x, std::vector<float>& y)
{
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>(static_cast<int>(i % 200) - 100) / 10.0f + 0.05f;
        y[i] = static_cast<float>(static_cast<int>(i % 77) - 38) / 7.0f;
    }
}

static float ref_fma(float a, float x, float y) { return std::fma(a, x, y); }       // one rounding

static float ref_no_fma(float a, float x, float y)                                  // two roundings
{
    volatile float p = a * x;          // volatile: the host compiler may not contract into an FMA
    return p + y;
}

template <typename RefFn>
static bool validate(float a, const std::vector<float>& x, const std::vector<float>& y0,
                     const std::vector<float>& y, RefFn ref)
{
    for (size_t i = 0; i < x.size(); ++i) {
        const float expected = ref(a, x[i], y0[i]);
        if (!(y[i] == expected)) {
            std::printf("    mismatch at %zu: got %.9g expected %.9g\n", i, y[i], expected);
            return false;
        }
    }
    return true;
}

static bool is_aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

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

struct Result { std::string name; float ms; double bytes; bool ok; };

struct FloatVariant {
    const char* name;
    bool needs_align16;
    std::function<void(float, const float*, float*, int)> launch;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int   N = (1 << 24) + 3, THREADS = 256, ITERATIONS = 100;
    const float A = 1.1f;                          // not exactly representable: FMA vs no-FMA differ

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    const int G_GRID  = occupancy_grid(saxpy_grid_stride,        THREADS, numSMs);
    const int G_LB    = occupancy_grid(saxpy_launch_bounds,      THREADS, numSMs);
    const int G_UNR   = occupancy_grid(saxpy_unroll4,            THREADS, numSMs);
    const int G_F4UNR = occupancy_grid(saxpy_float4_unroll4,     THREADS, numSMs);
    const int G_F4GS  = occupancy_grid(saxpy_float4_grid_stride, THREADS, numSMs);
    const int G_SCALE = occupancy_grid(scale_kernel,             THREADS, numSMs);
    const int G_ADD   = occupancy_grid(add_kernel,               THREADS, numSMs);

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d floats, a = %.1f, threads per block = %d\n\n", N, A, THREADS);

    auto blocks_for = [&](int work) { return std::max(1, (work + THREADS - 1) / THREADS); };
    auto f4  = [](const float* p) { return reinterpret_cast<const float4*>(p); };
    auto f4w = [](float* p)       { return reinterpret_cast<float4*>(p); };

    // ---------------- Buffers ----------------
    std::vector<float> h_x(N), h_y0(N), h_y(N);
    initialize_data(h_x, h_y0);
    float *d_x, *d_y, *d_T, *d_a;
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_T, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, &A, sizeof(float), cudaMemcpyHostToDevice));
    const bool aligned = is_aligned16(d_x) && is_aligned16(d_y);

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    auto reset_y = [&](int n) {                    // in-place kernel: restore y before validating
        CUDA_CHECK(cudaMemcpy(d_y, h_y0.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    };
    auto fetch_y = [&](int n) {
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost));
    };

    std::vector<FloatVariant> variants = {
        {"1. Baseline (auto FMA)", false, [&](float a, const float* x, float* y, int n) {
            saxpy_baseline<<<blocks_for(n), THREADS>>>(a, x, y, n); }},
        {"2. const + __restrict__", false, [&](float a, const float* x, float* y, int n) {
            saxpy_restrict<<<blocks_for(n), THREADS>>>(a, x, y, n); }},
        {"3. Grid-stride", false, [&](float a, const float* x, float* y, int n) {
            saxpy_grid_stride<<<G_GRID, THREADS>>>(a, x, y, n); }},
        {"4. Grid-stride + launch bounds", false, [&](float a, const float* x, float* y, int n) {
            saxpy_launch_bounds<<<G_LB, THREADS>>>(a, x, y, n); }},
        {"5. Grid-stride + unroll x4", false, [&](float a, const float* x, float* y, int n) {
            saxpy_unroll4<<<G_UNR, THREADS>>>(a, x, y, n); }},
        {"6. float4 + tail kernel", true, [&](float a, const float* x, float* y, int n) {
            const int c = n / 4;
            if (c > 0) saxpy_float4<<<blocks_for(c), THREADS>>>(a, f4(x), f4w(y), c);
            if (n % 4) saxpy_tail<<<1, 32>>>(a, x, y, c * 4, n); }},
        {"7. float4 + grid-stride + unroll x4", true, [&](float a, const float* x, float* y, int n) {
            const int c = n / 4;
            if (c > 0) saxpy_float4_unroll4<<<G_F4UNR, THREADS>>>(a, f4(x), f4w(y), c);
            if (n % 4) saxpy_tail<<<1, 32>>>(a, x, y, c * 4, n); }},
        {"8. float4 + grid-stride + tail", true, [&](float a, const float* x, float* y, int n) {
            saxpy_float4_grid_stride<<<G_F4GS, THREADS>>>(a, x, y, n); }},
        {"10a. Explicit FMA (__fmaf_rn)", false, [&](float a, const float* x, float* y, int n) {
            saxpy_fma<<<blocks_for(n), THREADS>>>(a, x, y, n); }},
        {"11. Scalar from device memory", false, [&](float, const float* x, float* y, int n) {
            saxpy_device_scalar<<<blocks_for(n), THREADS>>>(d_a, x, y, n); }},
        {"12. cuBLAS cublasSaxpy", false, [&](float a, const float* x, float* y, int n) {
            CUBLAS_CHECK(cublasSaxpy(handle, n, &a, x, 1, y, 1)); }},
    };

    std::vector<Result> results;
    const double fp32Bytes = 3.0 * N * sizeof(float);

    // ---------------- 0. Bandwidth reference ----------------
    results.push_back({"0. Bandwidth reference (memcpy D2D)",
                       benchmark([&]() { CUDA_CHECK(cudaMemcpyAsync(d_T, d_x, N * sizeof(float),
                                                                    cudaMemcpyDeviceToDevice)); }, ITERATIONS),
                       2.0 * N * sizeof(float), true});

    // ---------------- FP32 variants (all compared with the FMA reference) ----------------
    for (const FloatVariant& v : variants) {
        if (v.needs_align16 && !aligned) { std::printf("skip %s: not 16-byte aligned\n", v.name); continue; }
        reset_y(N);
        v.launch(A, d_x, d_y, N);
        fetch_y(N);
        const bool ok = validate(A, h_x, h_y0, h_y, ref_fma);
        const float ms = benchmark([&]() { v.launch(A, d_x, d_y, N); }, ITERATIONS);
        results.push_back({v.name, ms, fp32Bytes, ok});
    }

    // ---------------- 9. Fusion: scale + add (2 kernels) ----------------
    {
        auto unfused = [&]() {
            scale_kernel<<<G_SCALE, THREADS>>>(A, d_x, d_T, N);
            add_kernel<<<G_ADD, THREADS>>>(d_T, d_y, N);
        };
        reset_y(N);
        unfused();
        fetch_y(N);
        const bool ok = validate(A, h_x, h_y0, h_y, ref_no_fma);   // T = a*x is rounded before the add
        results.push_back({"9a. Scale + add (2 kernels)", benchmark(unfused, ITERATIONS),
                           5.0 * N * sizeof(float), ok});
        std::printf("9b. Fused = SAXPY itself: compare 9a with line 1 (12 vs 20 bytes/element).\n");
    }

    // ---------------- 10b. No FMA: same time, different bits ----------------
    {
        reset_y(N);
        saxpy_no_fma<<<blocks_for(N), THREADS>>>(A, d_x, d_y, N);
        fetch_y(N);
        const bool ok = validate(A, h_x, h_y0, h_y, ref_no_fma);
        size_t differ = 0;
        for (int i = 0; i < N; ++i) differ += (ref_fma(A, h_x[i], h_y0[i]) != h_y[i]);
        const float ms = benchmark([&]() { saxpy_no_fma<<<blocks_for(N), THREADS>>>(A, d_x, d_y, N); },
                                   ITERATIONS);
        results.push_back({"10b. No FMA (__fmul_rn + __fadd_rn)", ms, fp32Bytes, ok});
        std::printf("10. FMA vs no-FMA: %zu of %d elements (%.1f%%) differ in the result bits.\n",
                    differ, N, 100.0 * differ / N);
    }

    // ---------------- 13. Many small tensors: K launches vs 1 batched launch ----------------
    {
        const int K = 4096, S = 1024;                          // 4096 tensors of 1024 floats (4M total)
        std::vector<const float*> hxs(K);
        std::vector<float*> hys(K);
        for (int k = 0; k < K; ++k) { hxs[k] = d_x + (size_t)k * S; hys[k] = d_y + (size_t)k * S; }
        const float** d_xs;  float** d_ys;
        CUDA_CHECK(cudaMalloc(&d_xs, K * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_ys, K * sizeof(float*)));
        CUDA_CHECK(cudaMemcpy(d_xs, hxs.data(), K * sizeof(float*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ys, hys.data(), K * sizeof(float*), cudaMemcpyHostToDevice));
        const int total = K * S;
        std::vector<float> xs(h_x.begin(), h_x.begin() + total), y0s(h_y0.begin(), h_y0.begin() + total);

        auto per_tensor = [&]() {
            for (int k = 0; k < K; ++k)
                saxpy_restrict<<<blocks_for(S), THREADS>>>(A, hxs[k], hys[k], S);
        };
        auto batched = [&]() {
            saxpy_multi_tensor<<<dim3(blocks_for(S), K), THREADS>>>(A, d_xs, d_ys, S);
        };

        reset_y(total);  per_tensor();  fetch_y(total);
        std::vector<float> ys(h_y.begin(), h_y.begin() + total);
        const bool ok1 = validate(A, xs, y0s, ys, ref_fma);
        results.push_back({"13a. 4096 small tensors, 4096 launches", benchmark(per_tensor, 10),
                           3.0 * total * sizeof(float), ok1});

        reset_y(total);  batched();  fetch_y(total);
        ys.assign(h_y.begin(), h_y.begin() + total);
        const bool ok2 = validate(A, xs, y0s, ys, ref_fma);
        results.push_back({"13b. 4096 small tensors, 1 launch", benchmark(batched, ITERATIONS),
                           3.0 * total * sizeof(float), ok2});

        CUDA_CHECK(cudaFree(d_xs));
        CUDA_CHECK(cudaFree(d_ys));
    }

    // ---------------- 14. FP16, 15. BF16, 16. FP64 ----------------
    {
        const int blocks2 = blocks_for(std::max(1, N / 2));

        std::vector<__half> hx(N), hy(N);
        for (int i = 0; i < N; ++i) { hx[i] = __float2half(h_x[i]); hy[i] = __float2half(h_y0[i]); }
        __half *dhx, *dhy;
        CUDA_CHECK(cudaMalloc(&dhx, N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dhy, N * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(dhx, hx.data(), N * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dhy, hy.data(), N * sizeof(__half), cudaMemcpyHostToDevice));
        saxpy_half2<<<blocks2, THREADS>>>(A, dhx, dhy, N);
        CUDA_KERNEL_CHECK();
        std::vector<__half> out(N);
        CUDA_CHECK(cudaMemcpy(out.data(), dhy, N * sizeof(__half), cudaMemcpyDeviceToHost));
        bool okH = true;
        for (int i = 0; i < N && okH; ++i) {
            const float e = __half2float(__float2half(std::fma(A, __half2float(hx[i]), __half2float(hy[i]))));
            okH = (__half2float(out[i]) == e);
        }
        results.push_back({"14. FP16 storage, FP32 math",
                           benchmark([&]() { saxpy_half2<<<blocks2, THREADS>>>(A, dhx, dhy, N); }, ITERATIONS),
                           3.0 * N * 2, okH});
        CUDA_CHECK(cudaFree(dhx)); CUDA_CHECK(cudaFree(dhy));

        std::vector<__nv_bfloat16> bx(N), by(N);
        for (int i = 0; i < N; ++i) { bx[i] = __float2bfloat16(h_x[i]); by[i] = __float2bfloat16(h_y0[i]); }
        __nv_bfloat16 *dbx, *dby;
        CUDA_CHECK(cudaMalloc(&dbx, N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dby, N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(dbx, bx.data(), N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dby, by.data(), N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        saxpy_bf16x2<<<blocks2, THREADS>>>(A, dbx, dby, N);
        CUDA_KERNEL_CHECK();
        std::vector<__nv_bfloat16> outb(N);
        CUDA_CHECK(cudaMemcpy(outb.data(), dby, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        bool okB = true;
        for (int i = 0; i < N && okB; ++i) {
            const float e = __bfloat162float(__float2bfloat16(
                std::fma(A, __bfloat162float(bx[i]), __bfloat162float(by[i]))));
            okB = (__bfloat162float(outb[i]) == e);
        }
        results.push_back({"15. BF16 storage, FP32 math",
                           benchmark([&]() { saxpy_bf16x2<<<blocks2, THREADS>>>(A, dbx, dby, N); }, ITERATIONS),
                           3.0 * N * 2, okB});
        CUDA_CHECK(cudaFree(dbx)); CUDA_CHECK(cudaFree(dby));

        std::vector<double> dx(N), dy(N), outd(N);
        for (int i = 0; i < N; ++i) { dx[i] = h_x[i]; dy[i] = h_y0[i]; }
        double *ddx, *ddy;
        CUDA_CHECK(cudaMalloc(&ddx, N * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&ddy, N * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(ddx, dx.data(), N * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ddy, dy.data(), N * sizeof(double), cudaMemcpyHostToDevice));
        daxpy<<<blocks_for(N), THREADS>>>((double)A, ddx, ddy, N);
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(outd.data(), ddy, N * sizeof(double), cudaMemcpyDeviceToHost));
        bool okD = true;
        for (int i = 0; i < N && okD; ++i) okD = (outd[i] == std::fma((double)A, dx[i], dy[i]));
        results.push_back({"16. FP64 DAXPY",
                           benchmark([&]() { daxpy<<<blocks_for(N), THREADS>>>((double)A, ddx, ddy, N); }, ITERATIONS),
                           3.0 * N * 8, okD});
        CUDA_CHECK(cudaFree(ddx)); CUDA_CHECK(cudaFree(ddy));
    }

    // ---------------- Results table ----------------
    float base_ms = 0.0f;
    for (const Result& r : results) if (r.name.rfind("1.", 0) == 0) base_ms = r.ms;

    std::printf("\n%-42s %9s %9s %7s %9s  %s\n", "Strategy", "ms", "GB/s", "%peak", "vs base", "check");
    std::printf("%s\n", std::string(90, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        all_ok = all_ok && r.ok;
        std::printf("%-42s %9.4f %9.1f %6.1f%% %8.2fx  %s\n", r.name.c_str(), r.ms, gbs,
                    peakGBs > 0 ? 100.0 * gbs / peakGBs : 0.0, base_ms > 0 ? base_ms / r.ms : 0.0,
                    r.ok ? "PASS" : "FAIL");
    }
    std::printf("\nBytes: 12 B/elem FP32, 20 B/elem for 9a, 6 B/elem FP16/BF16, 24 B/elem FP64, 8 B/elem memcpy.\n");
    std::printf("13a/13b process 4M elements (not N): compare them with each other.\n");

    // ---------------- Tail tests ----------------
    std::printf("\nTail tests (sizes 1, 2, 3, 4, 5, 7, 31, 32, 33, 255, 256, 257, 1023, 1025):\n");
    const int sizes[] = {1, 2, 3, 4, 5, 7, 31, 32, 33, 255, 256, 257, 1023, 1025};
    for (const FloatVariant& v : variants) {
        if (v.needs_align16 && !aligned) continue;
        bool ok = true;
        for (int n : sizes) {
            std::vector<float> x(n), y0(n), y(n);
            initialize_data(x, y0);
            CUDA_CHECK(cudaMemcpy(d_x, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_y, y0.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            v.launch(A, d_x, d_y, n);
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaMemcpy(y.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost));
            if (!validate(A, x, y0, y, ref_fma)) { ok = false; std::printf("    %s failed at n = %d\n", v.name, n); break; }
        }
        all_ok = all_ok && ok;
        std::printf("  %-42s %s\n", v.name, ok ? "PASS" : "FAIL");
    }

    std::printf("\nOverall validation: %s\n", all_ok ? "ALL PASS" : "SOME TESTS FAILED");

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_T));
    CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_x));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


/* ============================================================================
   COMPARISON OF ALL STRATEGIES — SAXPY ONLY
   ============================================================================

   Strategy                          What it contains                          Optimization type                          Use it when / why                                  Expected effect on SAXPY
   --------------------------------  ----------------------------------------  -----------------------------------------  -------------------------------------------------  ------------------------------------------
   0. Bandwidth reference            memcpy D2D                                None: achievable GB/s                      Always: compare GB/s                               The ceiling
   1. Baseline (auto FMA)            1 thread/elem, 2 loads, 1 store, 1 FFMA   Coalescing + FMA (by the compiler)         Always first                                       ~ reference GB/s
   2. const + __restrict__           x and y do not overlap                    Aliasing info (y in place is still OK)     x and y are different arrays                       Same as 1
   3. Grid-stride                    Fixed grid, loop                          Work distribution                          Huge / unknown N                                   Same as 1
   4. + __launch_bounds__            Register budget                           Occupancy hint                             Register-limited kernels                           No change
   5. + unroll x4                    8 loads in flight per thread              Memory-level parallelism                   High-bandwidth GPUs                                0–5 %
   6. float4 + tail                  16-byte loads/stores                      Vectorized access + alignment              Instruction-limited / very fast DRAM               0–5 %
   7. float4 + unroll x4             16 elements per thread                    Vectorized + MLP                           Very high-bandwidth GPUs                           0–5 %, may lose
   8. float4 + tail (1 kernel)       float4 loop + scalar tail                 Vectorized access                          Production float4                                  0–5 %
   9. Fusion (scale + add -> SAXPY)  One pass instead of two                   TRAFFIC REDUCTION 20 -> 12 B/elem          Optimizer steps (SGD, momentum, Adam)              ~1.67x vs 2 kernels            <-- BIG
  10. FMA control                    __fmaf_rn vs __fmul_rn + __fadd_rn        FMA OPTIMIZATION (accuracy, not speed)     Bit-exact matching / reproducibility               Same time; many elements differ in last bit
  11. Scalar from device memory      a read via __ldg (broadcast)              Read-only broadcast                        Scalar produced on the GPU (lr, clip scale)        Same kernel time; no host sync saved upstream
  12. cuBLAS cublasSaxpy             Library implementation                    —                                          Reference to match; no fusion possible             ~ baseline
  13. Batched multi-tensor           K tensors in ONE launch (blockIdx.y)      LAUNCH OVERHEAD REDUCTION                  Optimizers over many parameter tensors             Many times faster than K launches  <-- BIG
  14. FP16 storage                   half2 loads/stores, FP32 FMA              PRECISION SELECTION 12 -> 6 B/elem         FP16 params / activations (keep FP32 masters)      ~2x vs FP32                    <-- BIG
  15. BF16 storage                   bf16x2 loads/stores, FP32 FMA             PRECISION SELECTION 12 -> 6 B/elem         BF16 training                                      ~2x vs FP32                    <-- BIG
  16. FP64 DAXPY                     double, fma                               Precision in the other direction           Scientific accuracy                                ~2x SLOWER (bytes), still memory-bound

   WHAT IS NEW COMPARED WITH THE PREVIOUS MAP KERNELS
     - FMA: one instruction AND one rounding. In a memory-bound kernel it changes the RESULT,
       not the time. Tests must use a reference with the same rounding (std::fma) or a tolerance.
     - In-place output: __restrict__ is still legal (x and y are different arrays).
     - Scalar arguments: by value for host scalars, a device pointer for GPU-computed scalars
       (avoids a device->host sync — the cuBLAS "pointer mode device" idea).
     - Library baseline (cuBLAS): match it; beat it only through fusion.
     - Small-tensor regime: when each kernel is shorter than a launch, the LAUNCH is the
       bottleneck. Batch tensors into one launch (or use CUDA Graphs).
     - FP64 shows the cost of precision: double the bytes, double the time.

   SUMMARY FOR SAXPY
     Must have:          Coalescing (1).
     Big wins:           Fusion of optimizer steps (9), batching many small tensors (13),
                         FP16 / BF16 storage (14, 15).
     Correctness:        know whether your reference uses FMA (10).
     Try and measure:    float4, unroll, launch config (5–8).
   ============================================================================ */
