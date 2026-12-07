// ============================================================================
//  ABSMAX FOR QUANTIZATION — OPTIMIZATION STRATEGIES (Reduce -> Map)
// ============================================================================
//  amax  = max |x|                     (over a tensor, a row, a column or a group)
//  scale = amax / 127                  (symmetric INT8)
//  q     = clamp( round(x * 127 / amax), -127, 127 )
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo absmax_quant_optimized.cu -o absmax
//  Run:     ./absmax
//
//  Where it is used: dynamic INT8/FP8 quantization of activations (LLM
//  inference), per-channel weight quantization, group-wise weight formats
//  (GPTQ/AWQ groups of 128, MX block formats), FP8 training (amax history
//  in Transformer Engine), KV-cache quantization.
//
//  What is NEW (compared with the Max file and the Map quantization file):
//
//    1. A REDUCTION THAT FEEDS A MAP. The scale comes from a reduction over
//       the SAME data that is then quantized. A global (per-tensor) scale
//       forces TWO reads: you cannot quantize element 0 before the max of
//       element N-1 is known.
//
//    2. GRANULARITY DECIDES FUSION AND ACCURACY.
//         per-tensor : 1 scale       -> 2 passes (or a stale scale)
//         per-token  : 1 per row     -> 1 kernel, row re-read from cache
//         per-group  : 1 per 128     -> 1 kernel, ONE read (group fits in registers)
//         per-channel: 1 per column  -> a column reduction (see Row/Col file)
//       Smaller groups = better accuracy (an outlier only hurts its own group)
//       AND easier fusion. Cost: more scales to store (4 bytes per group).
//
//    3. |x| >= 0, SO THE FLOAT BITS ARE ALREADY ORDERED. For non-negative
//       floats, integer order of the bits == float order. atomicMax on the
//       int bits works directly — no ordered-key trick needed (Max file).
//
//    4. DELAYED SCALING. Use the amax of the PREVIOUS step to quantize now
//       (one pass), and compute the new amax in the same kernel for the next
//       step. Values above the stale amax SATURATE (clip). FP8 training does this.
//
//  Test data: a 4096 x 4096 activation-like matrix with
//    - row magnitudes that vary (per-token scales matter),
//    - one OUTLIER CHANNEL (column 7 is 50x larger), like real LLM activations.
//  The table reports the quantization error (RMSE of q*scale vs x, relative
//  to the RMS of x) for every granularity.
//
//  Strategy list:
//     0. Bandwidth reference (cudaMemcpy D2D)
//     1. Naive: atomicMax per element on the int bits
//     2. Per-tensor absmax: float4 + 1 atomicMax per block        (the reduction)
//     3. Per-tensor dynamic quantization: absmax kernel + quantize kernel
//     4. Per-tensor DELAYED scaling: quantize with last amax + new amax, 1 kernel
//     5. Per-token (row) dynamic quantization: warp per row, 1 kernel
//     6. Per-group (128) quantization: one warp step per group, 1 read
//     7. Per-channel (column) absmax + quantize
//     8. FP16 input absmax (__habs2 + __hmax2)
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>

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

constexpr int BLOCK = 256;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr int GROUP = 128;                    // elements per group = 32 lanes x float4

// In this file R * C is a multiple of 128 and C is a multiple of 4 (real code
// pads the last group). Indices are int: valid for N well below 2^31.


// ============================================================
// SHARED HELPERS
// ============================================================

// Round-to-nearest-even, then clamp to [-127, 127] (symmetric INT8).
__device__ __forceinline__ signed char quant8(float x, float inv)
{
    int r = __float2int_rn(x * inv);
    r = max(-127, min(127, r));
    return static_cast<signed char>(r);
}

__device__ __forceinline__ char4 quant8x4(float4 v, float inv)
{
    return make_char4(quant8(v.x, inv), quant8(v.y, inv), quant8(v.z, inv), quant8(v.w, inv));
}

__device__ __forceinline__ float abs_max4(float4 v)
{
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

// Warp ALL-reduce (every lane gets the max): butterfly with __shfl_xor_sync.
__device__ __forceinline__ float warp_allmax(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, o));
    return v;
}

__device__ __forceinline__ float block_max(float v)                    // thread 0
{
    __shared__ float ws[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_allmax(v);
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    v = (threadIdx.x < BLOCK / 32) ? ws[lane] : 0.0f;       // identity 0: all values are >= 0
    if (warp == 0) v = warp_allmax(v);
    return v;
}

// 127 / amax, safe for amax == 0 (all-zero tensor -> all-zero codes).
__device__ __forceinline__ float inv_scale(float amax) { return amax > 0.0f ? 127.0f / amax : 0.0f; }


// ============================================================
// 0. BANDWIDTH REFERENCE
// ============================================================


// ============================================================
// 1. NAIVE: atomicMax PER ELEMENT ON THE INT BITS
// ============================================================
// How it works: every thread does atomicMax((int*)amax, __float_as_int(|x|)).
//   Works because |x| >= 0: for non-negative IEEE floats, larger float =
//   larger int bits (sign bit 0, exponent above mantissa). amax = 0 (memset)
//   is the identity.
// Advantages:
//   - One line, exact, deterministic.
// Disadvantages:
//   - N atomics on one address (serialized). The bit trick is the lesson.
//   - NaN: |NaN| has the biggest bits (0x7fc00000 > +inf 0x7f800000), so a
//     NaN WINS — the scale becomes NaN and every code is garbage. Real
//     kernels check for NaN/Inf before quantizing (Count/Any file).

__global__ void absmax_naive(const float* __restrict__ x, int* __restrict__ amax_bits, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicMax(amax_bits, __float_as_int(fabsf(x[i])));
}


// ============================================================
// 2. PER-TENSOR ABSMAX: float4 + 1 atomicMax PER BLOCK
// ============================================================
// How it works: occupancy-sized grid, float4 grid-stride loop keeping a
//   running max of |x| in a register, block max with shuffles, ONE
//   atomicMax on the int bits per block.
// Memory optimization: one coalesced read (4N bytes), G atomics.
// Advantages:
//   - Bandwidth-bound; single kernel; deterministic (max is exact).
// Disadvantages:
//   - Only the scale — quantizing still needs a second read (strategy 3).

__global__ void __launch_bounds__(BLOCK)
absmax_tensor(const float* __restrict__ x, int* __restrict__ amax_bits, int n)
{
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int stride = BLOCK * gridDim.x;
    float m = 0.0f;
    for (int v = blockIdx.x * BLOCK + threadIdx.x; v < n / 4; v += stride)
        m = fmaxf(m, abs_max4(x4[v]));
    m = block_max(m);
    if (threadIdx.x == 0) atomicMax(amax_bits, __float_as_int(m));
}


// ============================================================
// 3. PER-TENSOR DYNAMIC QUANTIZATION: absmax kernel + quantize kernel
// ============================================================
// How it works: kernel 1 = strategy 2 (amax in device memory). Kernel 2
//   reads amax from device memory, computes 127/amax once per thread, and
//   quantizes float4 -> char4. Block 0 / thread 0 also stores scale = amax/127.
// Memory optimization: read x twice + write codes = 4N + 4N + N = 9N bytes.
//   The scale never visits the host (no sync).
// Advantages:
//   - Exact dynamic per-tensor quantization; simple; char4 stores (4 codes
//     per 4-byte store).
// Disadvantages:
//   - Two full reads of the input (the reduction cannot be fused with a map
//     that needs its result for EVERY element).
//   - Accuracy: ONE scale for everything — the outlier channel (50x) sets the
//     scale, so normal values use only ~2-3 of the 127 levels.

__global__ void __launch_bounds__(BLOCK)
quantize_tensor(const float* __restrict__ x, const int* __restrict__ amax_bits,
                char4* __restrict__ q, float* __restrict__ scale_out, int n)
{
    const float amax = __int_as_float(*amax_bits);
    const float inv  = inv_scale(amax);
    if (blockIdx.x == 0 && threadIdx.x == 0) *scale_out = amax / 127.0f;

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int stride = BLOCK * gridDim.x;
    for (int v = blockIdx.x * BLOCK + threadIdx.x; v < n / 4; v += stride)
        q[v] = quant8x4(x4[v], inv);
}


// ============================================================
// 4. PER-TENSOR DELAYED SCALING (one kernel)
// ============================================================
// How it works: the scale comes from the PREVIOUS step's amax (already in
//   device memory). The kernel quantizes with it AND computes this step's
//   amax (block max + atomicMax) for the next step. One read.
// Memory optimization: 4N + N bytes (half of strategy 3's input reads).
// Advantages:
//   - Single pass; the standard for FP8 TRAINING (Transformer Engine keeps an
//     amax history per tensor and picks the scale from it).
// Disadvantages:
//   - If this step's values are larger than the stale amax, they SATURATE
//     (clip to +-127). Here the stale amax is 95% of the true one, so the top
//     5% of the range clips. Surprise in the RMSE column: the error goes
//     slightly DOWN, because only a few outliers clip while every other value
//     gets a 5% finer step. That is why calibration often uses a percentile
//     instead of the true max. A stale amax that is much too SMALL (a sudden
//     spike) clips many values and the error explodes.
//   - The first step needs a calibration pass.

__global__ void __launch_bounds__(BLOCK)
quantize_delayed(const float* __restrict__ x, const float* __restrict__ amax_prev,
                 char4* __restrict__ q, int* __restrict__ amax_new_bits, int n)
{
    const float inv = inv_scale(*amax_prev);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int stride = BLOCK * gridDim.x;
    float m = 0.0f;
    for (int v = blockIdx.x * BLOCK + threadIdx.x; v < n / 4; v += stride) {
        const float4 a = x4[v];
        q[v] = quant8x4(a, inv);
        m = fmaxf(m, abs_max4(a));
    }
    m = block_max(m);
    if (threadIdx.x == 0) atomicMax(amax_new_bits, __float_as_int(m));
}


// ============================================================
// 5. PER-TOKEN (ROW) DYNAMIC QUANTIZATION: warp per row, 1 kernel
// ============================================================
// How it works: one warp per row. Pass A: lanes read float4 columns and
//   reduce |x| with a butterfly (__shfl_xor_sync), so EVERY lane gets the
//   row amax. Pass B: the warp re-reads the row (a 16 KB row is in L1/L2)
//   and writes char4 codes. Lane 0 writes scale[row].
// Memory optimization: DRAM ~ one read of x + N bytes of codes + 4 bytes per
//   row. The second read is a cache hit.
// Advantages:
//   - One kernel, dynamic, per-row scales: rows with small values get fine
//     resolution. This is "per-token dynamic quantization" of LLM activations.
// Disadvantages:
//   - Relies on cache for the re-read; very long rows -> block per row.
//   - The OUTLIER CHANNEL still sits in every row: each row's scale is set by
//     its column-7 value -> accuracy limited (see the RMSE column).

__global__ void __launch_bounds__(BLOCK)
quantize_per_token(const float* __restrict__ X, char4* __restrict__ Q, float* __restrict__ scales,
                   int rows, int cols)
{
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int     c4  = cols / 4;
    const float4* row = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    char4*        out = Q + static_cast<size_t>(r) * c4;

    float m = 0.0f;
    for (int c = lane; c < c4; c += 32) m = fmaxf(m, abs_max4(row[c]));
    m = warp_allmax(m);                                  // every lane has the row amax

    const float inv = inv_scale(m);
    for (int c = lane; c < c4; c += 32) out[c] = quant8x4(row[c], inv);   // re-read: cache
    if (lane == 0) scales[r] = m / 127.0f;
}


// ============================================================
// 6. PER-GROUP (128) QUANTIZATION: ONE READ, ALL IN REGISTERS
// ============================================================
// How it works: a group = 128 consecutive elements = 32 lanes x one float4.
//   A warp processes one group per step: each lane loads ONE float4, the
//   warp all-reduces |x| (5 shuffles), every lane quantizes its own float4
//   FROM REGISTERS and stores a char4; lane 0 stores the group scale.
//   Warps grid-stride over groups.
// Memory optimization: exactly ONE read of x (4N) + codes (N) + scales
//   (N/32 bytes). No re-read, no second kernel: the reduction result is
//   available while the data is still in registers.
// Advantages:
//   - Single pass AND fine scales: the outlier only hurts the groups that
//     contain column 7 (1 group in 32 per row), and each group also adapts
//     to its row's magnitude. ~15x smaller error than per-tensor here.
//   - The format used by GPTQ/AWQ weight groups and MX block formats.
// Disadvantages:
//   - 4 bytes of scale per 128 codes (+3% memory); the GEMM that consumes the
//     codes must apply a scale per group (more complex dequantization).

__global__ void __launch_bounds__(BLOCK)
quantize_per_group(const float* __restrict__ x, char4* __restrict__ q, float* __restrict__ scales, int n)
{
    const int lane   = threadIdx.x & 31;
    const int warpId = (blockIdx.x * BLOCK + threadIdx.x) >> 5;
    const int warps  = (BLOCK * gridDim.x) >> 5;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int groups = n / GROUP;

    for (int g = warpId; g < groups; g += warps) {       // warp-uniform loop
        const float4 v   = x4[g * 32 + lane];             // 32 lanes x 16 B = 512 B coalesced
        const float  m   = warp_allmax(abs_max4(v));
        q[g * 32 + lane] = quant8x4(v, inv_scale(m));    // straight from registers
        if (lane == 0) scales[g] = m / 127.0f;
    }
}


// ============================================================
// 7. PER-CHANNEL (COLUMN) ABSMAX + QUANTIZE
// ============================================================
// How it works: the Row/Col file's tiled column reduction with max instead of
//   sum (32 columns x 8 row-groups per block, rows split across blocks,
//   partial maxima + a finishing kernel) -> one scale per column. Then a
//   quantize kernel uses scale[col] for each element.
// Memory optimization: read x twice (4N + 4N) + codes (N); scales are tiny.
// Advantages:
//   - Per-channel scales isolate the OUTLIER CHANNEL: column 7 gets its own
//     scale. On THIS data it gives the smallest error of all, because the
//     outliers are exactly one whole column (as in real LLM activations).
//     Standard for WEIGHTS (per output channel); the idea behind SmoothQuant.
// Disadvantages:
//   - Two passes (a column max is a global dependency across all rows).
//   - Does not adapt to rows of different magnitude.

constexpr int TILE_X = 32, TILE_Y = 8;

__global__ void __launch_bounds__(TILE_X * TILE_Y)
col_absmax_tiled(const float* __restrict__ X, float* __restrict__ partial, int R, int C)
{
    __shared__ float sm[TILE_Y][TILE_X];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int col = blockIdx.x * TILE_X + tx;
    float m = 0.0f;
    if (col < C)
        for (int r = blockIdx.y * TILE_Y + ty; r < R; r += gridDim.y * TILE_Y)
            m = fmaxf(m, fabsf(X[static_cast<size_t>(r) * C + col]));
    sm[ty][tx] = m;
    __syncthreads();
    if (ty == 0 && col < C) {
        float t = 0.0f;
        #pragma unroll
        for (int k = 0; k < TILE_Y; ++k) t = fmaxf(t, sm[k][tx]);
        partial[static_cast<size_t>(blockIdx.y) * C + col] = t;
    }
}

__global__ void __launch_bounds__(BLOCK)
col_absmax_finish(const float* __restrict__ partial, float* __restrict__ col_amax, int splits, int C)
{
    const int j = blockIdx.x * BLOCK + threadIdx.x;
    if (j >= C) return;
    float m = 0.0f;
    for (int k = 0; k < splits; ++k) m = fmaxf(m, partial[static_cast<size_t>(k) * C + j]);
    col_amax[j] = m;
}

__global__ void __launch_bounds__(BLOCK)
quantize_per_channel(const float* __restrict__ X, const float* __restrict__ col_amax,
                     char4* __restrict__ Q, int R, int C)
{
    const float4* x4 = reinterpret_cast<const float4*>(X);
    const int c4 = C / 4;
    const int total = R * c4;
    const int stride = BLOCK * gridDim.x;
    for (int v = blockIdx.x * BLOCK + threadIdx.x; v < total; v += stride) {
        const int    c = (v % c4) * 4;                   // first column of this float4
        const float4 a = x4[v];
        Q[v] = make_char4(quant8(a.x, inv_scale(col_amax[c])),     quant8(a.y, inv_scale(col_amax[c + 1])),
                          quant8(a.z, inv_scale(col_amax[c + 2])), quant8(a.w, inv_scale(col_amax[c + 3])));
    }
}


// ============================================================
// 8. FP16 INPUT ABSMAX (__habs2 + __hmax2)
// ============================================================
// How it works: half2 loads; __habs2 and __hmax2 work on two values per
//   instruction IN FP16 (exact: max selects, abs only clears the sign bit);
//   convert to float once per thread for the block max; atomicMax on bits.
// Memory optimization: 2 bytes per element -> ~2x faster than strategy 2.
// Advantages:
//   - Activations are usually FP16/BF16 already; no FP32 needed for a max.
// Disadvantages:
//   - __hmax2 ignores NaN (like fmaxf) — check NaN separately if it matters.

__global__ void __launch_bounds__(BLOCK)
absmax_half2(const __half* __restrict__ x, int* __restrict__ amax_bits, int n)
{
    const __half2* x2 = reinterpret_cast<const __half2*>(x);
    const int stride = BLOCK * gridDim.x;
    __half2 m2 = __float2half2_rn(0.0f);
    for (int v = blockIdx.x * BLOCK + threadIdx.x; v < n / 2; v += stride)
        m2 = __hmax2(m2, __habs2(x2[v]));
    float m = fmaxf(__low2float(m2), __high2float(m2));
    m = block_max(m);
    if (threadIdx.x == 0) atomicMax(amax_bits, __float_as_int(m));
}


// ============================================================
// HOST HELPERS
// ============================================================

static void initialize_data(std::vector<float>& x, int R, int C)
{
    uint32_t state = 12345u;
    for (int r = 0; r < R; ++r) {
        const float row_scale = 0.1f + static_cast<float>(r % 10);          // rows differ in magnitude
        for (int c = 0; c < C; ++c) {
            state = state * 1664525u + 1013904223u;
            float v = row_scale * (2.0f * ((state >> 8) * (1.0f / 16777216.0f)) - 1.0f);
            if (c == 7) v *= 50.0f;                                         // outlier channel
            x[static_cast<size_t>(r) * C + c] = v;
        }
    }
}

// CPU mirror of quant8 (round-half-even + clamp) with the SAME float math.
static signed char cpu_quant8(float x, float amax)
{
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    int r = static_cast<int>(std::nearbyint(x * inv));
    r = std::max(-127, std::min(127, r));
    return static_cast<signed char>(r);
}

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
static int occupancy_grid(Kernel kernel, int threads, int numSMs)
{
    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, kernel, threads, 0));
    return std::max(1, numSMs * perSM);
}

static float bits_to_float(int b) { float f; std::memcpy(&f, &b, 4); return f; }

struct Result {
    std::string name;
    float       ms;
    double      bytes;
    long long   mismatches;     // codes or amax different from the CPU (-1 = not applicable)
    double      rel_rmse;       // quantization error (-1 = no codes)
    bool        ok;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int R = 4096, C = 4096;
    const int N = R * C;                            // multiple of 128
    const int ITERATIONS = 100;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    const int G_AT  = occupancy_grid(absmax_tensor,      BLOCK, numSMs);
    const int G_QT  = occupancy_grid(quantize_tensor,    BLOCK, numSMs);
    const int G_DL  = occupancy_grid(quantize_delayed,   BLOCK, numSMs);
    const int G_GR  = occupancy_grid(quantize_per_group, BLOCK, numSMs);
    const int G_QC  = occupancy_grid(quantize_per_channel, BLOCK, numSMs);
    const int G_H2  = occupancy_grid(absmax_half2,       BLOCK, numSMs);
    const int G_COL = occupancy_grid(col_absmax_tiled,   TILE_X * TILE_Y, numSMs);

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("X: %d x %d floats, row magnitudes 0.1..9.1, column 7 = 50x outlier channel\n\n", R, C);

    // ---------------- Data + CPU references ----------------
    std::vector<float> h_x(N);
    initialize_data(h_x, R, C);

    float ref_amax = 0.0f;
    for (float v : h_x) ref_amax = std::max(ref_amax, std::fabs(v));
    double sumsq = 0.0;
    for (float v : h_x) sumsq += (double)v * v;
    const double rms = std::sqrt(sumsq / N);

    float *d_x = nullptr, *d_copy = nullptr, *d_scales = nullptr, *d_part = nullptr, *d_prev = nullptr;
    int* d_amax = nullptr;
    char4* d_q = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x,    (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_copy, (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q,    (size_t)N));                       // N int8 codes
    CUDA_CHECK(cudaMalloc(&d_scales, (size_t)(N / GROUP) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part, (size_t)1024 * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_amax, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_prev, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<Result> results;
    std::vector<signed char> h_q(N);
    std::vector<float> h_scales(N / GROUP);

    results.push_back({"0. Bandwidth reference (memcpy D2D)",
                       benchmark([&]() { CUDA_CHECK(cudaMemcpyAsync(d_copy, d_x, (size_t)N * sizeof(float),
                                                                    cudaMemcpyDeviceToDevice)); }, ITERATIONS),
                       8.0 * N, -1, -1.0, true});

    auto read_amax = [&]() {
        int b = 0;
        CUDA_CHECK(cudaMemcpy(&b, d_amax, sizeof(int), cudaMemcpyDeviceToHost));
        return bits_to_float(b);
    };
    auto fetch_codes = [&]() {
        CUDA_CHECK(cudaMemcpy(h_q.data(), d_q, (size_t)N, cudaMemcpyDeviceToHost));
    };
    // Compare codes with the CPU, given the amax used for element i; also the RMSE of q*scale.
    auto score = [&](const std::function<float(int)>& amax_of, long long& mism, double& rel_rmse) {
        mism = 0;
        double err2 = 0.0;
        for (int i = 0; i < N; ++i) {
            const float a = amax_of(i);
            if (h_q[i] != cpu_quant8(h_x[i], a)) ++mism;
            const double deq = (double)h_q[i] * (a / 127.0f);
            err2 += (deq - h_x[i]) * (deq - h_x[i]);
        }
        rel_rmse = std::sqrt(err2 / N) / rms;
    };

    // ---------------- 1. Naive atomicMax per element ----------------
    {
        auto run = [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_amax, 0, sizeof(int)));
            absmax_naive<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(d_x, d_amax, N); };
        CUDA_CHECK(cudaMemset(d_amax, 0xFF, sizeof(int)));
        run(); CUDA_KERNEL_CHECK();
        const bool ok = read_amax() == ref_amax;
        results.push_back({"1. Naive atomicMax per element", benchmark(run, 5), 4.0 * N, ok ? 0 : 1, -1.0, ok});
    }

    // ---------------- 2. Per-tensor absmax ----------------
    auto run_absmax = [&]() {
        CUDA_CHECK(cudaMemsetAsync(d_amax, 0, sizeof(int)));
        absmax_tensor<<<G_AT, BLOCK>>>(d_x, d_amax, N); };
    {
        CUDA_CHECK(cudaMemset(d_amax, 0xFF, sizeof(int)));
        run_absmax(); CUDA_KERNEL_CHECK();
        const bool ok = read_amax() == ref_amax;
        results.push_back({"2. Per-tensor absmax (1 atomic/block)", benchmark(run_absmax, ITERATIONS),
                           4.0 * N, ok ? 0 : 1, -1.0, ok});
    }

    // ---------------- 3. Per-tensor dynamic quantization ----------------
    {
        auto run = [&]() {
            run_absmax();
            quantize_tensor<<<G_QT, BLOCK>>>(d_x, d_amax, d_q, d_scales, N); };
        CUDA_CHECK(cudaMemset(d_q, 0x55, (size_t)N));
        run(); CUDA_KERNEL_CHECK();
        fetch_codes();
        long long mism; double rr;
        score([&](int) { return ref_amax; }, mism, rr);
        results.push_back({"3. Per-tensor: absmax + quantize", benchmark(run, ITERATIONS), 9.0 * N, mism, rr, mism == 0});
    }

    // ---------------- 4. Delayed scaling ----------------
    {
        const float prev = 0.95f * ref_amax;                     // last step's amax (stale)
        CUDA_CHECK(cudaMemcpy(d_prev, &prev, sizeof(float), cudaMemcpyHostToDevice));
        auto run = [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_amax, 0, sizeof(int)));
            quantize_delayed<<<G_DL, BLOCK>>>(d_x, d_prev, d_q, d_amax, N); };
        CUDA_CHECK(cudaMemset(d_q, 0x55, (size_t)N));
        run(); CUDA_KERNEL_CHECK();
        fetch_codes();
        long long mism; double rr;
        score([&](int) { return prev; }, mism, rr);
        if (read_amax() != ref_amax) ++mism;                      // the new amax must be exact too
        results.push_back({"4. Per-tensor DELAYED (1 kernel)", benchmark(run, ITERATIONS), 5.0 * N, mism, rr, mism == 0});
    }

    // ---------------- 5. Per-token ----------------
    {
        std::vector<float> row_amax(R, 0.0f);
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) row_amax[r] = std::max(row_amax[r], std::fabs(h_x[(size_t)r * C + c]));
        auto run = [&]() {
            quantize_per_token<<<(R + BLOCK / 32 - 1) / (BLOCK / 32), BLOCK>>>(d_x, d_q, d_scales, R, C); };
        CUDA_CHECK(cudaMemset(d_q, 0x55, (size_t)N));
        run(); CUDA_KERNEL_CHECK();
        fetch_codes();
        long long mism; double rr;
        score([&](int i) { return row_amax[i / C]; }, mism, rr);
        results.push_back({"5. Per-token (row), warp per row", benchmark(run, ITERATIONS),
                           5.0 * N + 4.0 * R, mism, rr, mism == 0});
    }

    // ---------------- 6. Per-group (128) ----------------
    {
        std::vector<float> grp_amax(N / GROUP, 0.0f);
        for (int i = 0; i < N; ++i) grp_amax[i / GROUP] = std::max(grp_amax[i / GROUP], std::fabs(h_x[i]));
        auto run = [&]() { quantize_per_group<<<G_GR, BLOCK>>>(d_x, d_q, d_scales, N); };
        CUDA_CHECK(cudaMemset(d_q, 0x55, (size_t)N));
        run(); CUDA_KERNEL_CHECK();
        fetch_codes();
        long long mism; double rr;
        score([&](int i) { return grp_amax[i / GROUP]; }, mism, rr);
        CUDA_CHECK(cudaMemcpy(h_scales.data(), d_scales, (N / GROUP) * sizeof(float), cudaMemcpyDeviceToHost));
        for (int g = 0; g < N / GROUP; ++g) if (h_scales[g] != grp_amax[g] / 127.0f) ++mism;
        results.push_back({"6. Per-group (128), 1 read", benchmark(run, ITERATIONS),
                           5.0 * N + 4.0 * (N / GROUP), mism, rr, mism == 0});
    }

    // ---------------- 7. Per-channel ----------------
    {
        std::vector<float> col_amax(C, 0.0f);
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) col_amax[c] = std::max(col_amax[c], std::fabs(h_x[(size_t)r * C + c]));
        const int bx = (C + TILE_X - 1) / TILE_X;
        const int S  = std::max(1, std::min((2 * G_COL + bx - 1) / bx, std::min(1024, R / TILE_Y)));
        float* d_colmax = d_scales;                                 // C floats
        auto run = [&]() {
            col_absmax_tiled<<<dim3(bx, S), dim3(TILE_X, TILE_Y)>>>(d_x, d_part, R, C);
            col_absmax_finish<<<(C + BLOCK - 1) / BLOCK, BLOCK>>>(d_part, d_colmax, S, C);
            quantize_per_channel<<<G_QC, BLOCK>>>(d_x, d_colmax, d_q, R, C); };
        CUDA_CHECK(cudaMemset(d_q, 0x55, (size_t)N));
        run(); CUDA_KERNEL_CHECK();
        fetch_codes();
        long long mism; double rr;
        score([&](int i) { return col_amax[i % C]; }, mism, rr);
        results.push_back({"7. Per-channel (column) + quantize", benchmark(run, ITERATIONS), 9.0 * N, mism, rr, mism == 0});
    }

    // ---------------- 8. FP16 absmax ----------------
    {
        std::vector<__half> hh(N);
        float ref_h = 0.0f;
        for (int i = 0; i < N; ++i) { hh[i] = __float2half(h_x[i]); ref_h = std::max(ref_h, std::fabs(__half2float(hh[i]))); }
        __half* d_h = nullptr;
        CUDA_CHECK(cudaMalloc(&d_h, (size_t)N * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(d_h, hh.data(), (size_t)N * sizeof(__half), cudaMemcpyHostToDevice));
        auto run = [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_amax, 0, sizeof(int)));
            absmax_half2<<<G_H2, BLOCK>>>(d_h, d_amax, N); };
        CUDA_CHECK(cudaMemset(d_amax, 0xFF, sizeof(int)));
        run(); CUDA_KERNEL_CHECK();
        const bool ok = read_amax() == ref_h;
        results.push_back({"8. FP16 absmax (__habs2/__hmax2)", benchmark(run, ITERATIONS), 2.0 * N, ok ? 0 : 1, -1.0, ok});
        CUDA_CHECK(cudaFree(d_h));
    }

    // ---------------- Results table ----------------
    std::printf("%-40s %9s %8s %7s %11s %12s  %s\n",
                "Strategy", "ms", "GB/s", "%peak", "mismatches", "quant error", "check");
    std::printf("%s\n", std::string(100, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        const double pct = peakGBs > 0.0 ? 100.0 * gbs / peakGBs : 0.0;
        char mism[32], qe[32];
        if (r.mismatches < 0) std::snprintf(mism, sizeof(mism), "-"); else std::snprintf(mism, sizeof(mism), "%lld", r.mismatches);
        if (r.rel_rmse   < 0) std::snprintf(qe, sizeof(qe), "-");     else std::snprintf(qe, sizeof(qe), "%.4f", r.rel_rmse);
        std::printf("%-40s %9.4f %8.1f %6.1f%% %11s %12s  %s\n",
                    r.name.c_str(), r.ms, gbs, pct, mism, qe, r.ok ? "OK" : "FAIL");
        all_ok = all_ok && r.ok;
    }
    std::printf("\nquant error = RMSE(q * scale - x) / RMS(x). Finer scales -> smaller error.\n");
    std::printf("Per-tensor amax = %.4f (set by the outlier channel).\n", ref_amax);
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_copy)); CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_scales)); CUDA_CHECK(cudaFree(d_part)); CUDA_CHECK(cudaFree(d_amax));
    CUDA_CHECK(cudaFree(d_prev));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — ABSMAX FOR QUANTIZATION
// ============================================================================
//
//  #  | Strategy              | How it works                                | Bytes          | Kernels | Accuracy (outliers) | Use when
//  ---+-----------------------+---------------------------------------------+----------------+---------+---------------------+---------------------------------
//  1  | atomic per element    | atomicMax on int bits of |x|                | 4N             | 1       | —                   | never (shows the bit trick)
//  2  | per-tensor absmax     | float4 + block max + 1 atomic per block     | 4N             | 1       | —                   | computing a tensor scale
//  3  | per-tensor dynamic    | absmax, then quantize (scale on GPU)        | 9N             | 2       | worst (1 scale)     | simple INT8, no outliers
//  4  | per-tensor delayed    | quantize with last amax + compute new amax  | 5N             | 1       | ~per-tensor, clips  | FP8 training (amax history)
//  5  | per-token             | warp per row: amax, re-read from cache, q   | 5N             | 1       | better (row scales) | dynamic activation quant
//  6  | per-group (128)       | 1 float4 per lane, warp all-max, q in regs  | 5N + N/32      | 1       | very good           | weights (GPTQ/AWQ), MX formats
//  7  | per-channel           | tiled column max, then quantize             | 9N             | 3       | best on column outliers | weights per output channel
//  8  | FP16 absmax           | __habs2 + __hmax2, 2 values per instruction | 2N             | 1       | —                   | FP16/BF16 activations
//
//  THE LESSONS (what AbsMax-for-quantization adds):
//    1. A reduction that feeds a map over the same data: a GLOBAL result
//       forces a second read; a LOCAL result (row, group) can be fused.
//    2. Granularity is a trade-off: finer scales = better accuracy + easier
//       fusion, at the cost of storing more scales.
//    3. If the group fits in a warp's registers (32 x float4 = 128), reduce
//       and map without touching memory again: one read.
//    4. Non-negative floats are ordered like ints: atomicMax on the bits.
//    5. Delayed scaling trades accuracy (clipping) for a single pass.
//    6. Outliers dominate per-tensor scales; per-channel/per-group isolate them.
//       The best granularity follows the STRUCTURE of the outliers: whole
//       columns -> per-channel; scattered -> per-group.
//    Expected quant error on this data (CPU estimate): per-tensor 0.24,
//    delayed 0.23, per-token 0.09, per-group 0.016, per-channel 0.0065.
// ============================================================================
