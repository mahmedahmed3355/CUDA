// ============================================================================
//  LAYERNORM / RMSNORM (row-wise) — OPTIMIZATION STRATEGIES
// ============================================================================
//  LayerNorm:  y = (x - mean) * rstd * gamma + beta,   rstd = 1 / sqrt(var + eps)
//  RMSNorm:    y = x * rstd * gamma,                   rstd = 1 / sqrt(mean(x^2) + eps)
//  (one row = one token's hidden vector; gamma/beta are shared by all rows)
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo layernorm_rmsnorm_optimized.cu -o norm
//  Run:     ./norm
//
//  Where it is used: twice per transformer layer (before attention and before
//  the MLP). GPT/BERT use LayerNorm; Llama, Mistral, Qwen use RMSNorm.
//  Usually fused with the RESIDUAL ADD:  h = x + residual;  y = Norm(h).
//
//  What is NEW (everything else comes from the Mean/Variance and Softmax files):
//
//    1. WITH THE ROW IN REGISTERS, TWO-PASS IS FREE. The numerically best
//       variance (mean first, then sum (x - mean)^2) normally needs two reads.
//       From registers the second "pass" costs no memory at all — no need for
//       Welford tricks.
//
//    2. SHIFT INVARIANCE AS A TEST. LayerNorm(x + c) == LayerNorm(x). The
//       table runs every LayerNorm on x + 1000: the naive one-pass variance
//       E[x^2] - E[x]^2 breaks (Mean/Variance file, strategy 2).
//
//    3. FUSION WITH THE RESIDUAL ADD. Unfused: add (read 2, write 1) + norm
//       (read 1, write 1) = 20 B/element. Fused: read x and residual, write h
//       (for the next residual) and y = 16 B/element, one launch.
//
//    4. RMSNORM = ONE REDUCTION. No mean, no beta: fewer FLOPs and one
//       reduction instead of two. Memory traffic is the same.
//
//    5. SAVE (mean, rstd) FOR THE BACKWARD PASS. 8 bytes per row: free.
//
//  Two shapes, same 16.7M elements:
//      A: 16384 x 1024    (hidden 1024: one warp holds a row in registers)
//      B:  2048 x 8192    (hidden 8192, Llama-70B size: one BLOCK holds a row)
//
//  Strategy list:
//     1. Unfused, 3 kernels: row mean | row var | normalize + affine
//     2. Fused warp per row, naive one-pass variance E[x^2] - E[x]^2
//     3. Fused warp per row, 3 passes over the row (two-pass variance)
//     4. Warp per row, row in registers, two-pass from registers (+ saves mean/rstd)
//     5. Block per row, row in registers (hidden 8192)
//     6. Residual add + LayerNorm: (a) 2 kernels, (b) fused
//     7. RMSNorm, row in registers
//     8. Residual add + RMSNorm fused (Llama block)
//     9. FP16 in / FP16 out, FP32 statistics, row in registers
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
constexpr int WARPS = BLOCK / 32;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr float EPS = 1e-5f;

// cols % 4 == 0 everywhere; row offsets use size_t.


// ============================================================
// SHARED HELPERS
// ============================================================

__device__ __forceinline__ float warp_allsum(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
    return v;
}

// Every thread of the block gets the total.
__device__ __forceinline__ float block_allsum(float v)
{
    __shared__ float ws[WARPS];
    __shared__ float total;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_allsum(v);
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < WARPS) ? ws[lane] : 0.0f;
        v = warp_allsum(v);
        if (lane == 0) total = v;
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float sum4(float4 v)   { return (v.x + v.y) + (v.z + v.w); }
__device__ __forceinline__ float sumsq4(float4 v) { return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))); }
__device__ __forceinline__ float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ float4 sub4(float4 a, float s)  { return make_float4(a.x - s, a.y - s, a.z - s, a.w - s); }

// y = (x - mean) * rstd * g + b   (b ignored for RMS)
__device__ __forceinline__ float4 affine4(float4 xc, float rstd, float4 g, float4 b)
{
    return make_float4(fmaf(xc.x * rstd, g.x, b.x), fmaf(xc.y * rstd, g.y, b.y),
                       fmaf(xc.z * rstd, g.z, b.z), fmaf(xc.w * rstd, g.w, b.w));
}


// ============================================================
// 1. UNFUSED, 3 KERNELS: row mean | row var | normalize + affine
// ============================================================
// How it works: kernel 1 writes mean[r]; kernel 2 reads mean[r] and writes
//   rstd[r] (two-pass variance); kernel 3 (element-wise) writes
//   (x - mean[r]) * rstd[r] * gamma[c] + beta[c].
// Memory optimization: none across kernels: x is read 3 times from DRAM.
// Advantages:
//   - Numerically correct; simple building blocks (what a chain of framework
//     ops gives you: mean, sub, pow, mean, rsqrt, mul, mul, add — often worse).
// Disadvantages:
//   - ~16 B/element instead of 8; 3 launches; two R-sized temp arrays.

__global__ void __launch_bounds__(BLOCK)
row_mean_k(const float* __restrict__ X, float* __restrict__ M, int rows, int cols)
{
    const int lane = threadIdx.x & 31, r = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = cols / 4;
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    float s = 0.0f;
    for (int c = lane; c < c4; c += 32) s += sum4(x[c]);
    s = warp_allsum(s);
    if (lane == 0) M[r] = s / cols;
}

__global__ void __launch_bounds__(BLOCK)
row_rstd_k(const float* __restrict__ X, const float* __restrict__ M, float* __restrict__ RS, int rows, int cols)
{
    const int lane = threadIdx.x & 31, r = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = cols / 4;
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    const float m = M[r];
    float q = 0.0f;
    for (int c = lane; c < c4; c += 32) q += sumsq4(sub4(x[c], m));
    q = warp_allsum(q);
    if (lane == 0) RS[r] = rsqrtf(q / cols + EPS);
}

__global__ void __launch_bounds__(BLOCK)
normalize_affine_k(const float* __restrict__ X, const float* __restrict__ M, const float* __restrict__ RS,
                   const float* __restrict__ G, const float* __restrict__ Bt, float* __restrict__ Y,
                   int rows, int cols)
{
    const int c4 = cols / 4;
    const size_t total = static_cast<size_t>(rows) * c4;
    const float4* x  = reinterpret_cast<const float4*>(X);
    const float4* g4 = reinterpret_cast<const float4*>(G);
    const float4* b4 = reinterpret_cast<const float4*>(Bt);
    float4*       y  = reinterpret_cast<float4*>(Y);
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < total;
         i += static_cast<size_t>(BLOCK) * gridDim.x) {
        const int r = static_cast<int>(i / c4), c = static_cast<int>(i % c4);
        y[i] = affine4(sub4(x[i], M[r]), RS[r], g4[c], b4[c]);
    }
}


// ============================================================
// 2. FUSED WARP PER ROW, NAIVE ONE-PASS VARIANCE  E[x^2] - E[x]^2
// ============================================================
// How it works: one read accumulates sum and sum of squares; var = E[x^2] -
//   mean^2; a second pass over the row (from cache) writes y.
// Advantages:
//   - One reduction pass, one launch; correct for data with |mean| << std.
// Disadvantages:
//   - Catastrophic cancellation when |mean| >> std (the x + 1000 column).
//     Activations with a large DC offset do exist (outlier dimensions).
//     The variance can even go negative -> rsqrt of a negative -> NaN.

__global__ void __launch_bounds__(BLOCK)
ln_naive_warp(const float* __restrict__ X, const float* __restrict__ G, const float* __restrict__ Bt,
              float* __restrict__ Y, int rows, int cols)
{
    const int lane = threadIdx.x & 31, r = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = cols / 4;
    const float4* x  = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    float4*       y  = reinterpret_cast<float4*>(Y) + static_cast<size_t>(r) * c4;
    const float4* g4 = reinterpret_cast<const float4*>(G);
    const float4* b4 = reinterpret_cast<const float4*>(Bt);

    float s = 0.0f, q = 0.0f;
    for (int c = lane; c < c4; c += 32) { const float4 v = x[c]; s += sum4(v); q += sumsq4(v); }
    s = warp_allsum(s); q = warp_allsum(q);
    const float mean = s / cols;
    const float rstd = rsqrtf(q / cols - mean * mean + EPS);
    for (int c = lane; c < c4; c += 32) y[c] = affine4(sub4(x[c], mean), rstd, g4[c], b4[c]);
}


// ============================================================
// 3. FUSED WARP PER ROW, 3 PASSES OVER THE ROW
// ============================================================
// How it works: mean pass, (x - mean)^2 pass, write pass — all in one kernel,
//   passes 2 and 3 re-read the row from L1/L2.
// Advantages:
//   - Exact two-pass variance, one launch, no temp arrays, any row length.
// Disadvantages:
//   - 3x the load instructions; depends on cache for the re-reads (worse for
//     long rows with many warps in flight).

__global__ void __launch_bounds__(BLOCK)
ln_3pass_warp(const float* __restrict__ X, const float* __restrict__ G, const float* __restrict__ Bt,
              float* __restrict__ Y, int rows, int cols)
{
    const int lane = threadIdx.x & 31, r = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = cols / 4;
    const float4* x  = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    float4*       y  = reinterpret_cast<float4*>(Y) + static_cast<size_t>(r) * c4;
    const float4* g4 = reinterpret_cast<const float4*>(G);
    const float4* b4 = reinterpret_cast<const float4*>(Bt);

    float s = 0.0f;
    for (int c = lane; c < c4; c += 32) s += sum4(x[c]);
    const float mean = warp_allsum(s) / cols;
    float q = 0.0f;
    for (int c = lane; c < c4; c += 32) q += sumsq4(sub4(x[c], mean));
    const float rstd = rsqrtf(warp_allsum(q) / cols + EPS);
    for (int c = lane; c < c4; c += 32) y[c] = affine4(sub4(x[c], mean), rstd, g4[c], b4[c]);
}


// ============================================================
// 4 / 6b / 7 / 8. WARP PER ROW, ROW IN REGISTERS (one template)
// ============================================================
// How it works: lane k loads float4 columns k, k+32, ... (VPL of them) into a
//   register array (C = VPL * 128). Optional residual: h = x + res, written
//   out for the next layer's residual. Then
//     LayerNorm: mean = allsum(h)/C;  var = allsum((h - mean)^2)/C   <- from registers
//     RMSNorm:   ms   = allsum(h^2)/C
//   and y is written from registers. Lane 0 saves mean/rstd for backward.
// Memory optimization: the minimum: one read of x (and res), one write of y
//   (and h). gamma/beta are shared by all rows -> L1/L2 hits.
// Advantages:
//   - Exact two-pass statistics at one-pass cost; one launch; shift-safe.
//   - Residual fusion saves a full kernel and ~20% of the traffic.
// Disadvantages:
//   - C fixed at compile time (instantiate per hidden size: 768, 1024, 4096...);
//     4*VPL registers per lane for the row.

template <int VPL, bool RMS, bool RESIDUAL>
__global__ void __launch_bounds__(BLOCK)
norm_regs_warp(const float* __restrict__ X, const float* __restrict__ RES,
               const float* __restrict__ G, const float* __restrict__ Bt,
               float* __restrict__ Y, float* __restrict__ H,
               float* __restrict__ mean_out, float* __restrict__ rstd_out, int rows, int cols)
{
    const int lane = threadIdx.x & 31, r = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = cols / 4;                                  // == VPL * 32 (checked on the host)
    const size_t base = static_cast<size_t>(r) * c4;
    const float4* x  = reinterpret_cast<const float4*>(X) + base;
    const float4* g4 = reinterpret_cast<const float4*>(G);
    const float4* b4 = reinterpret_cast<const float4*>(Bt);
    float4*       y  = reinterpret_cast<float4*>(Y) + base;

    float4 v[VPL];
    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        v[k] = x[lane + 32 * k];
        if (RESIDUAL) {
            v[k] = add4(v[k], reinterpret_cast<const float4*>(RES)[base + lane + 32 * k]);
            reinterpret_cast<float4*>(H)[base + lane + 32 * k] = v[k];      // residual stream out
        }
    }

    float mean = 0.0f, rstd;
    if (RMS) {
        float q = 0.0f;
        #pragma unroll
        for (int k = 0; k < VPL; ++k) q += sumsq4(v[k]);
        rstd = rsqrtf(warp_allsum(q) / cols + EPS);
    } else {
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < VPL; ++k) s += sum4(v[k]);
        mean = warp_allsum(s) / cols;
        float q = 0.0f;
        #pragma unroll
        for (int k = 0; k < VPL; ++k) q += sumsq4(sub4(v[k], mean));     // second pass: registers
        rstd = rsqrtf(warp_allsum(q) / cols + EPS);
    }

    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        const int c = lane + 32 * k;
        y[c] = RMS ? affine4(v[k], rstd, g4[c], make_float4(0.f, 0.f, 0.f, 0.f))
                   : affine4(sub4(v[k], mean), rstd, g4[c], b4[c]);
    }
    if (lane == 0 && mean_out) { mean_out[r] = mean; rstd_out[r] = rstd; }
}


// ============================================================
// 5. BLOCK PER ROW, ROW IN REGISTERS (hidden 8192)
// ============================================================
// How it works: one block (256 threads) per row; thread t holds float4
//   columns t, t+256, ... (VPT of them; C = VPT * 1024). Two block all-reduces
//   (mean, then sum of squared deviations from registers), then the write.
// Memory optimization: minimum traffic; 8 warps of loads in flight per row.
// Advantages:
//   - Keeps the "row in registers" benefit for big hidden sizes (4096-16384)
//     where a single warp would need 128-512 floats per lane (spills).
// Disadvantages:
//   - Two __syncthreads-based reductions per row; idle threads if C is small.

template <int VPT>
__global__ void __launch_bounds__(BLOCK)
ln_regs_block(const float* __restrict__ X, const float* __restrict__ G, const float* __restrict__ Bt,
              float* __restrict__ Y, int rows, int cols)
{
    const int c4 = cols / 4;                                  // == VPT * BLOCK
    const size_t base = static_cast<size_t>(blockIdx.x) * c4;
    const float4* x  = reinterpret_cast<const float4*>(X) + base;
    const float4* g4 = reinterpret_cast<const float4*>(G);
    const float4* b4 = reinterpret_cast<const float4*>(Bt);
    float4*       y  = reinterpret_cast<float4*>(Y) + base;

    float4 v[VPT];
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < VPT; ++k) { v[k] = x[threadIdx.x + BLOCK * k]; s += sum4(v[k]); }
    const float mean = block_allsum(s) / cols;
    float q = 0.0f;
    #pragma unroll
    for (int k = 0; k < VPT; ++k) q += sumsq4(sub4(v[k], mean));
    const float rstd = rsqrtf(block_allsum(q) / cols + EPS);
    #pragma unroll
    for (int k = 0; k < VPT; ++k) {
        const int c = threadIdx.x + BLOCK * k;
        y[c] = affine4(sub4(v[k], mean), rstd, g4[c], b4[c]);
    }
    (void)rows;
}


// ============================================================
// 6a. RESIDUAL ADD AS A SEPARATE KERNEL (then strategy 4)
// ============================================================
// How it works: h = x + res written to memory; LayerNorm reads h.
// Memory: add reads 8, writes 4; norm reads 4, writes 4 -> 20 B/element.
// Advantages: modular. Disadvantages: +25% traffic and an extra launch vs 6b.

__global__ void __launch_bounds__(BLOCK)
residual_add_k(const float* __restrict__ X, const float* __restrict__ RES, float* __restrict__ H, size_t n4)
{
    const float4* x = reinterpret_cast<const float4*>(X);
    const float4* r = reinterpret_cast<const float4*>(RES);
    float4*       h = reinterpret_cast<float4*>(H);
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n4;
         i += static_cast<size_t>(BLOCK) * gridDim.x)
        h[i] = add4(x[i], r[i]);
}


// ============================================================
// 9. FP16 IN / FP16 OUT, FP32 STATISTICS, ROW IN REGISTERS
// ============================================================
// How it works: as strategy 4, loading 4 halves (8 bytes) per step and
//   converting to float; statistics and affine in FP32; output rounded to FP16.
//   gamma/beta stay FP32 (they are tiny and shared).
// Memory optimization: 2 B in + 2 B out per element: half of FP32.
// Advantages:
//   - The mixed-precision norm (BF16 is identical with __nv_bfloat162).
// Disadvantages:
//   - Output precision of FP16; never accumulate the statistics in FP16
//     (a 1024-element sum of squares overflows 65504 easily).

struct __align__(8) Half4 { __half2 a, b; };

template <int VPL>
__global__ void __launch_bounds__(BLOCK)
ln_regs_half(const __half* __restrict__ X, const float* __restrict__ G, const float* __restrict__ Bt,
             __half* __restrict__ Y, int rows, int cols)
{
    const int lane = threadIdx.x & 31, r = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = cols / 4;
    const Half4*  x  = reinterpret_cast<const Half4*>(X) + static_cast<size_t>(r) * c4;
    Half4*        y  = reinterpret_cast<Half4*>(Y) + static_cast<size_t>(r) * c4;
    const float4* g4 = reinterpret_cast<const float4*>(G);
    const float4* b4 = reinterpret_cast<const float4*>(Bt);

    float4 v[VPL];
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        const Half4 h = x[lane + 32 * k];
        const float2 lo = __half22float2(h.a), hi = __half22float2(h.b);
        v[k] = make_float4(lo.x, lo.y, hi.x, hi.y);
        s += sum4(v[k]);
    }
    const float mean = warp_allsum(s) / cols;
    float q = 0.0f;
    #pragma unroll
    for (int k = 0; k < VPL; ++k) q += sumsq4(sub4(v[k], mean));
    const float rstd = rsqrtf(warp_allsum(q) / cols + EPS);
    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        const int c = lane + 32 * k;
        const float4 o = affine4(sub4(v[k], mean), rstd, g4[c], b4[c]);
        Half4 h;
        h.a = __floats2half2_rn(o.x, o.y);
        h.b = __floats2half2_rn(o.z, o.w);
        y[c] = h;
    }
}


// ============================================================
// HOST HELPERS
// ============================================================

static void fill_uniform(std::vector<float>& x, uint32_t seed, float lo, float hi)
{
    uint32_t state = seed;
    for (float& v : x) {
        state = state * 1664525u + 1013904223u;
        v = lo + (hi - lo) * ((state >> 8) * (1.0f / 16777216.0f));
    }
}

// CPU reference in double. rms: RMSNorm instead of LayerNorm.
static void cpu_norm(const std::vector<float>& x, const std::vector<float>& g, const std::vector<float>& b,
                     std::vector<float>& y, int rows, int cols, bool rms)
{
    for (int r = 0; r < rows; ++r) {
        const float* xr = x.data() + static_cast<size_t>(r) * cols;
        double mean = 0.0, q = 0.0;
        if (!rms) { for (int c = 0; c < cols; ++c) mean += xr[c]; mean /= cols; }
        for (int c = 0; c < cols; ++c) { const double d = xr[c] - mean; q += d * d; }
        const double rstd = 1.0 / std::sqrt(q / cols + EPS);
        float* yr = y.data() + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c)
            yr[c] = static_cast<float>((xr[c] - mean) * rstd * g[c] + (rms ? 0.0 : b[c]));
    }
}

static double max_abs_err(const float* got, const std::vector<float>& ref)
{
    double worst = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = std::fabs((double)got[i] - ref[i]);
        if (!(e <= worst)) worst = e;                          // NaN propagates
    }
    return worst;
}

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
    const int iterations = one_ms > 20.0f ? 2 : (one_ms > 2.0f ? 10 : 100);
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

struct Shape { const char* name; int R, C; };

struct Cell {
    bool   used = false;
    float  ms = 0.0f;
    double bytes = 0.0;
    double err = 0.0;
    bool   ok = false;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const Shape A = {"16384x1024", 16384, 1024};
    const Shape B = {"2048x8192",  2048,  8192};
    const size_t NE = static_cast<size_t>(A.R) * A.C;          // == B.R * B.C
    constexpr int VPL = 8;                                      // warp: 8 float4/lane -> C = 1024
    constexpr int VPT = 8;                                      // block: 8 float4/thread -> C = 8192
    const double TOL = 1e-4, PROBE_TOL = 1e-2;
    if (A.C != VPL * 128 || B.C != VPT * 4 * BLOCK) { std::fprintf(stderr, "shape/template mismatch\n"); return EXIT_FAILURE; }

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("x in [-0.5, 1.5) (mean 0.5), residual in [-1, 1). GB/s uses each variant's MINIMUM traffic.\n\n");

    // ---------------- Data ----------------
    std::vector<float> h_x(NE), h_res(NE), h_big(NE), h_g(B.C), h_b(B.C), h_h(NE);
    fill_uniform(h_x,   12345u, -0.5f, 1.5f);
    fill_uniform(h_res, 777u,   -1.0f, 1.0f);
    fill_uniform(h_g,   99u,     0.5f, 1.5f);
    fill_uniform(h_b,   55u,    -0.2f, 0.2f);
    for (size_t i = 0; i < NE; ++i) { h_big[i] = h_x[i] + 1000.0f; h_h[i] = h_x[i] + h_res[i]; }

    std::vector<float> refA(NE), refB(NE), refRes(NE), refRms(NE), refRmsRes(NE);
    cpu_norm(h_x, h_g, h_b, refA, A.R, A.C, false);
    cpu_norm(h_x, h_g, h_b, refB, B.R, B.C, false);
    cpu_norm(h_h, h_g, h_b, refRes, A.R, A.C, false);
    cpu_norm(h_x, h_g, h_b, refRms, A.R, A.C, true);
    cpu_norm(h_h, h_g, h_b, refRmsRes, A.R, A.C, true);

    float *d_x, *d_big, *d_res, *d_y, *d_h, *d_g, *d_b, *d_m, *d_rs;
    CUDA_CHECK(cudaMalloc(&d_x,   NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_big, NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_res, NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y,   NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_h,   NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g,   B.C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b,   B.C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_m,   A.R * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rs,  A.R * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   NE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_big, h_big.data(), NE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), NE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g,   h_g.data(),   B.C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b,   h_b.data(),   B.C * sizeof(float), cudaMemcpyHostToDevice));

    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, normalize_affine_k, BLOCK, 0));
    const int G_EW = std::max(1, numSMs * perSM);
    auto wg = [](const Shape& s) { return (s.R + WARPS - 1) / WARPS; };

    struct Strategy {
        const char* name;
        bool onA, onB, probe;                   // probe: LayerNorm is shift-invariant -> test x + 1000
        const std::vector<float>* refA_ptr;
        double bytesA, bytesB;                  // minimum bytes per element
        std::function<void(const Shape&, const float*)> run;
    };
    std::vector<Strategy> strategies = {
        {"1. Unfused: mean | var | normalize", true, true, true, &refA, 16, 16, [&](const Shape& s, const float* in) {
            row_mean_k<<<wg(s), BLOCK>>>(in, d_m, s.R, s.C);
            row_rstd_k<<<wg(s), BLOCK>>>(in, d_m, d_rs, s.R, s.C);
            normalize_affine_k<<<G_EW, BLOCK>>>(in, d_m, d_rs, d_g, d_b, d_y, s.R, s.C); }},
        {"2. Warp/row, naive E[x2]-E[x]2", true, true, true, &refA, 8, 8, [&](const Shape& s, const float* in) {
            ln_naive_warp<<<wg(s), BLOCK>>>(in, d_g, d_b, d_y, s.R, s.C); }},
        {"3. Warp/row, 3 passes (two-pass var)", true, true, true, &refA, 8, 8, [&](const Shape& s, const float* in) {
            ln_3pass_warp<<<wg(s), BLOCK>>>(in, d_g, d_b, d_y, s.R, s.C); }},
        {"4. Warp/row, row in registers", true, false, true, &refA, 8, 0, [&](const Shape& s, const float* in) {
            norm_regs_warp<VPL, false, false><<<wg(s), BLOCK>>>(in, nullptr, d_g, d_b, d_y, nullptr, d_m, d_rs, s.R, s.C); }},
        {"5. Block/row, row in registers", false, true, true, &refB, 0, 8, [&](const Shape& s, const float* in) {
            ln_regs_block<VPT><<<s.R, BLOCK>>>(in, d_g, d_b, d_y, s.R, s.C); }},
        {"6a. Residual add kernel + LN", true, false, false, &refRes, 20, 0, [&](const Shape& s, const float* in) {
            residual_add_k<<<G_EW, BLOCK>>>(in, d_res, d_h, NE / 4);
            norm_regs_warp<VPL, false, false><<<wg(s), BLOCK>>>(d_h, nullptr, d_g, d_b, d_y, nullptr, nullptr, nullptr, s.R, s.C); }},
        {"6b. Residual add + LN fused", true, false, false, &refRes, 16, 0, [&](const Shape& s, const float* in) {
            norm_regs_warp<VPL, false, true><<<wg(s), BLOCK>>>(in, d_res, d_g, d_b, d_y, d_h, nullptr, nullptr, s.R, s.C); }},
        {"7. RMSNorm, row in registers", true, false, false, &refRms, 8, 0, [&](const Shape& s, const float* in) {
            norm_regs_warp<VPL, true, false><<<wg(s), BLOCK>>>(in, nullptr, d_g, d_b, d_y, nullptr, nullptr, nullptr, s.R, s.C); }},
        {"8. Residual add + RMSNorm fused", true, false, false, &refRmsRes, 16, 0, [&](const Shape& s, const float* in) {
            norm_regs_warp<VPL, true, true><<<wg(s), BLOCK>>>(in, d_res, d_g, d_b, d_y, d_h, nullptr, nullptr, s.R, s.C); }},
    };

    struct Row { const char* name; Cell a, b; std::string probe; };
    std::vector<Row> table;
    std::vector<float> got(NE);
    auto fetch = [&]() { CUDA_CHECK(cudaMemcpy(got.data(), d_y, NE * sizeof(float), cudaMemcpyDeviceToHost)); };

    for (const Strategy& st : strategies) {
        Row row{st.name, {}, {}, "-"};
        auto measure = [&](Cell& c, const Shape& s, const std::vector<float>& ref, double bpe) {
            CUDA_CHECK(cudaMemset(d_y, 0xFF, NE * sizeof(float)));
            st.run(s, d_x); CUDA_KERNEL_CHECK(); fetch();
            c.used = true; c.err = max_abs_err(got.data(), ref); c.ok = c.err <= TOL;
            c.ms = benchmark([&]() { st.run(s, d_x); });
            c.bytes = bpe * NE;
            if (st.probe) {
                CUDA_CHECK(cudaMemset(d_y, 0xFF, NE * sizeof(float)));
                st.run(s, d_big); CUDA_KERNEL_CHECK(); fetch();
                const double e = max_abs_err(got.data(), ref);
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%s (%.0e)", std::isnan(e) ? "NaN" : (e <= PROBE_TOL ? "OK" : "WRONG"), e);
                row.probe = buf;
            }
        };
        if (st.onA) measure(row.a, A, *st.refA_ptr, st.bytesA);
        if (st.onB) measure(row.b, B, refB, st.bytesB);
        table.push_back(row);
    }

    // Residual variants must also produce h = x + res exactly.
    {
        std::vector<float> hh(NE);
        norm_regs_warp<VPL, false, true><<<wg(A), BLOCK>>>(d_x, d_res, d_g, d_b, d_y, d_h, nullptr, nullptr, A.R, A.C);
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(hh.data(), d_h, NE * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(hh.data(), h_h.data(), NE * sizeof(float)) != 0) {
            std::printf("residual output h mismatch!\n");
            for (Row& r : table) if (std::strncmp(r.name, "6b", 2) == 0) r.a.ok = false;
        }
    }

    // ---------------- 9. FP16 in/out ----------------
    {
        std::vector<__half> hx(NE), hy(NE);
        std::vector<float> xr(NE), refH(NE);
        for (size_t i = 0; i < NE; ++i) { hx[i] = __float2half(h_x[i]); xr[i] = __half2float(hx[i]); }
        cpu_norm(xr, h_g, h_b, refH, A.R, A.C, false);
        __half *dhx, *dhy;
        CUDA_CHECK(cudaMalloc(&dhx, NE * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dhy, NE * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(dhx, hx.data(), NE * sizeof(__half), cudaMemcpyHostToDevice));
        auto run = [&]() { ln_regs_half<VPL><<<wg(A), BLOCK>>>(dhx, d_g, d_b, dhy, A.R, A.C); };
        CUDA_CHECK(cudaMemset(dhy, 0xFF, NE * sizeof(__half)));
        run(); CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(hy.data(), dhy, NE * sizeof(__half), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < NE; ++i) got[i] = __half2float(hy[i]);
        Row row{"9. FP16 in/out, FP32 stats (regs)", {}, {}, "-"};
        row.a.used = true;
        row.a.err  = max_abs_err(got.data(), refH);
        row.a.ok   = row.a.err <= 5e-3;                       // FP16 output: ~3 decimal digits
        row.a.ms   = benchmark(run);
        row.a.bytes = 4.0 * NE;
        table.push_back(row);
        CUDA_CHECK(cudaFree(dhx)); CUDA_CHECK(cudaFree(dhy));
    }

    // ---------------- Results table ----------------
    std::printf("%-38s | %-30s | %-30s | %s\n", "Strategy", A.name, B.name, "x+1000 (shift)");
    std::printf("%-38s | %9s %8s %11s | %9s %8s %11s |\n", "", "ms", "GB/s", "max err", "ms", "GB/s", "max err");
    std::printf("%s\n", std::string(128, '-').c_str());
    bool all_ok = true;
    auto cell = [&](const Cell& c) {
        if (!c.used) { std::printf(" %9s %8s %11s |", "-", "-", "-"); return; }
        std::printf(" %9.4f %8.1f %8.1e %s|", c.ms, c.bytes / (c.ms * 1e-3) / 1e9, c.err, c.ok ? "OK " : "BAD");
    };
    for (const Row& r : table) {
        std::printf("%-38s |", r.name);
        cell(r.a); cell(r.b);
        std::printf(" %s\n", r.probe.c_str());
        if (r.a.used) all_ok = all_ok && r.a.ok;
        if (r.b.used) all_ok = all_ok && r.b.ok;
    }
    std::printf("\nMinimum bytes/element: LN 8, unfused 16, residual fused 16 (x, res in; h, y out), unfused residual 20, FP16 4.\n");
    std::printf("x+1000 column: LayerNorm must not change; the naive one-pass variance breaks.\n");
    std::printf("%s\n", all_ok ? "All strategies correct on normal data." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_big)); CUDA_CHECK(cudaFree(d_res));
    CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_h)); CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_m)); CUDA_CHECK(cudaFree(d_rs));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — LAYERNORM / RMSNORM
// ============================================================================
//
//  #  | Strategy                  | How it works                                | B/elem | Shift-safe | Row length   | Use when
//  ---+---------------------------+---------------------------------------------+--------+------------+--------------+-------------------------------
//  1  | unfused 3 kernels         | mean | var | normalize                      | ~16    | yes        | any          | never in hot paths
//  2  | naive one-pass            | E[x^2] - E[x]^2, 2nd pass from cache        | 8      | NO         | any          | never (unless centered data)
//  3  | 3 passes over the row     | two-pass var, re-reads from cache           | 8      | yes        | any          | generic fused fallback
//  4  | warp/row, registers       | two-pass from registers, saves mean/rstd    | 8      | yes        | ~512-2048    | DEFAULT for small hidden
//  5  | block/row, registers      | two block all-reduces, row in registers     | 8      | yes        | 4096-16384   | DEFAULT for large hidden
//  6a | add kernel + LN           | h to memory, then LN                        | 20     | yes        | —            | never
//  6b | residual + LN fused       | h = x + res kept in regs, h and y written   | 16     | yes        | as 4         | pre-LN transformer blocks
//  7  | RMSNorm, registers        | one reduction (sum of squares), no beta     | 8      | n/a        | as 4         | Llama-family models
//  8  | residual + RMSNorm fused  | as 6b with RMS                              | 16     | n/a        | as 4         | Llama decoder layers
//  9  | FP16 in/out               | FP32 statistics, FP16 storage               | 4      | yes        | as 4         | mixed precision
//
//  THE LESSONS (what the norms add):
//    1. Row in registers -> exact two-pass statistics at one-pass cost.
//    2. Shift invariance is a free correctness test (x + 1000).
//    3. Fuse the residual add: it is the biggest traffic saving around a norm.
//    4. RMSNorm saves ALU (one reduction), not memory.
//    5. Team per row by hidden size: warp up to ~2K, block up to ~16K.
//    6. Save mean/rstd: the backward pass needs them, and they cost 8 B/row.
// ============================================================================
