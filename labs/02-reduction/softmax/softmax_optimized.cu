// ============================================================================
//  SOFTMAX (row-wise) — OPTIMIZATION STRATEGIES (Reduce -> Reduce -> Map)
// ============================================================================
//  y[r][c] = exp(x[r][c] - m_r) / d_r
//      m_r = max_c x[r][c]                      (reduction 1: max)
//      d_r = sum_c exp(x[r][c] - m_r)           (reduction 2: sum of exp)
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo softmax_optimized.cu -o softmax
//  Run:     ./softmax
//
//  Where it is used: attention probabilities (every transformer layer),
//  classification outputs, sampling from LLM logits, mixture-of-experts gates.
//
//  What is NEW:
//
//    1. SAFETY. exp(89) overflows FP32. Logits of 100 are normal in LLMs.
//       Subtracting the row max first changes nothing mathematically
//       (softmax(x) = softmax(x - c)) and makes every exponent <= 0.
//       The table runs every strategy on x + 100 to show who survives.
//
//    2. TWO REDUCTIONS + A MAP over the SAME row: max, then sum of exp(x - max),
//       then the division. The naive way reads the row 3 times.
//
//    3. ONLINE SOFTMAX (Milakov & Gimelshein, 2018). Keep a running pair
//       (m, d) and RESCALE d whenever the max grows:
//           m_new = max(m, x);   d = d * exp(m - m_new) + exp(x - m_new)
//       Max and sum in ONE pass. Pairs merge like Welford triples:
//           m = max(m1, m2);     d = d1*exp(m1 - m) + d2*exp(m2 - m)
//       This rescaling trick is the heart of FlashAttention.
//
//    4. KEEP THE ROW IN REGISTERS. A 1024-float row = 32 floats per lane of
//       one warp. Read it ONCE, do both reductions and the map from registers,
//       write once: DRAM traffic = the minimum (read 4C + write 4C per row).
//
//    5. FUSION WITH WHAT SURROUNDS IT: scale (1/sqrt(d_head)) and causal mask
//       before, FP16 in/out, log-softmax (for the loss) after.
//
//  Two shapes, same 16.7M elements:
//      A: 16384 x 1024    attention-like rows (fits in registers)
//      B:   512 x 32768   vocabulary-like rows (too long for registers)
//
//  Strategy list:
//     1. Naive: exp(x) / sum exp(x)                     (UNSAFE: overflows)
//     2. Safe, 3 kernels: row max | row sum exp | normalize
//     3. Safe, fused, warp per row, 3 passes over the row
//     4. Online softmax, warp per row, 2 passes
//     5. Row in registers, 1 read (C = 1024)    (b) with __expf
//     6. Block per row, online (long rows)
//     7. Scale + causal mask: (a) separate kernel + softmax, (b) fused in registers
//     8. FP16 in / FP16 out, FP32 math, row in registers
//     9. Log-softmax, fused in registers                 (for cross-entropy)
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

// All shapes here have cols % 4 == 0. Row offsets use size_t.


// ============================================================
// SHARED HELPERS
// ============================================================

template <bool FAST>
__device__ __forceinline__ float ex(float x) { return FAST ? __expf(x) : expf(x); }

__device__ __forceinline__ float max4(float4 v) { return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)); }

// Butterfly all-reduce: every lane ends with the result.
__device__ __forceinline__ float warp_allmax(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, o));
    return v;
}
__device__ __forceinline__ float warp_allsum(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
    return v;
}

// ---- online softmax state (m, d) ----
// Merge (m2, d2) into (m, d). -INFINITY marks an empty state (d = 0).
__device__ __forceinline__ void md_merge(float& m, float& d, float m2, float d2)
{
    const float mn = fmaxf(m, m2);
    if (mn == -INFINITY) return;                         // both empty (fully masked)
    d = (m  == -INFINITY ? 0.0f : d  * expf(m  - mn)) +
        (m2 == -INFINITY ? 0.0f : d2 * expf(m2 - mn));
    m = mn;
}

// Add 4 values to (m, d): one rescale per float4, not per element.
template <bool FAST>
__device__ __forceinline__ void md_add4(float& m, float& d, float4 v)
{
    const float mn = fmaxf(m, max4(v));
    if (mn == -INFINITY) return;
    d = (m == -INFINITY ? 0.0f : d * ex<FAST>(m - mn))
      + ex<FAST>(v.x - mn) + ex<FAST>(v.y - mn) + ex<FAST>(v.z - mn) + ex<FAST>(v.w - mn);
    m = mn;
}

__device__ __forceinline__ void warp_allmerge(float& m, float& d)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        md_merge(m, d, __shfl_xor_sync(FULL_MASK, m, o), __shfl_xor_sync(FULL_MASK, d, o));
}

// Block all-reduce of (m, d): every thread gets the row's (m, d).
__device__ __forceinline__ void block_allmerge(float& m, float& d)
{
    __shared__ float sm[WARPS], sd[WARPS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    warp_allmerge(m, d);
    if (lane == 0) { sm[warp] = m; sd[warp] = d; }
    __syncthreads();
    if (warp == 0) {
        m = (lane < WARPS) ? sm[lane] : -INFINITY;
        d = (lane < WARPS) ? sd[lane] : 0.0f;
        warp_allmerge(m, d);
        if (lane == 0) { sm[0] = m; sd[0] = d; }
    }
    __syncthreads();
    m = sm[0]; d = sd[0];
}

__device__ __forceinline__ float4 scale4(float4 v, float s) { return make_float4(v.x * s, v.y * s, v.z * s, v.w * s); }


// ============================================================
// 1. NAIVE: exp(x) / sum exp(x)   (UNSAFE)
// ============================================================
// How it works: warp per row; pass 1: d = sum exp(x); pass 2: y = exp(x) / d.
// Advantages:
//   - The textbook formula; one reduction instead of two.
// Disadvantages:
//   - exp(x) overflows to inf for x > 88.7 -> inf / inf = NaN. Real logits
//     reach that easily. It also underflows to 0 for x < -103 (d = 0 -> NaN).
//   - Reads the row twice.

__global__ void __launch_bounds__(BLOCK)
softmax_naive(const float* __restrict__ X, float* __restrict__ Y, int rows, int cols)
{
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = cols / 4;
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    float4*       y = reinterpret_cast<float4*>(Y) + static_cast<size_t>(r) * c4;

    float d = 0.0f;
    for (int c = lane; c < c4; c += 32) {
        const float4 v = x[c];
        d += expf(v.x) + expf(v.y) + expf(v.z) + expf(v.w);
    }
    const float inv = 1.0f / warp_allsum(d);
    for (int c = lane; c < c4; c += 32) {
        const float4 v = x[c];
        y[c] = make_float4(expf(v.x) * inv, expf(v.y) * inv, expf(v.z) * inv, expf(v.w) * inv);
    }
}


// ============================================================
// 2. SAFE, 3 KERNELS: row max | row sum exp | normalize
// ============================================================
// How it works: kernel 1 writes m[r]; kernel 2 reads m[r] and writes d[r];
//   kernel 3 (element-wise) writes y = exp(x - m[r]) / d[r].
// Memory optimization: none across kernels: x is read 3 times from DRAM
//   (16 bytes per element incl. the write instead of 8).
// Advantages:
//   - Safe; each kernel is a simple, reusable building block (what you get
//     by chaining framework ops: max, sub, exp, sum, div — often even more).
// Disadvantages:
//   - 2x the minimum DRAM traffic, 3 launches, two R-sized temp arrays.

__global__ void __launch_bounds__(BLOCK)
row_max_k(const float* __restrict__ X, float* __restrict__ M, int rows, int cols)
{
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = cols / 4;
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    float m = -INFINITY;
    for (int c = lane; c < c4; c += 32) m = fmaxf(m, max4(x[c]));
    m = warp_allmax(m);
    if (lane == 0) M[r] = m;
}

__global__ void __launch_bounds__(BLOCK)
row_sumexp_k(const float* __restrict__ X, const float* __restrict__ M, float* __restrict__ D, int rows, int cols)
{
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = cols / 4;
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    const float m = M[r];
    float d = 0.0f;
    for (int c = lane; c < c4; c += 32) {
        const float4 v = x[c];
        d += expf(v.x - m) + expf(v.y - m) + expf(v.z - m) + expf(v.w - m);
    }
    d = warp_allsum(d);
    if (lane == 0) D[r] = d;
}

__global__ void __launch_bounds__(BLOCK)
normalize_k(const float* __restrict__ X, const float* __restrict__ M, const float* __restrict__ D,
            float* __restrict__ Y, int rows, int cols)
{
    const int c4 = cols / 4;
    const size_t total = static_cast<size_t>(rows) * c4;
    const float4* x = reinterpret_cast<const float4*>(X);
    float4*       y = reinterpret_cast<float4*>(Y);
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < total;
         i += static_cast<size_t>(BLOCK) * gridDim.x) {
        const int   r = static_cast<int>(i / c4);
        const float m = M[r], inv = 1.0f / D[r];
        const float4 v = x[i];
        y[i] = make_float4(expf(v.x - m) * inv, expf(v.y - m) * inv, expf(v.z - m) * inv, expf(v.w - m) * inv);
    }
}


// ============================================================
// 3. SAFE, FUSED, WARP PER ROW, 3 PASSES OVER THE ROW
// ============================================================
// How it works: one kernel; the warp walks its row three times:
//   max -> sum exp(x - m) -> write exp(x - m) / d.
// Memory optimization: passes 2 and 3 re-read a row that is still in L1/L2
//   (4 KB for C = 1024), so DRAM traffic is ~ the minimum on shape A.
//   On shape B (128 KB rows x many warps) the re-reads miss more often.
// Advantages:
//   - Safe, one launch, no temp arrays, simple.
// Disadvantages:
//   - 3 passes = 3x the load instructions and exp computed twice per element;
//     depends on the cache for long rows.

__global__ void __launch_bounds__(BLOCK)
softmax_fused3(const float* __restrict__ X, float* __restrict__ Y, int rows, int cols)
{
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = cols / 4;
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    float4*       y = reinterpret_cast<float4*>(Y) + static_cast<size_t>(r) * c4;

    float m = -INFINITY;
    for (int c = lane; c < c4; c += 32) m = fmaxf(m, max4(x[c]));
    m = warp_allmax(m);

    float d = 0.0f;
    for (int c = lane; c < c4; c += 32) {
        const float4 v = x[c];
        d += expf(v.x - m) + expf(v.y - m) + expf(v.z - m) + expf(v.w - m);
    }
    const float inv = 1.0f / warp_allsum(d);

    for (int c = lane; c < c4; c += 32) {
        const float4 v = x[c];
        y[c] = make_float4(expf(v.x - m) * inv, expf(v.y - m) * inv, expf(v.z - m) * inv, expf(v.w - m) * inv);
    }
}


// ============================================================
// 4. ONLINE SOFTMAX, WARP PER ROW, 2 PASSES
// ============================================================
// How it works: pass 1 keeps a running (m, d) per lane:
//       m_new = max(m, x);  d = d * exp(m - m_new) + exp(x - m_new)
//   (here once per float4: one rescale + 4 exps). Lanes merge their pairs
//   with the butterfly md_merge. Pass 2 writes exp(x - m) / d.
// Memory optimization: one pass fewer than 3 over the row; max and sum come
//   from the SAME load.
// Advantages:
//   - Safe, 2 passes, works for ANY row length (no register limit).
//   - The same rescaling lets FlashAttention process K/V in tiles without
//     ever seeing the whole row.
// Disadvantages:
//   - Extra exp for the rescale (1 per float4); the pair merge is more ALU.

__global__ void __launch_bounds__(BLOCK)
softmax_online_warp(const float* __restrict__ X, float* __restrict__ Y, int rows, int cols)
{
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = cols / 4;
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    float4*       y = reinterpret_cast<float4*>(Y) + static_cast<size_t>(r) * c4;

    float m = -INFINITY, d = 0.0f;
    for (int c = lane; c < c4; c += 32) md_add4<false>(m, d, x[c]);
    warp_allmerge(m, d);

    const float inv = 1.0f / d;
    for (int c = lane; c < c4; c += 32) {
        const float4 v = x[c];
        y[c] = make_float4(expf(v.x - m) * inv, expf(v.y - m) * inv, expf(v.z - m) * inv, expf(v.w - m) * inv);
    }
}


// ============================================================
// 5. ROW IN REGISTERS: ONE READ (C = VPL * 128)
// ============================================================
// How it works: lane k loads float4 columns k, k+32, ..., VPL of them, into
//   an array that the compiler keeps in REGISTERS (fully unrolled loops,
//   compile-time size). Max, exp (stored back in place), sum and the final
//   scaling all happen in registers. One read, one write.
//   Template flags add the fusions of strategies 7b and 9:
//     FAST   : __expf (hardware ex2.approx) instead of expf
//     CAUSAL : x * scale, then -inf for columns > query position
//     LOG    : write log-softmax  x - m - log(d)  instead of probabilities
// Memory optimization: the minimum possible: 4C bytes in, 4C bytes out per
//   row; no cache dependence; no re-reads.
// Advantages:
//   - The fastest softmax for rows up to ~1-2K floats (attention, most
//     classification heads). This is what fused attention kernels do.
// Disadvantages:
//   - C must be known at compile time (one instantiation per size, or
//     padding); VPL * 4 = 32 registers per lane for C = 1024 — much longer
//     rows spill to local memory. Long rows need 4 or 6.

template <int VPL, bool FAST, bool CAUSAL, bool LOG>
__global__ void __launch_bounds__(BLOCK)
softmax_regs(const float* __restrict__ X, float* __restrict__ Y, int rows, int cols, float scale)
{
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = cols / 4;                          // == VPL * 32 (checked on the host)
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    float4*       y = reinterpret_cast<float4*>(Y) + static_cast<size_t>(r) * c4;
    const int q = r % cols;                           // causal: query position of this row

    float4 v[VPL];
    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        v[k] = x[lane + 32 * k];
        if (CAUSAL) {
            v[k] = scale4(v[k], scale);
            const int col = (lane + 32 * k) * 4;
            if (col     > q) v[k].x = -INFINITY;
            if (col + 1 > q) v[k].y = -INFINITY;
            if (col + 2 > q) v[k].z = -INFINITY;
            if (col + 3 > q) v[k].w = -INFINITY;
        }
    }

    float m = -INFINITY;
    #pragma unroll
    for (int k = 0; k < VPL; ++k) m = fmaxf(m, max4(v[k]));
    m = warp_allmax(m);                               // finite: column 0 is never masked

    float d = 0.0f;
    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        const float4 e = make_float4(ex<FAST>(v[k].x - m), ex<FAST>(v[k].y - m),
                                     ex<FAST>(v[k].z - m), ex<FAST>(v[k].w - m));
        d += (e.x + e.y) + (e.z + e.w);
        if (!LOG) v[k] = e;                           // keep exp in place for the write
    }
    d = warp_allsum(d);

    if (LOG) {
        const float lse = m + logf(d);                // log-sum-exp
        #pragma unroll
        for (int k = 0; k < VPL; ++k)
            y[lane + 32 * k] = make_float4(v[k].x - lse, v[k].y - lse, v[k].z - lse, v[k].w - lse);
    } else {
        const float inv = 1.0f / d;
        #pragma unroll
        for (int k = 0; k < VPL; ++k) y[lane + 32 * k] = scale4(v[k], inv);
    }
}


// ============================================================
// 6. BLOCK PER ROW, ONLINE (long rows)
// ============================================================
// How it works: one block of 256 threads per row; each thread runs the online
//   (m, d) over its float4s; block_allmerge combines the 256 pairs (warp
//   butterflies + shared memory) and gives every thread the row's (m, d);
//   second pass writes. Grid = rows.
// Memory optimization: 8 warps share one row -> many loads in flight per row;
//   the second pass hits L2 for rows up to ~ the L2 size / active rows.
// Advantages:
//   - The right team for vocabulary-size rows (32K-256K): a warp per row
//     would loop 256+ times per pass and leave the GPU underused when rows
//     are few.
// Disadvantages:
//   - For short rows most threads idle and every row pays two barriers.
//   - Very few rows (< #SMs) still underfill the GPU -> split the row across
//     blocks and merge (m, d) pairs (the split-K idea; FlashDecoding does this).

__global__ void __launch_bounds__(BLOCK)
softmax_online_block(const float* __restrict__ X, float* __restrict__ Y, int rows, int cols)
{
    const int c4 = cols / 4;
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(blockIdx.x) * c4;
    float4*       y = reinterpret_cast<float4*>(Y) + static_cast<size_t>(blockIdx.x) * c4;

    float m = -INFINITY, d = 0.0f;
    for (int c = threadIdx.x; c < c4; c += BLOCK) md_add4<false>(m, d, x[c]);
    block_allmerge(m, d);

    const float inv = 1.0f / d;
    for (int c = threadIdx.x; c < c4; c += BLOCK) {
        const float4 v = x[c];
        y[c] = make_float4(expf(v.x - m) * inv, expf(v.y - m) * inv, expf(v.z - m) * inv, expf(v.w - m) * inv);
    }
    (void)rows;
}


// ============================================================
// 7a. SCALE + CAUSAL MASK AS A SEPARATE KERNEL
// ============================================================
// How it works: z = x * scale, -inf above the diagonal, written to memory;
//   then softmax (strategy 4) reads z.
// Memory optimization: none — an extra full write + read of the matrix.
// Advantages:
//   - Modular: any mask, any softmax.
// Disadvantages:
//   - 2x the traffic of the fused version (7b = softmax_regs<.., CAUSAL>).

__global__ void __launch_bounds__(BLOCK)
scale_causal_mask(const float* __restrict__ X, float* __restrict__ Z, int rows, int cols, float scale)
{
    const int c4 = cols / 4;
    const size_t total = static_cast<size_t>(rows) * c4;
    const float4* x = reinterpret_cast<const float4*>(X);
    float4*       z = reinterpret_cast<float4*>(Z);
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < total;
         i += static_cast<size_t>(BLOCK) * gridDim.x) {
        const int r = static_cast<int>(i / c4), q = r % cols, col = static_cast<int>(i % c4) * 4;
        float4 v = scale4(x[i], scale);
        if (col     > q) v.x = -INFINITY;
        if (col + 1 > q) v.y = -INFINITY;
        if (col + 2 > q) v.z = -INFINITY;
        if (col + 3 > q) v.w = -INFINITY;
        z[i] = v;
    }
}


// ============================================================
// 8. FP16 IN / FP16 OUT, FP32 MATH, ROW IN REGISTERS
// ============================================================
// How it works: as strategy 5, but each lane loads 4 halves (8 bytes) per
//   step, converts to float, does max / exp / sum in FP32, converts the
//   probabilities back to FP16.
// Memory optimization: 2C in + 2C out per row: half of FP32.
// Advantages:
//   - ~2x faster; the normal case in mixed-precision attention.
// Disadvantages:
//   - Probabilities stored with 11 bits of precision (fine for the next
//     GEMM); never do the exp/sum in FP16 (exp overflows at 11.1 in FP16!).

struct __align__(8) Half4 { __half2 a, b; };

template <int VPL>
__global__ void __launch_bounds__(BLOCK)
softmax_regs_half(const __half* __restrict__ X, __half* __restrict__ Y, int rows, int cols)
{
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = cols / 4;
    const Half4* x = reinterpret_cast<const Half4*>(X) + static_cast<size_t>(r) * c4;
    Half4*       y = reinterpret_cast<Half4*>(Y) + static_cast<size_t>(r) * c4;

    float4 v[VPL];
    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        const Half4  h  = x[lane + 32 * k];
        const float2 lo = __half22float2(h.a), hi = __half22float2(h.b);
        v[k] = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    float m = -INFINITY;
    #pragma unroll
    for (int k = 0; k < VPL; ++k) m = fmaxf(m, max4(v[k]));
    m = warp_allmax(m);
    float d = 0.0f;
    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        v[k] = make_float4(expf(v[k].x - m), expf(v[k].y - m), expf(v[k].z - m), expf(v[k].w - m));
        d += (v[k].x + v[k].y) + (v[k].z + v[k].w);
    }
    const float inv = 1.0f / warp_allsum(d);
    #pragma unroll
    for (int k = 0; k < VPL; ++k) {
        Half4 h;
        h.a = __floats2half2_rn(v[k].x * inv, v[k].y * inv);
        h.b = __floats2half2_rn(v[k].z * inv, v[k].w * inv);
        y[lane + 32 * k] = h;
    }
}


// ============================================================
// HOST HELPERS
// ============================================================

static void initialize_data(std::vector<float>& x)
{
    uint32_t state = 12345u;
    for (float& v : x) {
        state = state * 1664525u + 1013904223u;
        v = 20.0f * ((state >> 8) * (1.0f / 16777216.0f)) - 10.0f;      // logits in [-10, 10)
    }
}

// CPU reference in double. mode: 0 = softmax, 1 = scaled causal softmax, 2 = log-softmax
static void cpu_softmax(const std::vector<float>& x, std::vector<float>& y, int rows, int cols,
                        int mode, float scale)
{
    std::vector<double> z(cols);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x.data() + static_cast<size_t>(r) * cols;
        const int q = r % cols;
        double m = -INFINITY;
        for (int c = 0; c < cols; ++c) {
            z[c] = (mode == 1) ? (c > q ? -INFINITY : (double)(xr[c] * scale)) : (double)xr[c];
            m = std::max(m, z[c]);
        }
        double d = 0.0;
        for (int c = 0; c < cols; ++c) d += std::exp(z[c] - m);
        float* yr = y.data() + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c)
            yr[c] = (mode == 2) ? (float)(z[c] - m - std::log(d)) : (float)(std::exp(z[c] - m) / d);
    }
}

static double max_abs_err(const std::vector<float>& got, const std::vector<float>& ref)
{
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::isinf(ref[i]) && got[i] == ref[i]) continue;          // both -inf (masked, log)
        const double e = std::fabs((double)got[i] - ref[i]);
        if (!(e <= worst)) worst = e;                                    // NaN propagates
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
    bool        used = false;
    float       ms = 0.0f;
    double      bytes = 0.0;          // minimum DRAM bytes for this run
    double      err = 0.0;
    bool        ok = false;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const Shape A = {"16384x1024", 16384, 1024};
    const Shape B = {"512x32768",  512,   32768};
    const size_t NE    = static_cast<size_t>(A.R) * A.C;          // == B.R * B.C
    const float  SCALE = 0.125f;                                   // 1/sqrt(64), a typical head size
    constexpr int VPL  = 8;                                        // 8 float4 per lane = 1024 columns

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;
    if (A.C != VPL * 128) { std::fprintf(stderr, "shape A must have VPL*128 columns\n"); return EXIT_FAILURE; }

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("Logits in [-10, 10). GB/s uses the MINIMUM traffic (read 4 B + write 4 B per element).\n\n");

    // ---------------- Data, references ----------------
    std::vector<float> h_x(NE), h_big(NE);
    initialize_data(h_x);
    for (size_t i = 0; i < NE; ++i) h_big[i] = h_x[i] + 100.0f;     // softmax(x + 100) == softmax(x)

    std::vector<float> refA(NE), refB(NE), refMask(NE), refLog(NE);
    cpu_softmax(h_x, refA, A.R, A.C, 0, 1.0f);
    cpu_softmax(h_x, refB, B.R, B.C, 0, 1.0f);
    cpu_softmax(h_x, refMask, A.R, A.C, 1, SCALE);
    cpu_softmax(h_x, refLog, A.R, A.C, 2, 1.0f);

    float *d_x = nullptr, *d_big = nullptr, *d_y = nullptr, *d_z = nullptr, *d_m = nullptr, *d_d = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x,   NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_big, NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y,   NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z,   NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_m,   A.R * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d,   A.R * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   NE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_big, h_big.data(), NE * sizeof(float), cudaMemcpyHostToDevice));

    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, normalize_k, BLOCK, 0));
    const int G_NORM = std::max(1, numSMs * perSM);
    auto warp_grid = [](const Shape& s) { return (s.R + WARPS - 1) / WARPS; };

    // A strategy runs on a shape with an input pointer (d_x or d_big).
    struct Strategy {
        const char* name;
        bool onA, onB;
        const std::vector<float>* refA_ptr;      // reference for shape A (refA, refMask or refLog)
        double tolerance;
        std::function<void(const Shape&, const float*)> run;
    };
    std::vector<Strategy> strategies = {
        {"1. Naive exp(x)/sum (UNSAFE)", true, true, &refA, 1e-6, [&](const Shape& s, const float* in) {
            softmax_naive<<<warp_grid(s), BLOCK>>>(in, d_y, s.R, s.C); }},
        {"2. Safe, 3 kernels", true, true, &refA, 1e-6, [&](const Shape& s, const float* in) {
            row_max_k<<<warp_grid(s), BLOCK>>>(in, d_m, s.R, s.C);
            row_sumexp_k<<<warp_grid(s), BLOCK>>>(in, d_m, d_d, s.R, s.C);
            normalize_k<<<G_NORM, BLOCK>>>(in, d_m, d_d, d_y, s.R, s.C); }},
        {"3. Safe fused, warp/row, 3 passes", true, true, &refA, 1e-6, [&](const Shape& s, const float* in) {
            softmax_fused3<<<warp_grid(s), BLOCK>>>(in, d_y, s.R, s.C); }},
        {"4. Online, warp/row, 2 passes", true, true, &refA, 1e-6, [&](const Shape& s, const float* in) {
            softmax_online_warp<<<warp_grid(s), BLOCK>>>(in, d_y, s.R, s.C); }},
        {"5. Row in registers, 1 read", true, false, &refA, 1e-6, [&](const Shape& s, const float* in) {
            softmax_regs<VPL, false, false, false><<<warp_grid(s), BLOCK>>>(in, d_y, s.R, s.C, 1.0f); }},
        {"5b. Registers + __expf", true, false, &refA, 1e-6, [&](const Shape& s, const float* in) {
            softmax_regs<VPL, true, false, false><<<warp_grid(s), BLOCK>>>(in, d_y, s.R, s.C, 1.0f); }},
        {"6. Block per row, online", true, true, &refA, 1e-6, [&](const Shape& s, const float* in) {
            softmax_online_block<<<s.R, BLOCK>>>(in, d_y, s.R, s.C); }},
        {"7a. Scale+mask kernel, then softmax", true, false, &refMask, 1e-6, [&](const Shape& s, const float* in) {
            scale_causal_mask<<<G_NORM, BLOCK>>>(in, d_z, s.R, s.C, SCALE);
            softmax_online_warp<<<warp_grid(s), BLOCK>>>(d_z, d_y, s.R, s.C); }},
        {"7b. Scale+mask fused in registers", true, false, &refMask, 1e-6, [&](const Shape& s, const float* in) {
            softmax_regs<VPL, false, true, false><<<warp_grid(s), BLOCK>>>(in, d_y, s.R, s.C, SCALE); }},
        {"9. Log-softmax in registers", true, false, &refLog, 1e-4, [&](const Shape& s, const float* in) {
            softmax_regs<VPL, false, false, true><<<warp_grid(s), BLOCK>>>(in, d_y, s.R, s.C, 1.0f); }},
    };

    // ---------------- Run ----------------
    struct Row { const char* name; Cell a, b; std::string big; };
    std::vector<Row> table;
    std::vector<float> got(NE);
    auto fetch = [&]() { CUDA_CHECK(cudaMemcpy(got.data(), d_y, NE * sizeof(float), cudaMemcpyDeviceToHost)); };

    for (const Strategy& st : strategies) {
        Row row{st.name, {}, {}, "-"};
        if (st.onA) {
            CUDA_CHECK(cudaMemset(d_y, 0xFF, NE * sizeof(float)));
            st.run(A, d_x); CUDA_KERNEL_CHECK(); fetch();
            row.a.used = true;
            row.a.err  = max_abs_err(got, *st.refA_ptr);
            row.a.ok   = row.a.err <= st.tolerance;
            row.a.ms   = benchmark([&]() { st.run(A, d_x); });
            row.a.bytes = 8.0 * NE;
            // large-logit probe (softmax is shift-invariant, so the reference is the same)
            CUDA_CHECK(cudaMemset(d_y, 0xFF, NE * sizeof(float)));
            st.run(A, d_big); CUDA_KERNEL_CHECK(); fetch();
            const double e = max_abs_err(got, *st.refA_ptr);
            row.big = std::isnan(e) ? "NaN" : (e <= 100 * st.tolerance ? "OK" : "wrong");
        }
        if (st.onB) {
            CUDA_CHECK(cudaMemset(d_y, 0xFF, NE * sizeof(float)));
            st.run(B, d_x); CUDA_KERNEL_CHECK(); fetch();
            row.b.used = true;
            row.b.err  = max_abs_err(got, refB);
            row.b.ok   = row.b.err <= st.tolerance;
            row.b.ms   = benchmark([&]() { st.run(B, d_x); });
            row.b.bytes = 8.0 * NE;
        }
        table.push_back(row);
    }

    // ---------------- 8. FP16 in / out (shape A) ----------------
    {
        std::vector<__half> hx(NE), hy(NE);
        std::vector<float> xr(NE), refH(NE);
        for (size_t i = 0; i < NE; ++i) { hx[i] = __float2half(h_x[i]); xr[i] = __half2float(hx[i]); }
        cpu_softmax(xr, refH, A.R, A.C, 0, 1.0f);
        __half *dhx = nullptr, *dhy = nullptr;
        CUDA_CHECK(cudaMalloc(&dhx, NE * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dhy, NE * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(dhx, hx.data(), NE * sizeof(__half), cudaMemcpyHostToDevice));
        auto run = [&]() { softmax_regs_half<VPL><<<warp_grid(A), BLOCK>>>(dhx, dhy, A.R, A.C); };
        CUDA_CHECK(cudaMemset(dhy, 0xFF, NE * sizeof(__half)));
        run(); CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(hy.data(), dhy, NE * sizeof(__half), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < NE; ++i) got[i] = __half2float(hy[i]);
        Row row{"8. FP16 in/out, FP32 math (regs)", {}, {}, "-"};
        row.a.used = true;
        row.a.err  = max_abs_err(got, refH);
        row.a.ok   = row.a.err <= 1e-4;                    // FP16 output rounding
        row.a.ms   = benchmark(run);
        row.a.bytes = 4.0 * NE;                            // 2 B in + 2 B out per element
        table.push_back(row);
        CUDA_CHECK(cudaFree(dhx)); CUDA_CHECK(cudaFree(dhy));
    }

    // ---------------- Results table ----------------
    std::printf("%-36s | %-30s | %-30s | %s\n", "Strategy", A.name, B.name, "x+100");
    std::printf("%-36s | %9s %8s %11s | %9s %8s %11s |\n", "", "ms", "GB/s", "max err", "ms", "GB/s", "max err");
    std::printf("%s\n", std::string(118, '-').c_str());
    bool all_ok = true;
    auto cell = [&](const Cell& c) {
        if (!c.used) { std::printf(" %9s %8s %11s |", "-", "-", "-"); return; }
        std::printf(" %9.4f %8.1f %8.1e %s|", c.ms, c.bytes / (c.ms * 1e-3) / 1e9, c.err, c.ok ? "OK " : "BAD");
    };
    for (const Row& r : table) {
        std::printf("%-36s |", r.name);
        cell(r.a);
        cell(r.b);
        std::printf(" %s\n", r.big.c_str());
        if (r.a.used) all_ok = all_ok && r.a.ok;
        if (r.b.used) all_ok = all_ok && r.b.ok;
    }
    std::printf("\nGB/s counts the minimum traffic: 8 B/element for FP32, 4 B/element for the FP16 row.\n");
    std::printf("x+100 column: softmax must not change; the naive formula overflows (NaN).\n");
    std::printf("%s\n", all_ok ? "All strategies correct on normal logits." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_big)); CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_z)); CUDA_CHECK(cudaFree(d_m)); CUDA_CHECK(cudaFree(d_d));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SOFTMAX
// ============================================================================
//
//  #  | Strategy                | How it works                               | DRAM traffic       | Safe | Row length     | Use when
//  ---+-------------------------+--------------------------------------------+--------------------+------+----------------+--------------------------------
//  1  | naive exp/sum           | sum exp(x), then exp(x)/sum                | ~8 B/elem (+reread)| NO   | any            | never (overflows at x > 88)
//  2  | safe, 3 kernels         | max | sum exp | normalize                  | ~16 B/elem         | yes  | any            | never in hot paths
//  3  | fused, 3 passes         | warp walks the row 3 times                 | ~8 (cache rereads) | yes  | short/medium   | simple fused softmax
//  4  | online, 2 passes        | running (m, d), rescale when max grows     | ~8 (1 reread)      | yes  | ANY            | unknown/long rows, tiles
//  5  | row in registers        | 1 read, everything in registers            | 8 (minimum)        | yes  | <= ~2K (fixed) | attention rows: DEFAULT
//  5b | + __expf                | hardware exp approximation                 | 8                  | yes  | <= ~2K         | when exp shows in the profile
//  6  | block per row, online   | 256 threads per row, block (m, d) merge    | ~8                 | yes  | long (vocab)   | LLM logits, sampling
//  7a | mask kernel + softmax   | separate scale/mask pass                   | ~16                | yes  | any            | never in hot paths
//  7b | mask fused in registers | scale + causal -inf applied on load        | 8                  | yes  | <= ~2K         | attention (unfused fallback)
//  8  | FP16 in/out             | half loads/stores, FP32 exp/sum            | 4 (minimum)        | yes  | <= ~2K         | mixed precision
//  9  | log-softmax             | x - m - log(d), from registers             | 8                  | yes  | <= ~2K         | input of cross-entropy
//
//  THE LESSONS (what Softmax adds):
//    1. Subtract the max: shift-invariance makes exp safe. Always.
//    2. Two dependent reductions can be done in ONE pass with ONLINE
//       rescaling (m, d) -> the foundation of FlashAttention / FlashDecoding.
//    3. If the row fits in registers, read it once: the absolute minimum
//       traffic. Template on the row length.
//    4. Team per row by length again: warp for ~1K, block for ~32K+, split
//       rows across blocks when rows are few (merge (m, d) pairs).
//    5. Fuse what surrounds it: scale, mask, dtype conversion, log.
//    6. Never compute exp/sum in FP16: exp overflows at 11.1 in FP16.
// ============================================================================
