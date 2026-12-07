// ============================================================================
//  MEAN & VARIANCE — OPTIMIZATION STRATEGIES (Reduction of statistics)
// ============================================================================
//  mean = (1/N) * sum x[i]          var = (1/N) * sum (x[i] - mean)^2   (population)
//  (sample variance divides by N-1 instead; the reductions are identical)
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo mean_variance_optimized.cu -o meanvar
//  Run:     ./meanvar
//
//  Where it is used: LayerNorm / BatchNorm / GroupNorm statistics (every
//  transformer layer), data normalization, running statistics in training,
//  anomaly detection, image statistics.
//
//  What is NEW compared with Sum / Max / Norm:
//
//    1. CATASTROPHIC CANCELLATION. The "textbook one-pass" formula
//           var = E[x^2] - E[x]^2
//       subtracts two HUGE, nearly equal numbers when the mean is large
//       compared with the spread. Test data here: x = 10000 + u, u in [-1, 1).
//           E[x^2] ~ 100000000.33     E[x]^2 ~ 100000000.00
//       FP32 keeps ~7 digits: both round to ~1.0000000e8 and the difference
//       is garbage — often NEGATIVE. The correct variance is ~0.333.
//
//    2. A REDUCTION WHOSE STATE IS A TRIPLE (n, mean, M2) — Welford's
//       algorithm. Partial results are not added; they are MERGED with
//       Chan's formula:
//           n     = na + nb
//           delta = mean_b - mean_a
//           mean  = mean_a + delta * nb / n
//           M2    = M2_a + M2_b + delta^2 * na * nb / n
//       Associative (up to rounding) -> works in any tree.
//
//    3. COUNTS ARE INTEGERS. N = 2^24 + 3 cannot be stored exactly in a float
//       (24-bit mantissa). Counts travel as int, converted only for the ratio.
//
//    4. MERGES ARE NOT ATOMIC-FRIENDLY. There is no atomic for "merge a
//       triple", so single-pass versions use last-block-done, not atomics.
//
//  Strategy list:
//     0. Bandwidth reference (cudaMemcpy D2D)
//     1. Two-pass: mean first, then sum of squared deviations   (accurate, 2 reads)
//     2. Naive one-pass FP32: E[x^2] - E[x]^2                   (WRONG on this data)
//     3. Naive one-pass FP64 accumulators                       (fixes it, FP64 cost)
//     4. Shifted one-pass: sums of (x - K), K = x[0]            (cheap and accurate)
//     5. Welford per thread + Chan merge (warp shuffles)        (the classic)
//     6. Hybrid: per-thread shifted sums (float4) -> Chan merge (fast + accurate)
//     7. Single pass, last-block-done merge                     (1 kernel)
//     8. Row-wise mean / rstd, one warp per row                 (LayerNorm statistics)
//     9. FP16 input, FP32 statistics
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

// NOTE on indices: int indices, valid for N well below 2^31.


// ============================================================
// SHARED HELPERS
// ============================================================

__device__ __forceinline__ float warp_sum(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(FULL_MASK, v, o);
    return v;
}

__device__ __forceinline__ float block_sum(float v)                    // thread 0
{
    __shared__ float ws[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    v = (threadIdx.x < BLOCK / 32) ? ws[lane] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    return v;
}

__device__ __forceinline__ double block_sum_d(double v)                // thread 0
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

// ---- Welford / Chan -------------------------------------------------------

// Add one sample to (n, mean, m2).
__device__ __forceinline__ void wf_add(int& n, float& mean, float& m2, float x)
{
    n += 1;
    const float delta = x - mean;
    mean += delta / static_cast<float>(n);
    m2   = fmaf(delta, x - mean, m2);              // uses the UPDATED mean
}

// Merge (nb, mb, m2b) into (n, mean, m2) — Chan et al.
__device__ __forceinline__ void wf_merge(int& n, float& mean, float& m2, int nb, float mb, float m2b)
{
    if (nb == 0) return;
    if (n == 0) { n = nb; mean = mb; m2 = m2b; return; }
    const int   nt = n + nb;
    const float d  = mb - mean;
    const float fb = static_cast<float>(nb) / static_cast<float>(nt);
    mean = fmaf(d, fb, mean);
    m2   = m2 + m2b + d * d * static_cast<float>(n) * fb;
    n    = nt;
}

// Block merge of triples (result in thread 0). Three shuffles per step.
__device__ __forceinline__ void block_wf(int& n, float& mean, float& m2)
{
    __shared__ int   wn[BLOCK / 32];
    __shared__ float wm[BLOCK / 32], wq[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        wf_merge(n, mean, m2, __shfl_down_sync(FULL_MASK, n, o),
                 __shfl_down_sync(FULL_MASK, mean, o), __shfl_down_sync(FULL_MASK, m2, o));
    if (lane == 0) { wn[warp] = n; wm[warp] = mean; wq[warp] = m2; }
    __syncthreads();
    if (threadIdx.x < BLOCK / 32) { n = wn[lane]; mean = wm[lane]; m2 = wq[lane]; }
    else                          { n = 0;        mean = 0.0f;     m2 = 0.0f;     }
    if (warp == 0) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            wf_merge(n, mean, m2, __shfl_down_sync(FULL_MASK, n, o),
                     __shfl_down_sync(FULL_MASK, mean, o), __shfl_down_sync(FULL_MASK, m2, o));
    }
}

// Output of every strategy: out[0] = mean, out[1] = variance (population).


// ============================================================
// 0. BANDWIDTH REFERENCE
// ============================================================
// Mean + variance in one pass reads 4N bytes; two-pass reads 8N.


// ============================================================
// 1. TWO-PASS: MEAN, THEN SUM OF SQUARED DEVIATIONS
// ============================================================
// How it works: pass 1 = a Sum reduction -> mean (written to device memory).
//   Pass 2 reads x again and sums (x - mean)^2 -> var. 4 launches.
// Memory optimization: none beyond the Sum file: 8N bytes (two reads).
// Advantages:
//   - Numerically excellent: pass 2 works on CENTERED values, so no
//     cancellation. The reference method in statistics textbooks.
// Disadvantages:
//   - Reads the data twice (~2x the time of a one-pass method).
//   - Impossible on streaming data (you cannot read it again).

__global__ void __launch_bounds__(BLOCK)
sum_kernel(const float* __restrict__ x, float* __restrict__ partial, int n)
{
    const int stride = BLOCK * gridDim.x;
    float s = 0.0f;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride) s += x[i];
    s = block_sum(s);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

__global__ void __launch_bounds__(BLOCK)
finish_mean(const float* __restrict__ partial, float* __restrict__ out, int g, int n)
{
    float s = 0.0f;
    for (int i = threadIdx.x; i < g; i += BLOCK) s += partial[i];
    s = block_sum(s);
    if (threadIdx.x == 0) out[0] = s / static_cast<float>(n);
}

__global__ void __launch_bounds__(BLOCK)
sq_dev_kernel(const float* __restrict__ x, const float* __restrict__ mean_ptr,
              float* __restrict__ partial, int n)
{
    const float m = *mean_ptr;
    const int stride = BLOCK * gridDim.x;
    float q = 0.0f;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride) {
        const float d = x[i] - m;
        q = fmaf(d, d, q);
    }
    q = block_sum(q);
    if (threadIdx.x == 0) partial[blockIdx.x] = q;
}

__global__ void __launch_bounds__(BLOCK)
finish_var(const float* __restrict__ partial, float* __restrict__ out, int g, int n)
{
    float q = 0.0f;
    for (int i = threadIdx.x; i < g; i += BLOCK) q += partial[i];
    q = block_sum(q);
    if (threadIdx.x == 0) out[1] = q / static_cast<float>(n);
}


// ============================================================
// 2. NAIVE ONE-PASS FP32: var = E[x^2] - E[x]^2      (the classic bug)
// ============================================================
// How it works: one pass accumulates S = sum x and Q = sum x^2 (two
//   registers per thread, two block reductions); finish computes
//   mean = S/N, var = Q/N - mean^2.
// Memory optimization: one read (4N), two FMAs per element.
// Advantages:
//   - One pass, trivial code, fast. Correct ONLY when |mean| is small
//     compared with the standard deviation (e.g. already-centered data).
// Disadvantages:
//   - Catastrophic cancellation: Q/N and mean^2 agree in the first ~8
//     digits here, FP32 has ~7. The variance is garbage and can be NEGATIVE
//     (then sqrt -> NaN in a LayerNorm). Kept here as the lesson.

__global__ void __launch_bounds__(BLOCK)
naive_fp32_kernel(const float* __restrict__ x, float* __restrict__ ps, float* __restrict__ pq, int n)
{
    const int stride = BLOCK * gridDim.x;
    float s = 0.0f, q = 0.0f;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride) {
        const float v = x[i];
        s += v;
        q = fmaf(v, v, q);
    }
    s = block_sum(s);
    __syncthreads();                                   // block_sum reuses its shared array
    q = block_sum(q);
    if (threadIdx.x == 0) { ps[blockIdx.x] = s; pq[blockIdx.x] = q; }
}

__global__ void __launch_bounds__(BLOCK)
naive_fp32_finish(const float* __restrict__ ps, const float* __restrict__ pq,
                  float* __restrict__ out, int g, int n)
{
    float s = 0.0f, q = 0.0f;
    for (int i = threadIdx.x; i < g; i += BLOCK) { s += ps[i]; q += pq[i]; }
    s = block_sum(s);
    __syncthreads();
    q = block_sum(q);
    if (threadIdx.x == 0) {
        const float mean = s / static_cast<float>(n);
        out[0] = mean;
        out[1] = q / static_cast<float>(n) - mean * mean;
    }
}


// ============================================================
// 3. NAIVE ONE-PASS WITH FP64 ACCUMULATORS
// ============================================================
// How it works: same formula as 2, but S and Q are doubles (and the final
//   subtraction is done in double). ~16 digits: enough for this data.
// Memory optimization: one read (4N); work moves to FP64 units.
// Advantages:
//   - One pass, simple, accurate for most real data.
// Disadvantages:
//   - FP64 is 1/32..1/64 rate on T4/RTX/L4 — may become compute-bound.
//   - Does NOT fix the formula, only delays the problem: with mean ~1e8 and
//     std ~1, even double cancels. A patch, not a cure.

__global__ void __launch_bounds__(BLOCK)
naive_fp64_kernel(const float* __restrict__ x, double* __restrict__ ps, double* __restrict__ pq, int n)
{
    const int stride = BLOCK * gridDim.x;
    double s = 0.0, q = 0.0;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride) {
        const double v = x[i];
        s += v;
        q = fma(v, v, q);
    }
    s = block_sum_d(s);
    __syncthreads();
    q = block_sum_d(q);
    if (threadIdx.x == 0) { ps[blockIdx.x] = s; pq[blockIdx.x] = q; }
}

__global__ void __launch_bounds__(BLOCK)
naive_fp64_finish(const double* __restrict__ ps, const double* __restrict__ pq,
                  float* __restrict__ out, int g, int n)
{
    double s = 0.0, q = 0.0;
    for (int i = threadIdx.x; i < g; i += BLOCK) { s += ps[i]; q += pq[i]; }
    s = block_sum_d(s);
    __syncthreads();
    q = block_sum_d(q);
    if (threadIdx.x == 0) {
        const double mean = s / n;
        out[0] = static_cast<float>(mean);
        out[1] = static_cast<float>(q / n - mean * mean);
    }
}


// ============================================================
// 4. SHIFTED ONE-PASS: sums of (x - K), K = x[0]
// ============================================================
// How it works: variance does not change when you subtract a constant.
//   Pick K close to the mean (any data value works: here x[0]), accumulate
//   S = sum(x - K), Q = sum((x - K)^2), then
//       mean = K + S/N,     var = Q/N - (S/N)^2
//   The two terms are now SMALL (~0.33 and ~0), so no cancellation.
// Memory optimization: one read (4N); one extra subtract per element.
// Advantages:
//   - One pass, FP32, accurate whenever K is within a few std of the mean.
//   - Same cost as the naive version.
// Disadvantages:
//   - Relies on K being "close": a K far from the mean (an outlier at x[0])
//     brings the cancellation back. Every thread reads x[0] (cached).

__global__ void __launch_bounds__(BLOCK)
shifted_kernel(const float* __restrict__ x, float* __restrict__ ps, float* __restrict__ pq, int n)
{
    const float K = x[0];                              // same shift for every thread
    const int stride = BLOCK * gridDim.x;
    float s = 0.0f, q = 0.0f;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride) {
        const float d = x[i] - K;
        s += d;
        q = fmaf(d, d, q);
    }
    s = block_sum(s);
    __syncthreads();
    q = block_sum(q);
    if (threadIdx.x == 0) { ps[blockIdx.x] = s; pq[blockIdx.x] = q; }
}

__global__ void __launch_bounds__(BLOCK)
shifted_finish(const float* __restrict__ x, const float* __restrict__ ps, const float* __restrict__ pq,
               float* __restrict__ out, int g, int n)
{
    float s = 0.0f, q = 0.0f;
    for (int i = threadIdx.x; i < g; i += BLOCK) { s += ps[i]; q += pq[i]; }
    s = block_sum(s);
    __syncthreads();
    q = block_sum(q);
    if (threadIdx.x == 0) {
        const float ms = s / static_cast<float>(n);    // mean of the shifted data
        out[0] = x[0] + ms;
        out[1] = q / static_cast<float>(n) - ms * ms;
    }
}


// ============================================================
// 5. WELFORD PER THREAD + CHAN MERGE
// ============================================================
// How it works: each thread runs Welford over its grid-stride elements:
//       n += 1; delta = x - mean; mean += delta / n; M2 += delta * (x - mean)
//   then the block merges the 256 triples with Chan's formula (3 shuffles per
//   step), -> G partial triples; one block merges them; var = M2 / n.
// Memory optimization: one read (4N). The state is 3 registers.
// Advantages:
//   - Numerically stable for ANY data (no shift to choose); one pass; works
//     on streaming data; the standard in PyTorch/Apex LayerNorm kernels.
// Disadvantages:
//   - A DIVISION per element (delta / n): ~10x the cost of an FMA. Still
//     hidden behind memory on most GPUs, but not free.
//   - 3 values per shuffle in the tree.

__global__ void __launch_bounds__(BLOCK)
welford_kernel(const float* __restrict__ x, int* __restrict__ pn, float* __restrict__ pm,
               float* __restrict__ pq, int n_total)
{
    const int stride = BLOCK * gridDim.x;
    int n = 0; float mean = 0.0f, m2 = 0.0f;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n_total; i += stride)
        wf_add(n, mean, m2, x[i]);
    block_wf(n, mean, m2);
    if (threadIdx.x == 0) { pn[blockIdx.x] = n; pm[blockIdx.x] = mean; pq[blockIdx.x] = m2; }
}

__global__ void __launch_bounds__(BLOCK)
welford_finish(const int* __restrict__ pn, const float* __restrict__ pm, const float* __restrict__ pq,
               float* __restrict__ out, int g)
{
    int n = 0; float mean = 0.0f, m2 = 0.0f;
    for (int i = threadIdx.x; i < g; i += BLOCK) wf_merge(n, mean, m2, pn[i], pm[i], pq[i]);
    block_wf(n, mean, m2);
    if (threadIdx.x == 0) { out[0] = mean; out[1] = m2 / static_cast<float>(n); }
}


// ============================================================
// 6. HYBRID: PER-THREAD SHIFTED SUMS (float4) -> CHAN MERGE
// ============================================================
// How it works: inside a thread use the CHEAP shifted sums (strategy 4) with
//   the thread's own first value as K_t — no division per element. At the end
//   convert to a Welford triple:
//       n_t, mean_t = K_t + S/n_t, M2_t = Q - S^2/n_t
//   and merge triples across threads/blocks with Chan (strategy 5).
// Memory optimization: one read with 16-byte loads; 2 FMAs + 1 sub per element.
// Advantages:
//   - Welford-level robustness ACROSS threads (merges are exact-ish), shifted
//     cost INSIDE a thread. Each thread's K_t is a real sample of its own
//     data, so it is close to its local mean.
// Disadvantages:
//   - More code; alignment + tail.

__device__ __forceinline__ void shifted_to_triple(int cnt, float K, float s, float q,
                                                  int& n, float& mean, float& m2)
{
    n = cnt;
    if (cnt == 0) { mean = 0.0f; m2 = 0.0f; return; }
    const float ms = s / static_cast<float>(cnt);
    mean = K + ms;
    m2   = fmaxf(q - s * ms, 0.0f);                    // Q - S^2/n, clamped against rounding
}

__global__ void __launch_bounds__(BLOCK)
hybrid_kernel(const float* __restrict__ x, int* __restrict__ pn, float* __restrict__ pm,
              float* __restrict__ pq, int n_total)
{
    const float4* x4     = reinterpret_cast<const float4*>(x);
    const int     n4     = n_total / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    int   cnt = 0;
    float K   = (tid < n4) ? x4[tid].x : ((n4 * 4 + tid < n_total) ? x[n4 * 4 + tid] : 0.0f);
    float s   = 0.0f, q = 0.0f;
    for (int v = tid; v < n4; v += stride) {
        const float4 a = x4[v];
        const float d0 = a.x - K, d1 = a.y - K, d2 = a.z - K, d3 = a.w - K;
        s += (d0 + d1) + (d2 + d3);
        q = fmaf(d0, d0, q); q = fmaf(d1, d1, q); q = fmaf(d2, d2, q); q = fmaf(d3, d3, q);
        cnt += 4;
    }
    const int t = n4 * 4 + tid;
    if (t < n_total) { const float d = x[t] - K; s += d; q = fmaf(d, d, q); cnt += 1; }

    int n; float mean, m2;
    shifted_to_triple(cnt, K, s, q, n, mean, m2);
    block_wf(n, mean, m2);
    if (threadIdx.x == 0) { pn[blockIdx.x] = n; pm[blockIdx.x] = mean; pq[blockIdx.x] = m2; }
}


// ============================================================
// 7. SINGLE PASS, LAST-BLOCK-DONE MERGE
// ============================================================
// How it works: the hybrid kernel of 6; each block writes its triple, fences,
//   bumps a counter; the last block merges all triples in fixed order.
// Why not atomics: a triple merge is not a single atomic operation (no
//   hardware "atomic Chan merge"); a CAS loop over 3 values is impossible
//   without packing, and packing loses precision.
// Advantages:
//   - One kernel; deterministic.
// Disadvantages:
//   - Counter + partial buffers; memory-ordering code (see Sum strategy 11).

__device__ unsigned int g_mv_done = 0;

__global__ void __launch_bounds__(BLOCK)
hybrid_last_block(const float* __restrict__ x, int* __restrict__ pn, float* __restrict__ pm,
                  float* __restrict__ pq, float* __restrict__ out, int n_total)
{
    const float4* x4     = reinterpret_cast<const float4*>(x);
    const int     n4     = n_total / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    int   cnt = 0;
    float K   = (tid < n4) ? x4[tid].x : ((n4 * 4 + tid < n_total) ? x[n4 * 4 + tid] : 0.0f);
    float s   = 0.0f, q = 0.0f;
    for (int v = tid; v < n4; v += stride) {
        const float4 a = x4[v];
        const float d0 = a.x - K, d1 = a.y - K, d2 = a.z - K, d3 = a.w - K;
        s += (d0 + d1) + (d2 + d3);
        q = fmaf(d0, d0, q); q = fmaf(d1, d1, q); q = fmaf(d2, d2, q); q = fmaf(d3, d3, q);
        cnt += 4;
    }
    const int t = n4 * 4 + tid;
    if (t < n_total) { const float d = x[t] - K; s += d; q = fmaf(d, d, q); cnt += 1; }

    int n; float mean, m2;
    shifted_to_triple(cnt, K, s, q, n, mean, m2);
    block_wf(n, mean, m2);

    __shared__ bool is_last;
    if (threadIdx.x == 0) {
        pn[blockIdx.x] = n; pm[blockIdx.x] = mean; pq[blockIdx.x] = m2;
        __threadfence();
        is_last = (atomicAdd(&g_mv_done, 1u) == gridDim.x - 1);
    }
    __syncthreads();

    if (is_last) {
        const volatile int*   vn = pn;
        const volatile float* vm = pm;
        const volatile float* vq = pq;
        n = 0; mean = 0.0f; m2 = 0.0f;
        for (int b = threadIdx.x; b < (int)gridDim.x; b += BLOCK) wf_merge(n, mean, m2, vn[b], vm[b], vq[b]);
        block_wf(n, mean, m2);
        if (threadIdx.x == 0) {
            out[0] = mean;
            out[1] = m2 / static_cast<float>(n);
            g_mv_done = 0;
        }
    }
}


// ============================================================
// 8. ROW-WISE MEAN / RSTD, ONE WARP PER ROW (LayerNorm statistics)
// ============================================================
// How it works: each warp owns one row; lane k reads float4 columns
//   k, k+32, ... with per-lane shifted sums (K = the lane's first value);
//   lanes merge their triples with Chan via shuffles; lane 0 writes
//   mean[r] and rstd[r] = 1 / sqrt(var + eps).
// Memory optimization: coalesced 512-byte warp loads; reads the row once;
//   writes 8 bytes per row; no shared memory, no __syncthreads.
// Advantages:
//   - Exactly the statistics pass of LayerNorm (the next file fuses the
//     normalize step into it). One launch for all rows.
// Disadvantages:
//   - One warp per row is slow for very long rows (use a block per row);
//     cols % 4 == 0 assumed here.

__global__ void __launch_bounds__(BLOCK)
row_mean_rstd(const float* __restrict__ X, float* __restrict__ mean_out, float* __restrict__ rstd_out,
              int rows, int cols, float eps)
{
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5);
    if (row >= rows) return;

    const float4* r4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(row) * cols);
    const int     c4 = cols / 4;

    int   cnt = 0;
    float K   = (lane < c4) ? r4[lane].x : 0.0f;
    float s   = 0.0f, q = 0.0f;
    for (int c = lane; c < c4; c += 32) {
        const float4 a = r4[c];
        const float d0 = a.x - K, d1 = a.y - K, d2 = a.z - K, d3 = a.w - K;
        s += (d0 + d1) + (d2 + d3);
        q = fmaf(d0, d0, q); q = fmaf(d1, d1, q); q = fmaf(d2, d2, q); q = fmaf(d3, d3, q);
        cnt += 4;
    }
    int n; float mean, m2;
    shifted_to_triple(cnt, K, s, q, n, mean, m2);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        wf_merge(n, mean, m2, __shfl_down_sync(FULL_MASK, n, o),
                 __shfl_down_sync(FULL_MASK, mean, o), __shfl_down_sync(FULL_MASK, m2, o));
    if (lane == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rsqrtf(m2 / static_cast<float>(n) + eps);
    }
}


// ============================================================
// 9. FP16 INPUT, FP32 STATISTICS
// ============================================================
// How it works: half2 loads, convert, then the per-thread shifted sums of 6
//   in FP32; Chan merge; finished by welford_finish.
// Memory optimization: 2 bytes per element -> ~2x faster.
// Advantages:
//   - The mixed-precision LayerNorm rule: FP16/BF16 activations, FP32 stats.
// Disadvantages:
//   - FP16 cannot even REPRESENT 10000 + u: the spacing of FP16 numbers near
//     10000 is 8, so every value rounds to exactly 10000 and the variance
//     VANISHES in storage. The FP16 test therefore uses x - 9990 (values in
//     [9, 11), spacing 1/128). Lesson: low-precision STORAGE of un-centered
//     data destroys the spread before any kernel runs.
//     Never compute mean/var in FP16 arithmetic either: sums overflow at 65504.

__global__ void __launch_bounds__(BLOCK)
hybrid_half2(const __half* __restrict__ x, int* __restrict__ pn, float* __restrict__ pm,
             float* __restrict__ pq, int n_total)
{
    const __half2* x2     = reinterpret_cast<const __half2*>(x);
    const int      pairs  = n_total / 2;
    const int      tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int      stride = BLOCK * gridDim.x;

    int   cnt = 0;
    float K   = (tid < pairs) ? __low2float(x2[tid]) : 0.0f;
    float s   = 0.0f, q = 0.0f;
    for (int v = tid; v < pairs; v += stride) {
        const float2 f = __half22float2(x2[v]);
        const float d0 = f.x - K, d1 = f.y - K;
        s += d0 + d1;
        q = fmaf(d0, d0, q); q = fmaf(d1, d1, q);
        cnt += 2;
    }
    if (tid == 0 && (n_total & 1)) {
        const float d = __half2float(x[n_total - 1]) - K;
        s += d; q = fmaf(d, d, q); cnt += 1;
    }
    int n; float mean, m2;
    shifted_to_triple(cnt, K, s, q, n, mean, m2);
    block_wf(n, mean, m2);
    if (threadIdx.x == 0) { pn[blockIdx.x] = n; pm[blockIdx.x] = mean; pq[blockIdx.x] = m2; }
}


// ============================================================
// HOST HELPERS
// ============================================================

// x = 10000 + u, u in [-1, 1): large mean, small spread (var ~ 1/3).
static void initialize_data(std::vector<float>& x)
{
    uint32_t state = 12345u;
    for (float& v : x) {
        state = state * 1664525u + 1013904223u;
        v = 10000.0f + (2.0f * ((state >> 8) * (1.0f / 16777216.0f)) - 1.0f);
    }
}

// Reference: two-pass in long double.
static void cpu_mean_var(const float* x, size_t n, double& mean, double& var)
{
    long double s = 0.0L;
    for (size_t i = 0; i < n; ++i) s += x[i];
    const long double m = s / n;
    long double q = 0.0L;
    for (size_t i = 0; i < n; ++i) { const long double d = x[i] - m; q += d * d; }
    mean = (double)m;
    var  = (double)(q / n);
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

static uint64_t bits2(float a, float b)
{
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4); std::memcpy(&ub, &b, 4);
    return (uint64_t(ua) << 32) | ub;
}

struct Result {
    std::string name;
    float       ms;
    double      bytes;
    double      mean_err, var_err;     // relative errors
    float       var_value;
    bool        deterministic;
    bool        lesson;                // expected to be wrong (strategy 2)
    bool        ok;
};

struct Variant {
    const char* name;
    bool        needs_align16;
    double      bytes_per_elem;
    bool        lesson;
    std::function<void()> run;          // writes out[0] = mean, out[1] = var
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int    N          = (1 << 24) + 3;
    const int    ROWS       = 4096, COLS = 4096;
    const int    ITERATIONS = 100;
    const double TOL_MEAN   = 1e-6;
    const double TOL_VAR    = 1e-3;
    const float  EPS        = 1e-5f;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    const int G_SUM = occupancy_grid(sum_kernel,        numSMs);
    const int G_SQ  = occupancy_grid(sq_dev_kernel,     numSMs);
    const int G_N32 = occupancy_grid(naive_fp32_kernel, numSMs);
    const int G_N64 = occupancy_grid(naive_fp64_kernel, numSMs);
    const int G_SH  = occupancy_grid(shifted_kernel,    numSMs);
    const int G_WF  = occupancy_grid(welford_kernel,    numSMs);
    const int G_HY  = occupancy_grid(hybrid_kernel,     numSMs);
    const int G_LB  = occupancy_grid(hybrid_last_block, numSMs);
    const int G_H2  = occupancy_grid(hybrid_half2,      numSMs);

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d, x = 10000 + u, u in [-1, 1)  (large mean, variance ~ 1/3)\n\n", N);

    // ---------------- Data ----------------
    std::vector<float> h_x(N);
    initialize_data(h_x);
    double ref_mean = 0.0, ref_var = 0.0;
    cpu_mean_var(h_x.data(), N, ref_mean, ref_var);

    const int maxPartials = std::max({G_SUM, G_SQ, G_N32, G_N64, G_SH, G_WF, G_HY, G_LB, G_H2});

    float *d_x = nullptr, *d_copy = nullptr, *d_pA = nullptr, *d_pB = nullptr, *d_out = nullptr;
    int* d_pn = nullptr;
    double *d_dA = nullptr, *d_dB = nullptr;
    float *d_rmean = nullptr, *d_rstd = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x,    N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_copy, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pA, maxPartials * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pB, maxPartials * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pn, maxPartials * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_dA, maxPartials * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_dB, maxPartials * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out, 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rmean, ROWS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rstd,  ROWS * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    const bool aligned = is_aligned16(d_x);

    std::vector<Variant> variants = {
        {"1. Two-pass (mean, then deviations)", false, 8.0, false, [&]() {
            sum_kernel<<<G_SUM, BLOCK>>>(d_x, d_pA, N);
            finish_mean<<<1, BLOCK>>>(d_pA, d_out, G_SUM, N);
            sq_dev_kernel<<<G_SQ, BLOCK>>>(d_x, d_out, d_pA, N);
            finish_var<<<1, BLOCK>>>(d_pA, d_out, G_SQ, N); }},
        {"2. Naive one-pass FP32 E[x2]-E[x]2", false, 4.0, true, [&]() {
            naive_fp32_kernel<<<G_N32, BLOCK>>>(d_x, d_pA, d_pB, N);
            naive_fp32_finish<<<1, BLOCK>>>(d_pA, d_pB, d_out, G_N32, N); }},
        {"3. Naive one-pass, FP64 accumulators", false, 4.0, false, [&]() {
            naive_fp64_kernel<<<G_N64, BLOCK>>>(d_x, d_dA, d_dB, N);
            naive_fp64_finish<<<1, BLOCK>>>(d_dA, d_dB, d_out, G_N64, N); }},
        {"4. Shifted one-pass (K = x[0])", false, 4.0, false, [&]() {
            shifted_kernel<<<G_SH, BLOCK>>>(d_x, d_pA, d_pB, N);
            shifted_finish<<<1, BLOCK>>>(d_x, d_pA, d_pB, d_out, G_SH, N); }},
        {"5. Welford per thread + Chan merge", false, 4.0, false, [&]() {
            welford_kernel<<<G_WF, BLOCK>>>(d_x, d_pn, d_pA, d_pB, N);
            welford_finish<<<1, BLOCK>>>(d_pn, d_pA, d_pB, d_out, G_WF); }},
        {"6. Hybrid: shifted float4 + Chan", true, 4.0, false, [&]() {
            hybrid_kernel<<<G_HY, BLOCK>>>(d_x, d_pn, d_pA, d_pB, N);
            welford_finish<<<1, BLOCK>>>(d_pn, d_pA, d_pB, d_out, G_HY); }},
        {"7. Single pass, last-block merge", true, 4.0, false, [&]() {
            hybrid_last_block<<<G_LB, BLOCK>>>(d_x, d_pn, d_pA, d_pB, d_out, N); }},
    };

    std::vector<Result> results;
    results.push_back({"0. Bandwidth reference (memcpy D2D)",
                       benchmark([&]() { CUDA_CHECK(cudaMemcpyAsync(d_copy, d_x, N * sizeof(float),
                                                                    cudaMemcpyDeviceToDevice)); }, ITERATIONS),
                       8.0 * N, 0.0, 0.0, 0.0f, true, false, true});

    auto read_out = [&](float& m, float& v) {
        float h[2];
        CUDA_CHECK(cudaMemcpy(h, d_out, 2 * sizeof(float), cudaMemcpyDeviceToHost));
        m = h[0]; v = h[1];
    };

    for (const Variant& v : variants) {
        if (v.needs_align16 && !aligned) { std::printf("skip %s: not 16-byte aligned\n", v.name); continue; }
        fill_nan(d_out, 2 * sizeof(float));
        v.run();
        CUDA_KERNEL_CHECK();
        float m = 0.0f, var = 0.0f;
        read_out(m, var);
        bool same = true;
        for (int r = 0; r < 5; ++r) {
            v.run();
            float m2 = 0.0f, v2 = 0.0f;
            read_out(m2, v2);
            same = same && bits2(m2, v2) == bits2(m, var);
        }
        const double me = std::fabs(m - ref_mean) / std::fabs(ref_mean);
        const double ve = std::fabs(var - ref_var) / ref_var;
        const bool   ok = std::isfinite(var) && me < TOL_MEAN && ve < TOL_VAR;
        results.push_back({v.name, benchmark(v.run, ITERATIONS), v.bytes_per_elem * N,
                           me, ve, var, same, v.lesson, ok});
    }

    // ---------------- 8. Row-wise mean / rstd ----------------
    {
        auto run = [&]() {
            row_mean_rstd<<<(ROWS + BLOCK / 32 - 1) / (BLOCK / 32), BLOCK>>>(d_x, d_rmean, d_rstd, ROWS, COLS, EPS);
        };
        fill_nan(d_rmean, ROWS * sizeof(float)); fill_nan(d_rstd, ROWS * sizeof(float));
        run(); CUDA_KERNEL_CHECK();
        std::vector<float> gm(ROWS), gr(ROWS);
        CUDA_CHECK(cudaMemcpy(gm.data(), d_rmean, ROWS * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gr.data(), d_rstd,  ROWS * sizeof(float), cudaMemcpyDeviceToHost));
        double wm = 0.0, wr = 0.0;
        for (int r = 0; r < ROWS; ++r) {
            double rm, rv;
            cpu_mean_var(h_x.data() + (size_t)r * COLS, COLS, rm, rv);
            wm = std::max(wm, std::fabs(gm[r] - rm) / std::fabs(rm));
            wr = std::max(wr, std::fabs(gr[r] - 1.0 / std::sqrt(rv + EPS)) * std::sqrt(rv + EPS));
        }
        const bool ok = std::isfinite(wr) && wm < TOL_MEAN && wr < TOL_VAR;
        results.push_back({"8. Rows: mean/rstd, warp per row", benchmark(run, ITERATIONS),
                           4.0 * ROWS * COLS, wm, wr, NAN, true, false, ok});
    }

    // ---------------- 9. FP16 input ----------------
    {
        std::vector<__half> hh(N);
        std::vector<float>  back(N);
        for (int i = 0; i < N; ++i) { hh[i] = __float2half(h_x[i] - 9990.0f); back[i] = __half2float(hh[i]); }
        double rm = 0.0, rv = 0.0;
        cpu_mean_var(back.data(), N, rm, rv);
        __half* d_h = nullptr;
        CUDA_CHECK(cudaMalloc(&d_h, N * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(d_h, hh.data(), N * sizeof(__half), cudaMemcpyHostToDevice));
        auto run = [&]() {
            hybrid_half2<<<G_H2, BLOCK>>>(d_h, d_pn, d_pA, d_pB, N);
            welford_finish<<<1, BLOCK>>>(d_pn, d_pA, d_pB, d_out, G_H2);
        };
        fill_nan(d_out, 2 * sizeof(float));
        run(); CUDA_KERNEL_CHECK();
        float m = 0.0f, var = 0.0f;
        read_out(m, var);
        const double me = std::fabs(m - rm) / std::fabs(rm);
        const double ve = std::fabs(var - rv) / rv;
        const bool ok = std::isfinite(var) && me < TOL_MEAN && ve < TOL_VAR;
        results.push_back({"9. FP16 input (x - 9990), FP32 stats", benchmark(run, ITERATIONS), 2.0 * N,
                           me, ve, var, true, false, ok});
        CUDA_CHECK(cudaFree(d_h));
    }

    // ---------------- Results table ----------------
    float base_ms = 0.0f;
    for (const Result& r : results) if (r.name.rfind("1. ", 0) == 0) base_ms = r.ms;

    std::printf("%-40s %9s %8s %7s %8s %10s %10s %11s %5s  %s\n",
                "Strategy", "ms", "GB/s", "%peak", "vs 2pass", "mean err", "var err", "var", "same", "check");
    std::printf("%s\n", std::string(128, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        const double pct = peakGBs > 0.0 ? 100.0 * gbs / peakGBs : 0.0;
        const char* check = r.ok ? "OK" : (r.lesson ? "WRONG (lesson)" : "FAIL");
        std::printf("%-40s %9.4f %8.1f %6.1f%% %7.2fx %10.1e %10.1e %11.5f %5s  %s\n",
                    r.name.c_str(), r.ms, gbs, pct, base_ms > 0.0f ? base_ms / r.ms : 0.0,
                    r.mean_err, r.var_err, r.var_value, r.deterministic ? "yes" : "NO", check);
        if (!r.lesson) all_ok = all_ok && r.ok;
    }
    std::printf("\nReference (long double, two-pass): mean = %.6f, var = %.6f\n", ref_mean, ref_var);
    std::printf("%s\n", all_ok ? "All strategies correct (strategy 2 is wrong on purpose)."
                               : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_copy));
    CUDA_CHECK(cudaFree(d_pA)); CUDA_CHECK(cudaFree(d_pB)); CUDA_CHECK(cudaFree(d_pn));
    CUDA_CHECK(cudaFree(d_dA)); CUDA_CHECK(cudaFree(d_dB)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_rmean)); CUDA_CHECK(cudaFree(d_rstd));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — MEAN & VARIANCE
// ============================================================================
//
//  #  | Strategy                  | How it works                             | Bytes | Per-element work     | Accuracy on mean>>std | Use when
//  ---+---------------------------+------------------------------------------+-------+----------------------+-----------------------+---------------------------
//  0  | memcpy reference          | —                                        | 8N    | —                    | —                     | the bar
//  1  | two-pass                  | mean, then sum (x-mean)^2                | 8N    | 1 sub + 1 FMA        | excellent             | data can be re-read, small N
//  2  | naive FP32 E[x2]-E[x]2    | sum and sum of squares                   | 4N    | 1 add + 1 FMA        | GARBAGE (can be < 0)  | never (unless centered data)
//  3  | naive FP64                | same formula, double accumulators        | 4N    | 2 FP64 ops           | good (delays problem) | fast-FP64 GPUs
//  4  | shifted (K = x[0])        | sums of (x-K) and (x-K)^2                | 4N    | 1 sub + add + FMA    | good if K near mean   | cheap one pass, sane data
//  5  | Welford + Chan            | running (n, mean, M2), merge triples     | 4N    | 1 DIVISION + 2 FMA   | excellent, any data   | the robust standard
//  6  | hybrid (shifted + Chan)   | per-thread shift, triples across threads | 4N    | 1 sub + add + FMA    | excellent             | DEFAULT: fast + robust
//  7  | last-block merge          | 6 in one kernel, fixed-order merge       | 4N    | same as 6            | excellent             | one launch, deterministic
//  8  | rows, warp per row        | per-lane shift, Chan over shuffles       | 4RC   | same as 6            | excellent             | LayerNorm statistics
//  9  | FP16 in, FP32 stats       | half2 loads, hybrid in FP32              | 2N    | same as 6            | limited by FP16 data  | mixed precision
//
//  THE LESSONS (what Mean & Variance adds):
//    1. Algebraically equal formulas are NOT numerically equal:
//       E[x^2] - E[x]^2 cancels catastrophically when |mean| >> std.
//    2. Shift the data (variance is shift-invariant) or use Welford.
//    3. Some reductions MERGE states instead of adding numbers:
//       (n, mean, M2) with Chan's formula. Any tree works.
//    4. Counts are integers: floats lose exactness above 2^24.
//    5. Merges of multi-value states are not atomic: use last-block-done.
//    6. Cheap work inside a thread, robust merges across threads (hybrid).
// ============================================================================
