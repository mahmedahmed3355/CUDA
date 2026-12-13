// ============================================================================
//  CROSS-ENTROPY LOSS (+ GRADIENT) — OPTIMIZATION STRATEGIES
// ============================================================================
//  logits x: [rows, V] (one row per token / sample), labels y: [rows]
//  per row:   lse_r  = log sum_c exp(x[r][c])          (log-sum-exp, a reduction)
//             loss_r = lse_r - x[r][y_r]               (gather the target logit)
//  loss     = mean_r loss_r                            (a second reduction)
//  gradient = d loss / d x[r][c] = (softmax(x)[r][c] - [c == y_r]) / rows
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo cross_entropy_optimized.cu -o xent
//  Run:     ./xent
//
//  Where it is used: the loss of every classifier and every LLM (next-token
//  prediction over a vocabulary of 32K-256K). For LLMs the logits tensor is
//  the BIGGEST activation of the whole model: rows x V x 4 bytes (8K tokens x
//  128K vocab = 4 GB in FP32). Its kernel speed AND memory matter.
//
//  What is NEW (it combines Softmax, Sum, Count):
//
//    1. NEVER log(softmax(x)). A probability below ~1e-38 is 0 in FP32 and
//       log(0) = -inf -> loss = inf. The loss only needs lse - x[target]:
//       no probabilities, no log of small numbers. (Column "logits x8".)
//
//    2. THE FORWARD NEEDS ONE READ. lse comes from the ONLINE (m, d) pass of
//       the Softmax file; the target logit is one extra load per row. No
//       second pass, no write of anything N-sized: 4 bytes per element.
//
//    3. FORWARD + BACKWARD IN ONE KERNEL. The gradient needs exactly the
//       numbers the forward just computed (m, d). Fusing them saves a launch
//       and the second read of the row often hits the cache.
//
//    4. IN-PLACE GRADIENT. The logits are not needed after the gradient is
//       computed, so the gradient can OVERWRITE them: saves a rows x V buffer
//       (gigabytes for LLMs). Memory optimization, not speed.
//
//    5. EXTRA REDUCTIONS IN THE SAME PASS: label smoothing needs sum(x) too;
//       ignore_index (padding = -100) needs a COUNT of valid rows for the mean.
//
//  Two shapes, same 16.7M logits:
//      A: 4096 x 4096      (classifier-like, warp per row)
//      B:  512 x 32768     (LLM vocabulary, block per row)
//
//  Strategy list:
//     1. Unfused, unsafe: softmax -> log -> gather -> mean   (4 kernels, log of probs)
//     2. Fused forward: online lse + gather per row, then mean kernel   (deterministic)
//     3. Fused forward, mean by atomicAdd                    (1 kernel, NOT deterministic)
//     4. Forward (saves lse) + separate backward kernel
//     5. Fused forward + backward in one kernel
//     6. Fused forward + backward, gradient IN PLACE (overwrites logits)
//     7. Label smoothing (eps = 0.1), same single pass
//     8. ignore_index = -100 (10% padding rows), mean over valid rows
//     9. FP16 logits, FP32 math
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
constexpr int   IGNORE_INDEX = -100;
constexpr float SMOOTH_EPS   = 0.1f;

// V % 4 == 0 everywhere; row offsets use size_t.


// ============================================================
// SHARED HELPERS: online (m, d) from the Softmax file
// ============================================================

__device__ __forceinline__ float max4(float4 v) { return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)); }
__device__ __forceinline__ float sum4(float4 v) { return (v.x + v.y) + (v.z + v.w); }

__device__ __forceinline__ void md_merge(float& m, float& d, float m2, float d2)
{
    const float mn = fmaxf(m, m2);
    if (mn == -INFINITY) return;
    d = (m  == -INFINITY ? 0.0f : d  * expf(m  - mn)) +
        (m2 == -INFINITY ? 0.0f : d2 * expf(m2 - mn));
    m = mn;
}

__device__ __forceinline__ void md_add4(float& m, float& d, float4 v)
{
    const float mn = fmaxf(m, max4(v));
    d = (m == -INFINITY ? 0.0f : d * expf(m - mn))
      + expf(v.x - mn) + expf(v.y - mn) + expf(v.z - mn) + expf(v.w - mn);
    m = mn;
}

__device__ __forceinline__ float warp_allsum(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
    return v;
}

__device__ __forceinline__ void warp_allmerge(float& m, float& d)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        md_merge(m, d, __shfl_xor_sync(FULL_MASK, m, o), __shfl_xor_sync(FULL_MASK, d, o));
}

// Block all-reduce of (m, d) — every thread gets the row's pair.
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

// Mean of per-row losses (one block, fixed order: deterministic).
// IGNORE: divide by the number of rows whose label != IGNORE_INDEX.
template <bool IGNORE>
__global__ void __launch_bounds__(BLOCK)
mean_loss_k(const float* __restrict__ loss_rows, const int* __restrict__ labels, float* __restrict__ out, int rows)
{
    __shared__ float ws[WARPS], wc[WARPS];
    float s = 0.0f, c = 0.0f;
    for (int r = threadIdx.x; r < rows; r += BLOCK) {
        s += loss_rows[r];
        c += (!IGNORE || labels[r] != IGNORE_INDEX) ? 1.0f : 0.0f;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    s = warp_allsum(s); c = warp_allsum(c);
    if (lane == 0) { ws[warp] = s; wc[warp] = c; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float S = 0.0f, Cn = 0.0f;
        for (int w = 0; w < WARPS; ++w) { S += ws[w]; Cn += wc[w]; }
        out[0] = Cn > 0.0f ? S / Cn : 0.0f;
    }
}


// ============================================================
// 1. UNFUSED, UNSAFE: softmax -> log -> gather -> mean
// ============================================================
// How it works: kernel 1 writes probabilities p (a safe softmax); kernel 2
//   writes log p; kernel 3 gathers -log p[target] per row; kernel 4 = mean.
//   This is torch.log(torch.softmax(x)) followed by nll_loss.
// Memory optimization: none: p and log p are written and read back
//   (~20 B per element instead of 4).
// Advantages:
//   - Built from separate, familiar ops.
// Disadvantages:
//   - UNSAFE: p underflows to 0 for logits ~87 below the row max ->
//     log(0) = -inf -> loss = inf (column "logits x8").
//   - 5x the traffic of the fused forward; two N-sized temp buffers.

__global__ void __launch_bounds__(BLOCK)
softmax_rows_k(const float* __restrict__ X, float* __restrict__ P, int rows, int V)
{
    const int lane = threadIdx.x & 31, r = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = V / 4;
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    float4*       p = reinterpret_cast<float4*>(P) + static_cast<size_t>(r) * c4;
    float m = -INFINITY, d = 0.0f;
    for (int c = lane; c < c4; c += 32) md_add4(m, d, x[c]);
    warp_allmerge(m, d);
    const float inv = 1.0f / d;
    for (int c = lane; c < c4; c += 32) {
        const float4 v = x[c];
        p[c] = make_float4(expf(v.x - m) * inv, expf(v.y - m) * inv, expf(v.z - m) * inv, expf(v.w - m) * inv);
    }
}

__global__ void __launch_bounds__(BLOCK)
log_k(const float* __restrict__ P, float* __restrict__ L, size_t n)
{
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n;
         i += static_cast<size_t>(BLOCK) * gridDim.x)
        L[i] = logf(P[i]);
}

__global__ void __launch_bounds__(BLOCK)
nll_gather_k(const float* __restrict__ L, const int* __restrict__ labels, float* __restrict__ loss_rows, int rows, int V)
{
    const int r = blockIdx.x * BLOCK + threadIdx.x;
    if (r < rows) loss_rows[r] = -L[static_cast<size_t>(r) * V + labels[r]];
}


// ============================================================
// 2. FUSED FORWARD: online lse + gather, per row (then mean kernel)
// ============================================================
// How it works: one pass over the row with the online (m, d); lse = m + log d;
//   lane 0 loads the target logit x[r][y_r]; loss_r = lse - x_target.
//   Writes loss_r and lse_r (for the backward). Warp per row (A) or block
//   per row (B). A one-block kernel takes the mean (fixed order).
//   Template flags add strategies 7 and 8:
//     SMOOTH : label smoothing — also accumulates sum(x) in the same pass:
//              loss = (1 - eps) * (lse - x_t) + eps * (lse - sum(x) / V)
//     IGNORE : rows with label == -100 contribute 0 and are not counted.
// Memory optimization: ONE read of the logits (4 B/element), nothing
//   N-sized written. Safe: no probability is ever formed.
// Advantages:
//   - The minimum possible forward traffic; numerically safe; deterministic.
// Disadvantages:
//   - The gradient still needs another pass (strategies 4-6).

template <bool SMOOTH, bool IGNORE>
__global__ void __launch_bounds__(BLOCK)
ce_fwd_warp(const float* __restrict__ X, const int* __restrict__ labels,
            float* __restrict__ loss_rows, float* __restrict__ lse_rows, int rows, int V)
{
    const int lane = threadIdx.x & 31, r = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int label = labels[r];
    if (IGNORE && label == IGNORE_INDEX) {                    // whole warp skips the row
        if (lane == 0) { loss_rows[r] = 0.0f; lse_rows[r] = 0.0f; }
        return;
    }
    const int c4 = V / 4;
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;

    float m = -INFINITY, d = 0.0f, sx = 0.0f;
    for (int c = lane; c < c4; c += 32) {
        const float4 v = x[c];
        md_add4(m, d, v);
        if (SMOOTH) sx += sum4(v);
    }
    warp_allmerge(m, d);
    if (SMOOTH) sx = warp_allsum(sx);

    if (lane == 0) {
        const float lse = m + logf(d);
        const float xt  = X[static_cast<size_t>(r) * V + label];
        float loss = lse - xt;
        if (SMOOTH) loss = (1.0f - SMOOTH_EPS) * loss + SMOOTH_EPS * (lse - sx / V);
        loss_rows[r] = loss;
        lse_rows[r]  = lse;
    }
}

__global__ void __launch_bounds__(BLOCK)
ce_fwd_block(const float* __restrict__ X, const int* __restrict__ labels,
             float* __restrict__ loss_rows, float* __restrict__ lse_rows, int rows, int V)
{
    const int r  = blockIdx.x;
    const int c4 = V / 4;
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    float m = -INFINITY, d = 0.0f;
    for (int c = threadIdx.x; c < c4; c += BLOCK) md_add4(m, d, x[c]);
    block_allmerge(m, d);
    if (threadIdx.x == 0) {
        const float lse = m + logf(d);
        loss_rows[r] = lse - X[static_cast<size_t>(r) * V + labels[r]];
        lse_rows[r]  = lse;
    }
    (void)rows;
}


// ============================================================
// 3. FUSED FORWARD, MEAN BY atomicAdd (one kernel)
// ============================================================
// How it works: as 2 (warp per row), but lane 0 does atomicAdd(loss, loss_r / rows).
// Advantages:
//   - One launch; no per-row buffer.
// Disadvantages:
//   - NOT deterministic (float atomics in random order): the loss value changes
//     in the last bits between identical runs — annoying for reproducible
//     training and for debugging. *out must be zeroed first.

__global__ void __launch_bounds__(BLOCK)
ce_fwd_atomic(const float* __restrict__ X, const int* __restrict__ labels, float* __restrict__ out, int rows, int V)
{
    const int lane = threadIdx.x & 31, r = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = V / 4;
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    float m = -INFINITY, d = 0.0f;
    for (int c = lane; c < c4; c += 32) md_add4(m, d, x[c]);
    warp_allmerge(m, d);
    if (lane == 0) {
        const float loss = m + logf(d) - X[static_cast<size_t>(r) * V + labels[r]];
        atomicAdd(out, loss / rows);
    }
}


// ============================================================
// 4. FORWARD (saves lse) + SEPARATE BACKWARD KERNEL
// ============================================================
// How it works: the forward of 2 stores lse_r. The backward is element-wise:
//   grad = (exp(x - lse_r) - [c == y_r]) / rows    (softmax = exp(x - lse))
// Memory optimization: the saved lse means the backward needs no reduction:
//   read 4 + write 4. Total with the forward: 12 B/element, 2-3 launches.
// Advantages:
//   - Clean separation (the framework calls forward and backward at
//     different times); the saved lse (4 B per row) avoids recomputing (m, d).
// Disadvantages:
//   - Reads the logits twice from DRAM (forward, backward) — by the time the
//     backward runs, they are long gone from the cache.

__global__ void __launch_bounds__(BLOCK)
ce_bwd_k(const float* __restrict__ X, const int* __restrict__ labels, const float* __restrict__ lse_rows,
         float* __restrict__ G, int rows, int V)
{
    const int c4 = V / 4;
    const size_t total = static_cast<size_t>(rows) * c4;
    const float inv_rows = 1.0f / rows;
    const float4* x = reinterpret_cast<const float4*>(X);
    float4*       g = reinterpret_cast<float4*>(G);
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < total;
         i += static_cast<size_t>(BLOCK) * gridDim.x) {
        const int r = static_cast<int>(i / c4), c = static_cast<int>(i % c4) * 4;
        const float lse = lse_rows[r];
        const int   t   = labels[r] - c;                       // target position inside this float4
        const float4 v  = x[i];
        g[i] = make_float4((expf(v.x - lse) - (t == 0)) * inv_rows, (expf(v.y - lse) - (t == 1)) * inv_rows,
                           (expf(v.z - lse) - (t == 2)) * inv_rows, (expf(v.w - lse) - (t == 3)) * inv_rows);
    }
}


// ============================================================
// 5 / 6. FUSED FORWARD + BACKWARD (optionally IN PLACE)
// ============================================================
// How it works: pass 1 = the online (m, d) of the forward; the row's loss is
//   written; pass 2 re-reads the row (L1/L2 for 16 KB rows) and writes the
//   gradient. If G == X the gradient overwrites the logits (strategy 6):
//   every element is read and then written by the SAME thread, and the target
//   logit is read in pass 1, so in-place is safe. That is why X and G are NOT
//   declared __restrict__ here.
// Memory optimization: one kernel; DRAM ~ read 4 + write 4 per element when
//   the second read hits the cache. In place: no extra rows x V buffer.
// Advantages:
//   - The fastest training step for the loss; in place saves gigabytes for
//     LLM vocabularies (the trick used by Liger / Megatron fused CE).
// Disadvantages:
//   - Only valid when the logits are not needed afterwards (true for the
//     loss in training); breaks the forward/backward API separation.
//   - (Even better, and harder: fuse the loss into the LM-head GEMM so the
//     logits are never materialized at all — "cut cross-entropy".)

__global__ void __launch_bounds__(BLOCK)
ce_fwd_bwd_warp(const float* X, const int* __restrict__ labels, float* __restrict__ loss_rows,
                float* G, int rows, int V)
{
    const int lane = threadIdx.x & 31, r = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = V / 4;
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    float4*       g = reinterpret_cast<float4*>(G) + static_cast<size_t>(r) * c4;
    const int label = labels[r];
    const float xt = X[static_cast<size_t>(r) * V + label];   // read BEFORE any in-place write

    float m = -INFINITY, d = 0.0f;
    for (int c = lane; c < c4; c += 32) md_add4(m, d, x[c]);
    warp_allmerge(m, d);
    const float lse = m + logf(d);
    if (lane == 0) loss_rows[r] = lse - xt;

    const float inv_rows = 1.0f / rows;
    for (int c = lane; c < c4; c += 32) {
        const float4 v = x[c];
        const int t = label - 4 * c;
        g[c] = make_float4((expf(v.x - lse) - (t == 0)) * inv_rows, (expf(v.y - lse) - (t == 1)) * inv_rows,
                           (expf(v.z - lse) - (t == 2)) * inv_rows, (expf(v.w - lse) - (t == 3)) * inv_rows);
    }
}

__global__ void __launch_bounds__(BLOCK)
ce_fwd_bwd_block(const float* X, const int* __restrict__ labels, float* __restrict__ loss_rows,
                 float* G, int rows, int V)
{
    const int r  = blockIdx.x;
    const int c4 = V / 4;
    const float4* x = reinterpret_cast<const float4*>(X) + static_cast<size_t>(r) * c4;
    float4*       g = reinterpret_cast<float4*>(G) + static_cast<size_t>(r) * c4;
    const int label = labels[r];
    const float xt = X[static_cast<size_t>(r) * V + label];

    float m = -INFINITY, d = 0.0f;
    for (int c = threadIdx.x; c < c4; c += BLOCK) md_add4(m, d, x[c]);
    block_allmerge(m, d);                                     // contains __syncthreads: xt is read before
    const float lse = m + logf(d);
    if (threadIdx.x == 0) loss_rows[r] = lse - xt;

    const float inv_rows = 1.0f / rows;
    for (int c = threadIdx.x; c < c4; c += BLOCK) {
        const float4 v = x[c];
        const int t = label - 4 * c;
        g[c] = make_float4((expf(v.x - lse) - (t == 0)) * inv_rows, (expf(v.y - lse) - (t == 1)) * inv_rows,
                           (expf(v.z - lse) - (t == 2)) * inv_rows, (expf(v.w - lse) - (t == 3)) * inv_rows);
    }
}


// ============================================================
// 9. FP16 LOGITS, FP32 MATH (forward, warp per row)
// ============================================================
// How it works: load 4 halves per step, convert, online (m, d) in FP32.
// Memory optimization: 2 B per element: half the forward time.
// Advantages:
//   - Logits from a mixed-precision LM head are FP16/BF16 already.
// Disadvantages:
//   - The logits themselves carry only ~3 digits; the loss is still computed
//     in FP32 (never exp/sum in FP16: exp overflows at 11.1).

struct __align__(8) Half4 { __half2 a, b; };

__global__ void __launch_bounds__(BLOCK)
ce_fwd_warp_half(const __half* __restrict__ X, const int* __restrict__ labels,
                 float* __restrict__ loss_rows, int rows, int V)
{
    const int lane = threadIdx.x & 31, r = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c4 = V / 4;
    const Half4* x = reinterpret_cast<const Half4*>(X) + static_cast<size_t>(r) * c4;
    float m = -INFINITY, d = 0.0f;
    for (int c = lane; c < c4; c += 32) {
        const Half4 h = x[c];
        const float2 lo = __half22float2(h.a), hi = __half22float2(h.b);
        md_add4(m, d, make_float4(lo.x, lo.y, hi.x, hi.y));
    }
    warp_allmerge(m, d);
    if (lane == 0) loss_rows[r] = m + logf(d) - __half2float(X[static_cast<size_t>(r) * V + labels[r]]);
}


// ============================================================
// HOST HELPERS
// ============================================================

static void fill_logits(std::vector<float>& x, float scale)
{
    uint32_t state = 12345u;
    for (float& v : x) {
        state = state * 1664525u + 1013904223u;
        v = scale * (20.0f * ((state >> 8) * (1.0f / 16777216.0f)) - 10.0f);   // [-10, 10) * scale
    }
}

static void fill_labels(std::vector<int>& y, int V, bool with_ignore)
{
    uint32_t state = 4242u;
    for (int& v : y) {
        state = state * 1664525u + 1013904223u;
        v = static_cast<int>((state >> 8) % static_cast<uint32_t>(V));
        if (with_ignore && ((state >> 3) % 10u) == 0u) v = IGNORE_INDEX;       // ~10% padding
    }
}

// CPU reference (double). Returns the mean loss; fills lse and optionally the gradient.
static double cpu_ce(const std::vector<float>& x, const std::vector<int>& y, int rows, int V,
                     bool smooth, std::vector<double>* grad)
{
    double total = 0.0;
    int valid = 0;
    for (int r = 0; r < rows; ++r) {
        if (y[r] == IGNORE_INDEX) continue;
        const float* xr = x.data() + static_cast<size_t>(r) * V;
        double m = -INFINITY, sx = 0.0;
        for (int c = 0; c < V; ++c) { m = std::max(m, (double)xr[c]); sx += xr[c]; }
        double d = 0.0;
        for (int c = 0; c < V; ++c) d += std::exp(xr[c] - m);
        const double lse = m + std::log(d);
        double loss = lse - xr[y[r]];
        if (smooth) loss = (1.0 - SMOOTH_EPS) * loss + SMOOTH_EPS * (lse - sx / V);
        total += loss;
        ++valid;
        if (grad)
            for (int c = 0; c < V; ++c)
                (*grad)[static_cast<size_t>(r) * V + c] = (std::exp(xr[c] - lse) - (c == y[r] ? 1.0 : 0.0)) / rows;
    }
    return valid ? total / valid : 0.0;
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

struct Shape { const char* name; int R, V; };

struct Cell {
    bool   used = false;
    float  ms = 0.0f;
    double bytes = 0.0;
    double err = 0.0;          // relative error of the mean loss (and gradient, if any)
    bool   same = true;        // same bits on repeated runs
    bool   ok = false;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const Shape A = {"4096x4096", 4096, 4096};
    const Shape B = {"512x32768", 512,  32768};
    const size_t NE = static_cast<size_t>(A.R) * A.V;          // == B.R * B.V
    const double TOL = 1e-5;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("Logits in [-10, 10); probe 'logits x8' uses [-80, 80) (probabilities underflow).\n");
    std::printf("GB/s uses each variant's MINIMUM traffic: forward 4 B/elem, fwd+bwd 8, separate fwd+bwd 12.\n\n");

    // ---------------- Data ----------------
    std::vector<float> h_x(NE), h_big(NE);
    fill_logits(h_x, 1.0f);
    fill_logits(h_big, 8.0f);
    std::vector<int> labA(A.R), labB(B.R), labIgn(A.R);
    fill_labels(labA, A.V, false);
    fill_labels(labB, B.V, false);
    fill_labels(labIgn, A.V, true);

    std::vector<double> gradA(NE), gradB(NE);
    const double refA      = cpu_ce(h_x, labA, A.R, A.V, false, &gradA);
    const double refB      = cpu_ce(h_x, labB, B.R, B.V, false, &gradB);
    const double refBigA   = cpu_ce(h_big, labA, A.R, A.V, false, nullptr);
    const double refBigB   = cpu_ce(h_big, labB, B.R, B.V, false, nullptr);
    const double refSmooth = cpu_ce(h_x, labA, A.R, A.V, true, nullptr);
    const double refIgn    = cpu_ce(h_x, labIgn, A.R, A.V, false, nullptr);

    float *d_x, *d_big, *d_work, *d_p, *d_l, *d_g, *d_loss_rows, *d_lse, *d_out;
    int *d_labA, *d_labB, *d_labIgn;
    CUDA_CHECK(cudaMalloc(&d_x,    NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_big,  NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_work, NE * sizeof(float)));       // copy for in-place runs
    CUDA_CHECK(cudaMalloc(&d_p,    NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_l,    NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g,    NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_loss_rows, A.R * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lse,       A.R * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_labA,   A.R * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_labB,   B.R * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_labIgn, A.R * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   NE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_big, h_big.data(), NE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_labA,   labA.data(),   A.R * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_labB,   labB.data(),   B.R * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_labIgn, labIgn.data(), A.R * sizeof(int), cudaMemcpyHostToDevice));

    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, ce_bwd_k, BLOCK, 0));
    const int G_EW = std::max(1, numSMs * perSM);
    auto wg = [](int rows) { return (rows + WARPS - 1) / WARPS; };

    auto read_out = [&]() { float h = 0.0f; CUDA_CHECK(cudaMemcpy(&h, d_out, sizeof(float), cudaMemcpyDeviceToHost)); return h; };
    auto grad_err = [&](const float* d_grad, const std::vector<double>& ref, int rows) {
        std::vector<float> g(NE);
        CUDA_CHECK(cudaMemcpy(g.data(), d_grad, NE * sizeof(float), cudaMemcpyDeviceToHost));
        double worst = 0.0;
        for (size_t i = 0; i < NE; ++i) {
            const double e = std::fabs(g[i] - ref[i]) * rows;          // scale back to O(1)
            if (!(e <= worst)) worst = e;
        }
        return worst;
    };

    // Run context: logits, labels, rows, V. Every strategy writes the mean loss to d_out.
    struct Ctx { const float* x; const int* lab; int rows, V; };

    struct Strategy {
        const char* name;
        bool onA, onB, probe, grad, inplace;
        double bpe;                             // minimum bytes per element
        const double* refA_loss;                // reference mean loss for shape A
        std::function<void(const Ctx&, bool /*shapeB*/)> run;
    };
    std::vector<Strategy> strategies = {
        {"1. Unfused: softmax|log|gather|mean", true, true, true, false, false, 20.0, &refA,
            [&](const Ctx& c, bool) {
                softmax_rows_k<<<wg(c.rows), BLOCK>>>(c.x, d_p, c.rows, c.V);
                log_k<<<G_EW, BLOCK>>>(d_p, d_l, static_cast<size_t>(c.rows) * c.V);
                nll_gather_k<<<(c.rows + BLOCK - 1) / BLOCK, BLOCK>>>(d_l, c.lab, d_loss_rows, c.rows, c.V);
                mean_loss_k<false><<<1, BLOCK>>>(d_loss_rows, c.lab, d_out, c.rows); }},
        {"2. Fused forward + mean kernel", true, true, true, false, false, 4.0, &refA,
            [&](const Ctx& c, bool b) {
                if (b) ce_fwd_block<<<c.rows, BLOCK>>>(c.x, c.lab, d_loss_rows, d_lse, c.rows, c.V);
                else   ce_fwd_warp<false, false><<<wg(c.rows), BLOCK>>>(c.x, c.lab, d_loss_rows, d_lse, c.rows, c.V);
                mean_loss_k<false><<<1, BLOCK>>>(d_loss_rows, c.lab, d_out, c.rows); }},
        {"3. Fused forward, atomicAdd mean", true, true, true, false, false, 4.0, &refA,
            [&](const Ctx& c, bool) {
                CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(float)));
                ce_fwd_atomic<<<wg(c.rows), BLOCK>>>(c.x, c.lab, d_out, c.rows, c.V); }},
        {"4. Forward (saves lse) + backward", true, true, false, true, false, 12.0, &refA,
            [&](const Ctx& c, bool b) {
                if (b) ce_fwd_block<<<c.rows, BLOCK>>>(c.x, c.lab, d_loss_rows, d_lse, c.rows, c.V);
                else   ce_fwd_warp<false, false><<<wg(c.rows), BLOCK>>>(c.x, c.lab, d_loss_rows, d_lse, c.rows, c.V);
                mean_loss_k<false><<<1, BLOCK>>>(d_loss_rows, c.lab, d_out, c.rows);
                ce_bwd_k<<<G_EW, BLOCK>>>(c.x, c.lab, d_lse, d_g, c.rows, c.V); }},
        {"5. Fused forward + backward", true, true, false, true, false, 8.0, &refA,
            [&](const Ctx& c, bool b) {
                if (b) ce_fwd_bwd_block<<<c.rows, BLOCK>>>(c.x, c.lab, d_loss_rows, d_g, c.rows, c.V);
                else   ce_fwd_bwd_warp<<<wg(c.rows), BLOCK>>>(c.x, c.lab, d_loss_rows, d_g, c.rows, c.V);
                mean_loss_k<false><<<1, BLOCK>>>(d_loss_rows, c.lab, d_out, c.rows); }},
        {"6. Fused fwd + bwd, gradient IN PLACE", true, true, false, true, true, 8.0, &refA,
            [&](const Ctx& c, bool b) {
                float* xg = const_cast<float*>(c.x);                     // c.x is the work copy here
                if (b) ce_fwd_bwd_block<<<c.rows, BLOCK>>>(xg, c.lab, d_loss_rows, xg, c.rows, c.V);
                else   ce_fwd_bwd_warp<<<wg(c.rows), BLOCK>>>(xg, c.lab, d_loss_rows, xg, c.rows, c.V);
                mean_loss_k<false><<<1, BLOCK>>>(d_loss_rows, c.lab, d_out, c.rows); }},
        {"7. Label smoothing 0.1 (same pass)", true, false, false, false, false, 4.0, &refSmooth,
            [&](const Ctx& c, bool) {
                ce_fwd_warp<true, false><<<wg(c.rows), BLOCK>>>(c.x, c.lab, d_loss_rows, d_lse, c.rows, c.V);
                mean_loss_k<false><<<1, BLOCK>>>(d_loss_rows, c.lab, d_out, c.rows); }},
        {"8. ignore_index -100 (10% padding)", true, false, false, false, false, 4.0, &refIgn,
            [&](const Ctx& c, bool) {
                ce_fwd_warp<false, true><<<wg(c.rows), BLOCK>>>(c.x, d_labIgn, d_loss_rows, d_lse, c.rows, c.V);
                mean_loss_k<true><<<1, BLOCK>>>(d_loss_rows, d_labIgn, d_out, c.rows); }},
    };

    struct Row { const char* name; Cell a, b; std::string probe; };
    std::vector<Row> table;

    for (const Strategy& st : strategies) {
        Row row{st.name, {}, {}, "-"};
        auto measure = [&](Cell& cell, const Shape& s, bool isB) {
            const int*  lab  = isB ? d_labB : d_labA;
            const double ref = isB ? refB : *st.refA_loss;
            const std::vector<double>& gref = isB ? gradB : gradA;
            const float* src = d_x;
            if (st.inplace) { CUDA_CHECK(cudaMemcpy(d_work, d_x, NE * sizeof(float), cudaMemcpyDeviceToDevice)); src = d_work; }
            const Ctx c{src, lab, s.R, s.V};
            CUDA_CHECK(cudaMemset(d_out, 0xFF, sizeof(float)));
            CUDA_CHECK(cudaMemset(d_g, 0xFF, NE * sizeof(float)));
            st.run(c, isB); CUDA_KERNEL_CHECK();
            const float loss = read_out();
            cell.used = true;
            cell.err  = std::fabs(loss - ref) / std::fabs(ref);
            if (st.grad) cell.err = std::max(cell.err, grad_err(st.inplace ? d_work : d_g, gref, s.R));
            cell.ok = std::isfinite(cell.err) && cell.err <= TOL;
            // determinism (forward value on fresh inputs)
            for (int k = 0; k < 3 && !st.inplace; ++k) {
                st.run(c, isB);
                const float again = read_out();
                cell.same = cell.same && std::memcmp(&again, &loss, sizeof(float)) == 0;
            }
            cell.ms    = benchmark([&]() { st.run(c, isB); });   // in place: keeps overwriting the work copy
            cell.bytes = st.bpe * NE;

            if (st.probe) {                                       // logits x8: probabilities underflow
                const Ctx cb{d_big, lab, s.R, s.V};
                st.run(cb, isB); CUDA_KERNEL_CHECK();
                const float pl = read_out();
                const double rb = isB ? refBigB : refBigA;
                const double e  = std::fabs(pl - rb) / std::fabs(rb);
                if (!isB || row.probe == "-")
                    row.probe = std::isinf(pl) ? "inf" : (std::isnan(pl) ? "NaN" : (e <= 1e-4 ? "OK" : "wrong"));
            }
        };
        if (st.onA) measure(row.a, A, false);
        if (st.onB) measure(row.b, B, true);
        table.push_back(row);
    }

    // ---------------- 9. FP16 logits ----------------
    {
        std::vector<__half> hx(NE);
        std::vector<float> back(NE);
        for (size_t i = 0; i < NE; ++i) { hx[i] = __float2half(h_x[i]); back[i] = __half2float(hx[i]); }
        const double refH = cpu_ce(back, labA, A.R, A.V, false, nullptr);
        __half* dhx = nullptr;
        CUDA_CHECK(cudaMalloc(&dhx, NE * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(dhx, hx.data(), NE * sizeof(__half), cudaMemcpyHostToDevice));
        auto run = [&]() {
            ce_fwd_warp_half<<<wg(A.R), BLOCK>>>(dhx, d_labA, d_loss_rows, A.R, A.V);
            mean_loss_k<false><<<1, BLOCK>>>(d_loss_rows, d_labA, d_out, A.R);
        };
        CUDA_CHECK(cudaMemset(d_out, 0xFF, sizeof(float)));
        run(); CUDA_KERNEL_CHECK();
        Row row{"9. FP16 logits, FP32 math (forward)", {}, {}, "-"};
        row.a.used = true;
        row.a.err  = std::fabs(read_out() - refH) / std::fabs(refH);
        row.a.ok   = row.a.err <= TOL;
        row.a.ms   = benchmark(run);
        row.a.bytes = 2.0 * NE;
        table.push_back(row);
        CUDA_CHECK(cudaFree(dhx));
    }

    // ---------------- Results table ----------------
    std::printf("%-40s | %-36s | %-36s | %s\n", "Strategy", A.name, B.name, "logits x8");
    std::printf("%-40s | %9s %8s %9s %6s | %9s %8s %9s %6s |\n", "", "ms", "GB/s", "rel err", "same",
                "ms", "GB/s", "rel err", "same");
    std::printf("%s\n", std::string(134, '-').c_str());
    bool all_ok = true;
    auto cell = [&](const Cell& c) {
        if (!c.used) { std::printf(" %9s %8s %9s %6s |", "-", "-", "-", "-"); return; }
        std::printf(" %9.4f %8.1f %6.0e%s %6s |", c.ms, c.bytes / (c.ms * 1e-3) / 1e9, c.err,
                    c.ok ? "  " : " !", c.same ? "yes" : "NO");
    };
    for (const Row& r : table) {
        std::printf("%-40s |", r.name);
        cell(r.a); cell(r.b);
        std::printf(" %s\n", r.probe.c_str());
        if (r.a.used) all_ok = all_ok && r.a.ok;
        if (r.b.used) all_ok = all_ok && r.b.ok;
    }
    std::printf("\nrel err = |loss - ref| / ref, and for gradient variants max |grad - ref| * rows. '!' = above %.0e.\n", TOL);
    std::printf("Reference mean loss: A %.6f, B %.6f\n", refA, refB);
    std::printf("%s\n", all_ok ? "All strategies correct on normal logits." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_big)); CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_p)); CUDA_CHECK(cudaFree(d_l)); CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_loss_rows)); CUDA_CHECK(cudaFree(d_lse)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_labA)); CUDA_CHECK(cudaFree(d_labB)); CUDA_CHECK(cudaFree(d_labIgn));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — CROSS-ENTROPY
// ============================================================================
//
//  #  | Strategy                  | How it works                               | B/elem | Safe | Determ. | Extra memory   | Use when
//  ---+---------------------------+--------------------------------------------+--------+------+---------+----------------+-----------------------------
//  1  | softmax|log|gather|mean   | log of probabilities, 4 kernels            | ~20    | NO   | yes     | 2 x rows x V   | never
//  2  | fused forward + mean      | online lse + target gather, 1 read         | 4      | yes  | yes     | 4 B per row    | DEFAULT forward (eval)
//  3  | fused forward, atomic     | atomicAdd(loss / rows) per row             | 4      | yes  | NO      | none           | 1 launch, bits don't matter
//  4  | forward + separate bwd    | saved lse, element-wise gradient           | 12     | yes  | yes     | rows x V grad  | framework fwd/bwd split
//  5  | fused fwd + bwd           | (m, d) then gradient in the same kernel    | 8      | yes  | yes     | rows x V grad  | training step
//  6  | fused fwd + bwd, in place | gradient overwrites the logits             | 8      | yes  | yes     | NONE           | LLM training (huge vocab)
//  7  | label smoothing           | + sum(x) in the same pass                  | 4      | yes  | yes     | 4 B per row    | regularized classifiers
//  8  | ignore_index              | skip padding rows, mean over valid count   | 4      | yes  | yes     | 4 B per row    | padded batches
//  9  | FP16 logits               | half loads, FP32 online lse                | 2      | yes  | yes     | 4 B per row    | mixed precision
//
//  THE LESSONS (what Cross-Entropy adds — the end of the Reduction pattern):
//    1. Compute in log space: loss = lse - x[target]. Never log(softmax).
//    2. The forward is ONE online pass (Softmax file) + one gathered load.
//    3. Fuse forward and backward: the gradient reuses (m, d); in place it
//       costs no extra memory — the biggest memory win in LLM training.
//    4. Extra statistics (sum for smoothing, count for ignore_index) ride
//       along in the same pass for free.
//    5. The final mean is a tiny second reduction: do it in fixed order if
//       you want reproducible losses.
// ============================================================================
