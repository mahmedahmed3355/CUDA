// ============================================================================
//  ROW SOFTMAX (ATTENTION SCORES) — OPTIMIZATION STRATEGIES
// ============================================================================
//  P[r][c] = exp(x[r][c] - max_r) / sum_c exp(x[r][c] - max_r)
//  32,768 rows x 1,024 columns (fp32) — e.g. 32 heads x 1,024 queries of
//  attention scores. Softmax is memory-bound: the ideal is one read and one
//  write of the matrix. Subtracting the row max keeps exp() from overflowing.
//  The "online softmax" trick computes max and sum in ONE pass:
//      m' = max(m, x);  d' = d * exp(m - m') + exp(x - m')
//  and two partial (m, d) pairs merge the same way — the core of FlashAttention.
//  Attention also needs scale (1/sqrt(d)) and a causal mask (col > row -> -inf):
//  strategies 5 and 6 compare doing those separately vs fused.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo tc_softmax_optimized.cu -o tc_softmax
//  Run:     ./tc_softmax
//
//  Strategy list:
//   BASIC
//     1. Thread per row, 3 passes (max, sum, normalize): uncoalesced
//     2. Block per row, 3 passes with block reductions (3 reads + 1 write)
//   ADVANCED
//     3. Block per row, ONLINE softmax: max and sum in one pass (2 reads + 1 write)
//     4. Warp per row, row kept in registers: 1 read + 1 write, shuffle reductions only
//     5. Separate scale + causal-mask kernel, then strategy 4
//   COMBINED
//     6. Fused scale + causal mask + warp-register softmax (1 read + 1 write total)
// ============================================================================

#include <cuda_runtime.h>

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

constexpr int ROWS = 32768, COLS = 1024;
constexpr size_t NE = static_cast<size_t>(ROWS) * COLS;
constexpr float SCALE = 0.125f;                    // 1 / sqrt(64)


// ============================================================
// STRATEGY 1: THREAD PER ROW
// ============================================================
// Definition : each thread walks its own row three times.
// Disadvantages: neighbouring threads read addresses 4 KB apart: every load is
//              its own transaction; 3 reads of the matrix.

__global__ void s_thread_row(const float* __restrict__ X, float* __restrict__ P)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= ROWS) return;
    const float* x = X + static_cast<size_t>(r) * COLS;
    float m = -INFINITY, d = 0.f;
    for (int c = 0; c < COLS; ++c) m = fmaxf(m, x[c]);
    for (int c = 0; c < COLS; ++c) d += __expf(x[c] - m);
    const float inv = 1.0f / d;
    for (int c = 0; c < COLS; ++c) P[static_cast<size_t>(r) * COLS + c] = __expf(x[c] - m) * inv;
}


// ============================================================
// BLOCK REDUCTION HELPERS
// ============================================================

__device__ __forceinline__ float warp_max(float v) { for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
__device__ __forceinline__ float warp_sum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }

template <bool IS_MAX>
__device__ float block_reduce(float v, float* sh)
{
    const int lane = threadIdx.x % 32, w = threadIdx.x / 32, nw = blockDim.x / 32;
    v = IS_MAX ? warp_max(v) : warp_sum(v);
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = lane < nw ? sh[lane] : (IS_MAX ? -INFINITY : 0.f);
    t = IS_MAX ? warp_max(t) : warp_sum(t);
    __syncthreads();                                   // sh reused by the next reduction
    return t;
}

// online (m, d) pair merge
__device__ __forceinline__ void md_merge(float& m, float& d, float m2, float d2)
{
    const float mn = fmaxf(m, m2);
    if (mn == -INFINITY) return;                        // both empty
    d = d * __expf(m - mn) + d2 * __expf(m2 - mn);
    m = mn;
}


// ============================================================
// STRATEGY 2: BLOCK PER ROW, 3 PASSES
// ============================================================
// Definition : 256 threads stride over the row (coalesced); block max, then
//              block sum of exp, then normalize. Reads the row 3 times
//              (the second and third usually hit L2/L1, but still cost).

__global__ void __launch_bounds__(256) s_block_3pass(const float* __restrict__ X, float* __restrict__ P)
{
    __shared__ float sh[32];
    const float* x = X + static_cast<size_t>(blockIdx.x) * COLS;
    float m = -INFINITY;
    for (int c = threadIdx.x; c < COLS; c += blockDim.x) m = fmaxf(m, x[c]);
    m = block_reduce<true>(m, sh);
    float d = 0.f;
    for (int c = threadIdx.x; c < COLS; c += blockDim.x) d += __expf(x[c] - m);
    d = block_reduce<false>(d, sh);
    const float inv = 1.0f / d;
    for (int c = threadIdx.x; c < COLS; c += blockDim.x) P[static_cast<size_t>(blockIdx.x) * COLS + c] = __expf(x[c] - m) * inv;
}


// ============================================================
// STRATEGY 3: BLOCK PER ROW, ONLINE SOFTMAX
// ============================================================
// Definition : each thread keeps a running (m, d); warps merge pairs with
//              shuffles, warps merge through shared memory. Then one
//              normalize pass. 2 reads instead of 3.
// Use when   : rows too long for registers (e.g. 32K+ columns).

__global__ void __launch_bounds__(256) s_block_online(const float* __restrict__ X, float* __restrict__ P)
{
    __shared__ float sm[32], sd[32];
    const float* x = X + static_cast<size_t>(blockIdx.x) * COLS;
    float m = -INFINITY, d = 0.f;
    for (int c = threadIdx.x; c < COLS; c += blockDim.x) md_merge(m, d, x[c], 1.0f);
    for (int o = 16; o > 0; o >>= 1) md_merge(m, d, __shfl_xor_sync(0xffffffffu, m, o), __shfl_xor_sync(0xffffffffu, d, o));
    const int lane = threadIdx.x % 32, w = threadIdx.x / 32;
    if (lane == 0) { sm[w] = m; sd[w] = d; }
    __syncthreads();
    m = lane < static_cast<int>(blockDim.x / 32) ? sm[lane] : -INFINITY;
    d = lane < static_cast<int>(blockDim.x / 32) ? sd[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) md_merge(m, d, __shfl_xor_sync(0xffffffffu, m, o), __shfl_xor_sync(0xffffffffu, d, o));
    const float inv = 1.0f / d;
    for (int c = threadIdx.x; c < COLS; c += blockDim.x) P[static_cast<size_t>(blockIdx.x) * COLS + c] = __expf(x[c] - m) * inv;
}


// ============================================================
// STRATEGIES 4 + 6: WARP PER ROW, ROW IN REGISTERS
// ============================================================
// Definition : 1,024 columns / 32 lanes = 32 floats per lane, loaded as 8
//              float4 (lane * 4 + i * 128: coalesced). Max and sum are warp
//              shuffles; no shared memory, no __syncthreads, one read, one write.
// FUSED (6)  : x * scale and the causal mask (column > row % COLS -> -inf)
//              are applied while the values sit in registers. Column 0 is
//              never masked, so the max is finite and exp(-inf - m) = 0.
// Disadvantages: needs COLS known at compile time and small enough for registers.

template <bool FUSED>
__global__ void __launch_bounds__(256) s_warp_regs(const float* __restrict__ X, float* __restrict__ P)
{
    constexpr int V = COLS / 128;                        // float4 per lane
    const int lane = threadIdx.x % 32;
    const int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (r >= ROWS) return;
    const float4* x4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(r) * COLS);
    const int qpos = r % COLS;                           // query position for the causal mask
    float v[V][4];
    float m = -INFINITY;
    #pragma unroll
    for (int i = 0; i < V; ++i) {
        const float4 t = x4[lane + i * 32];
        v[i][0] = t.x; v[i][1] = t.y; v[i][2] = t.z; v[i][3] = t.w;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (FUSED) {
                const int c = (lane + i * 32) * 4 + q;
                v[i][q] = c > qpos ? -INFINITY : v[i][q] * SCALE;
            }
            m = fmaxf(m, v[i][q]);
        }
    }
    m = warp_max(m);
    float d = 0.f;
    #pragma unroll
    for (int i = 0; i < V; ++i)
        #pragma unroll
        for (int q = 0; q < 4; ++q) { v[i][q] = __expf(v[i][q] - m); d += v[i][q]; }
    const float inv = 1.0f / warp_sum(d);
    float4* p4 = reinterpret_cast<float4*>(P + static_cast<size_t>(r) * COLS);
    #pragma unroll
    for (int i = 0; i < V; ++i) p4[lane + i * 32] = make_float4(v[i][0] * inv, v[i][1] * inv, v[i][2] * inv, v[i][3] * inv);
}

// Strategy 5: separate pre-pass (one extra read + write of the matrix)
__global__ void k_scale_mask(const float* __restrict__ X, float* __restrict__ Y)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= NE) return;
    const int r = static_cast<int>(i / COLS), c = static_cast<int>(i % COLS);
    Y[i] = c > r % COLS ? -INFINITY : X[i] * SCALE;
}


// ============================================================
// HOST
// ============================================================

template <typename Launcher>
static float benchmark(Launcher launch)
{
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
    launch(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < 20; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop)); CUDA_CHECK(cudaEventSynchronize(stop)); CUDA_CHECK(cudaGetLastError());
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    return ms / 20;
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s (sm_%d%d). Softmax over %d rows x %d columns (fp32).\n\n", prop.name, prop.major, prop.minor, ROWS, COLS);
    std::vector<float> hX(NE);
    uint32_t s = 77u;
    for (auto& x : hX) { s = s * 1664525u + 1013904223u; x = static_cast<float>((s >> 8) / 16777216.0 * 16.0 - 8.0); }
    float *d_X, *d_T, *d_P;
    CUDA_CHECK(cudaMalloc(&d_X, NE * 4)); CUDA_CHECK(cudaMalloc(&d_T, NE * 4)); CUDA_CHECK(cudaMalloc(&d_P, NE * 4));
    CUDA_CHECK(cudaMemcpy(d_X, hX.data(), NE * 4, cudaMemcpyHostToDevice));
    const int wpb = 8;                                   // warps per block for warp-per-row kernels
    struct S { const char* name; bool masked; std::function<void()> run; };
    const std::vector<S> st = {
        {"1. Thread per row, 3 passes",            false, [&]() { s_thread_row<<<ROWS / 256, 256>>>(d_X, d_P); }},
        {"2. Block per row, 3 passes",             false, [&]() { s_block_3pass<<<ROWS, 256>>>(d_X, d_P); }},
        {"3. Block per row, online (2 passes)",    false, [&]() { s_block_online<<<ROWS, 256>>>(d_X, d_P); }},
        {"4. Warp per row, registers (1 pass)",    false, [&]() { s_warp_regs<false><<<ROWS / wpb, wpb * 32>>>(d_X, d_P); }},
        {"5. Scale+mask kernel, then strategy 4",  true,  [&]() { k_scale_mask<<<static_cast<int>(NE / 256), 256>>>(d_X, d_T);
                                                                  s_warp_regs<false><<<ROWS / wpb, wpb * 32>>>(d_T, d_P); }},
        {"6. FUSED scale + causal mask + softmax", true,  [&]() { s_warp_regs<true><<<ROWS / wpb, wpb * 32>>>(d_X, d_P); }},
    };
    // CPU references (double) on sampled rows, for plain and scaled + masked softmax
    std::vector<int> rows;
    for (int i = 0; i < 512; ++i) rows.push_back((i * 2654435761u) % ROWS);
    auto cpu_row = [&](int r, bool masked, std::vector<double>& out) {
        out.assign(COLS, 0.0);
        double m = -INFINITY, d = 0;
        for (int c = 0; c < COLS; ++c) {
            const double x = masked ? (c > r % COLS ? -INFINITY : hX[static_cast<size_t>(r) * COLS + c] * static_cast<double>(SCALE)) : hX[static_cast<size_t>(r) * COLS + c];
            out[c] = x; m = std::max(m, x);
        }
        for (int c = 0; c < COLS; ++c) { out[c] = std::exp(out[c] - m); d += out[c]; }
        for (int c = 0; c < COLS; ++c) out[c] /= d;
    };
    bool all_ok = true;
    std::vector<float> got(NE);
    std::vector<double> ref;
    std::printf("  %-42s %10s %10s %12s %6s\n", "Strategy", "ms", "GB/s*", "max abs err", "ok");
    std::printf("  %s\n", std::string(86, '-').c_str());
    for (const S& x : st) {
        CUDA_CHECK(cudaMemset(d_P, 0, NE * 4));
        x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_P, NE * 4, cudaMemcpyDeviceToHost));
        double err = 0;
        for (int r : rows) {
            cpu_row(r, x.masked, ref);
            for (int c = 0; c < COLS; ++c) err = std::max(err, std::fabs(got[static_cast<size_t>(r) * COLS + c] - ref[c]));
        }
        const bool ok = err < 1e-5;
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        std::printf("  %-42s %10.3f %10.1f %12.2e %6s\n", x.name, ms, 2.0 * NE * 4 / (ms * 1e-3) / 1e9, err, ok ? "yes" : "NO");
    }
    std::printf("  * effective bandwidth counting the ideal 1 read + 1 write\n\n6. Fused scale + mask verified. %s\n",
                all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_T)); CUDA_CHECK(cudaFree(d_P));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SOFTMAX
// ============================================================================
//
//  #  | Strategy                        | Reads of X | Sync           | Use when
//  ---+---------------------------------+------------+----------------+-----------------------------------
//  1  | thread per row                  | 3 (uncoal.)| none           | never
//  2  | block per row, 3 passes         | 3          | 2 block reduce | simple baseline
//  3  | block per row, online           | 2          | 1 merge        | long rows (> ~4K cols)
//  4  | warp per row, registers         | 1          | shuffles only  | DEFAULT rows <= ~4K cols
//  5  | separate scale/mask + 4         | 2 (+1 write)| -             | what an unfused framework does
//  6  | fused scale + mask + 4          | 1          | shuffles only  | DEFAULT for attention (or FlashAttention)
//
//  THE LESSONS:
//    1. Softmax is memory-bound: count reads and writes of the matrix.
//    2. Online softmax merges (max, sum) pairs in one pass — the key to FlashAttention.
//    3. Keep short rows in registers; fuse scale and masking into the same pass.
// ============================================================================
