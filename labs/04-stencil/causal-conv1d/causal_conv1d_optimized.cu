// ============================================================================
//  CAUSAL DEPTHWISE CONV1D (MAMBA) — OPTIMIZATION STRATEGIES
// ============================================================================
//  In Mamba / Mamba-2 / many hybrid LLMs, every channel d runs a short
//  CAUSAL filter over time before the selective scan:
//      y[b,d,t] = SiLU( bias[d] + sum_{k=0..3} w[d][k] * x[b,d,t-3+k] )      (x[t<0] = 0)
//  Width W = 4, "depthwise" (each channel has its own 4 weights, no mixing).
//  It is a 1D stencil with a ONE-SIDED halo of 3 (the past only) and a
//  fused activation. Two very different regimes:
//    PREFILL: the whole prompt [B, D, L] at once -> bandwidth-bound (8 B/elt).
//    DECODE : one new token per step; the last 3 inputs are kept in a
//             conv_state [B, D, 3] -> a tiny, latency-bound kernel.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo causal_conv1d_optimized.cu -o cconv
//  Run:     ./cconv
//
//  Strategy list (layout [B, D, L] = Mamba's channel-first default unless noted):
//   BASIC
//     1. CPU reference
//     2. Naive: thread per output, conv kernel + a SEPARATE SiLU kernel (2 launches)
//     3. Fused SiLU epilogue, thread per output, weights in registers
//   ADVANCED
//     4. Coarsened + vectorized: 8 outputs per thread, float4 loads (3 loads / 8 outputs)
//     5. Warp-shuffle halo: the 3 previous inputs come from the previous lane's registers
//     6. Channel-last layout [B, L, D]: float4 across 4 channels, sliding window over time
//     7. Decode step: conv_state update + one output per channel (latency-bound)
//     8. Chunked prefill with carried state (streaming long prompts chunk by chunk)
//   COMBINED
//     9. FP16 storage (strategy 4 with half in / half out): 4 B/element
//    10. Bandwidth table: GB/s and % of DRAM peak for every prefill strategy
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

constexpr int KW = 4;                           // kernel width
constexpr int BLOCK = 256;
constexpr unsigned FULL_MASK = 0xffffffffu;

__host__ __device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }

// One output from the window (x[t-3], x[t-2], x[t-1], x[t]).
__host__ __device__ __forceinline__ float conv4(const float* w, float bias, float a, float b, float c, float d)
{
    return bias + w[0] * a + w[1] * b + w[2] * c + w[3] * d;
}


// ============================================================
// 2. NAIVE: CONV KERNEL + SEPARATE SiLU KERNEL
// ============================================================
// Definition: thread per output computes the 4-tap sum into y; a second
//   kernel applies SiLU in place.
// Idea: "one op per kernel", as a framework would launch them.
// What it does: 4 x loads + 4 weight loads + bias per output; then SiLU
//   re-reads and re-writes y.
// Advantages: modular. Disadvantages: the activation costs an extra full
//   read + write of the tensor (8 more bytes per element) and a launch.

__global__ void conv_naive(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
                           float* __restrict__ y, int D, int L, size_t total)
{
    const size_t g = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (g >= total) return;
    const int t = static_cast<int>(g % L);
    const int d = static_cast<int>((g / L) % D);
    float acc = bias[d];
    #pragma unroll
    for (int k = 0; k < KW; ++k) {
        const int tt = t - (KW - 1) + k;
        acc += w[d * KW + k] * (tt >= 0 ? x[g - (KW - 1) + k] : 0.0f);
    }
    y[g] = acc;
}

__global__ void silu_inplace(float* __restrict__ y, size_t total)
{
    const size_t g = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (g < total) y[g] = silu(y[g]);
}


// ============================================================
// 3. FUSED SiLU EPILOGUE
// ============================================================
// Definition: the activation is applied in registers before the store.
// Idea: EPILOGUE FUSION — never write a pre-activation tensor to DRAM.
// What it does: thread per output, weights loaded once into registers.
// Advantages: removes a kernel and 8 B/element. Disadvantages: still 4 load
//   instructions per output (caches catch the reuse).

__global__ void conv_fused(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
                           float* __restrict__ y, int D, int L, size_t total)
{
    const size_t g = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (g >= total) return;
    const int t = static_cast<int>(g % L);
    const int d = static_cast<int>((g / L) % D);
    const float wr[KW] = {w[d * KW], w[d * KW + 1], w[d * KW + 2], w[d * KW + 3]};
    const float a = t >= 3 ? x[g - 3] : 0.0f, b = t >= 2 ? x[g - 2] : 0.0f, c = t >= 1 ? x[g - 1] : 0.0f;
    y[g] = silu(conv4(wr, bias[d], a, b, c, x[g]));
}


// ============================================================
// 4 / 9. COARSENED + VECTORIZED (float or half storage)
// ============================================================
// Definition: thread computes 8 consecutive outputs of one row: loads its
//   8 inputs (2 x float4) and the float4 just before them (only the last 3
//   values are needed: the causal halo), 11 values in registers.
// Idea: 3 vector loads + 2 vector stores per 8 outputs; the weights and bias
//   are loaded once per 8 outputs.
// What it does: row = g / (L/8), t0 = 8 (g % (L/8)); outputs t0 .. t0+7.
// Half (9): 8 halves = one 16-byte load; previous 8 halves loaded likewise;
//   math in FP32; 4 B/element instead of 8.
// Advantages: close to DRAM bandwidth. Disadvantages: L % 8 == 0; the halo
//   float4 is a 4th load that is 3/4 redundant (strategy 5 removes it).

__global__ void conv_vec(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
                         float* __restrict__ y, int D, int L, size_t groups)
{
    const size_t g = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (g >= groups) return;
    const int per = L / 8;
    const size_t row = g / per;
    const int t0 = static_cast<int>(g % per) * 8;
    const int d = static_cast<int>(row % D);
    const float4* x4 = reinterpret_cast<const float4*>(x + row * L);
    const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 p = t0 > 0 ? x4[t0 / 4 - 1] : zero;
    const float4 c0 = x4[t0 / 4], c1 = x4[t0 / 4 + 1];
    const float win[11] = {p.y, p.z, p.w, c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    const float wr[KW] = {w[d * KW], w[d * KW + 1], w[d * KW + 2], w[d * KW + 3]};
    const float bb = bias[d];
    float o[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) o[q] = silu(conv4(wr, bb, win[q], win[q + 1], win[q + 2], win[q + 3]));
    float4* y4 = reinterpret_cast<float4*>(y + row * L);
    y4[t0 / 4] = make_float4(o[0], o[1], o[2], o[3]);
    y4[t0 / 4 + 1] = make_float4(o[4], o[5], o[6], o[7]);
}

__global__ void conv_vec_half(const __half* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
                              __half* __restrict__ y, int D, int L, size_t groups)
{
    const size_t g = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (g >= groups) return;
    const int per = L / 8;
    const size_t row = g / per;
    const int t0 = static_cast<int>(g % per) * 8;
    const int d = static_cast<int>(row % D);
    const uint4* x16 = reinterpret_cast<const uint4*>(x + row * L);  // 8 halves per uint4
    const uint4 cur = x16[t0 / 8];
    const uint4 prv = t0 > 0 ? x16[t0 / 8 - 1] : make_uint4(0u, 0u, 0u, 0u);
    const __half* ch = reinterpret_cast<const __half*>(&cur);
    const __half* ph = reinterpret_cast<const __half*>(&prv);
    float win[11];
    win[0] = __half2float(ph[5]); win[1] = __half2float(ph[6]); win[2] = __half2float(ph[7]);
    #pragma unroll
    for (int q = 0; q < 8; ++q) win[3 + q] = __half2float(ch[q]);
    const float wr[KW] = {w[d * KW], w[d * KW + 1], w[d * KW + 2], w[d * KW + 3]};
    const float bb = bias[d];
    uint4 out;
    __half* oh = reinterpret_cast<__half*>(&out);
    #pragma unroll
    for (int q = 0; q < 8; ++q) oh[q] = __float2half(silu(conv4(wr, bb, win[q], win[q + 1], win[q + 2], win[q + 3])));
    reinterpret_cast<uint4*>(y + row * L)[t0 / 8] = out;
}


// ============================================================
// 5. WARP-SHUFFLE HALO
// ============================================================
// Definition: a warp owns 256 consecutive time steps of one row; lane i
//   holds steps 8i .. 8i+7 in registers. Its 3 causal-halo values are the
//   LAST 3 values of lane i-1 -> three __shfl_up_sync. Lane 0 loads its halo
//   from global memory (the 3 values before the warp's segment).
// Idea: every input is loaded exactly once (plus 1 float4 per warp).
// What it does: rows x (L / 256) warps; 2 float4 loads + 3 shuffles + 2 float4 stores per lane.
// Advantages: no redundant halo loads, no shared memory, no barriers.
//   (Mamba's causal_conv1d kernel does the same exchange through shared memory.)
// Disadvantages: L % 256 == 0 here.

__global__ void conv_shuffle(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
                             float* __restrict__ y, int D, int L, size_t warps_total)
{
    const size_t gw = (static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    if (gw >= warps_total) return;                                // warp-uniform
    const int per = L / 256;
    const size_t row = gw / per;
    const int seg = static_cast<int>(gw % per) * 256;
    const int t0 = seg + lane * 8;
    const int d = static_cast<int>(row % D);
    const float4* x4 = reinterpret_cast<const float4*>(x + row * L);
    const float4 c0 = x4[t0 / 4], c1 = x4[t0 / 4 + 1];
    float h0 = __shfl_up_sync(FULL_MASK, c1.y, 1);
    float h1 = __shfl_up_sync(FULL_MASK, c1.z, 1);
    float h2 = __shfl_up_sync(FULL_MASK, c1.w, 1);
    if (lane == 0) {
        const float4 p = seg > 0 ? x4[seg / 4 - 1] : make_float4(0.f, 0.f, 0.f, 0.f);
        h0 = p.y; h1 = p.z; h2 = p.w;
    }
    const float win[11] = {h0, h1, h2, c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    const float wr[KW] = {w[d * KW], w[d * KW + 1], w[d * KW + 2], w[d * KW + 3]};
    const float bb = bias[d];
    float o[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) o[q] = silu(conv4(wr, bb, win[q], win[q + 1], win[q + 2], win[q + 3]));
    float4* y4 = reinterpret_cast<float4*>(y + row * L);
    y4[t0 / 4] = make_float4(o[0], o[1], o[2], o[3]);
    y4[t0 / 4 + 1] = make_float4(o[4], o[5], o[6], o[7]);
}


// ============================================================
// 6. CHANNEL-LAST LAYOUT [B, L, D]
// ============================================================
// Definition: x_cl[b][t][d]; a thread owns 4 adjacent channels (one float4)
//   and a chunk of TC = 64 time steps, keeping the last 3 inputs of its 4
//   channels in registers (a sliding window over time, like file 4's rows).
// Idea: consecutive threads = consecutive channels -> every load/store is a
//   coalesced float4 across channels; each input is loaded once per chunk
//   (+3 halo steps per 64).
// What it does: (b, t-chunk, channel-group) threads; per step: 1 float4 load,
//   16 FMAs (4 channels x 4 taps), 4 SiLU, 1 float4 store.
// Advantages: the natural layout when the conv follows a [B, L, D] linear
//   projection (no transpose needed). Disadvantages: needs D % 4 == 0; the
//   per-channel weights live in 16 registers.

constexpr int TC = 64;

__global__ void conv_channel_last(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
                                  float* __restrict__ y, int B, int D, int L)
{
    const int D4 = D / 4;
    const size_t g = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    const size_t total = static_cast<size_t>(B) * (L / TC) * D4;
    if (g >= total) return;
    const int dg = static_cast<int>(g % D4);
    const int tc = static_cast<int>((g / D4) % (L / TC));
    const int b = static_cast<int>(g / (static_cast<size_t>(D4) * (L / TC)));
    const int d0 = dg * 4, t0 = tc * TC;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* y4 = reinterpret_cast<float4*>(y);
    auto at = [&](int t) { return (static_cast<size_t>(b) * L + t) * D4 + dg; };
    float wr[4][KW], bb[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) { bb[c] = bias[d0 + c]; for (int k = 0; k < KW; ++k) wr[c][k] = w[(d0 + c) * KW + k]; }
    const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 h1 = t0 >= 3 ? x4[at(t0 - 3)] : zero;
    float4 h2 = t0 >= 2 ? x4[at(t0 - 2)] : zero;
    float4 h3 = t0 >= 1 ? x4[at(t0 - 1)] : zero;
    for (int t = t0; t < t0 + TC; ++t) {
        const float4 cur = x4[at(t)];
        float4 o;
        o.x = silu(conv4(wr[0], bb[0], h1.x, h2.x, h3.x, cur.x));
        o.y = silu(conv4(wr[1], bb[1], h1.y, h2.y, h3.y, cur.y));
        o.z = silu(conv4(wr[2], bb[2], h1.z, h2.z, h3.z, cur.z));
        o.w = silu(conv4(wr[3], bb[3], h1.w, h2.w, h3.w, cur.w));
        y4[at(t)] = o;
        h1 = h2; h2 = h3; h3 = cur;
    }
}


// ============================================================
// 7. DECODE STEP (one token, conv_state)
// ============================================================
// Definition: state[b][d][0..2] = the last 3 inputs; a new token x_t[b][d]
//   arrives: y = SiLU(bias + w0 s0 + w1 s1 + w2 s2 + w3 x_t); state <- (s1, s2, x_t).
// Idea: during generation the sequence grows by ONE step per call: keep the
//   causal halo as STATE instead of recomputing anything.
// What it does: thread per (b, d); reads 3 + 1 values, writes 1 + 3.
// Advantages: O(B*D) work per token. Disadvantages: tiny kernel -> latency /
//   launch bound (in real engines it is fused with neighbors or captured in a CUDA graph).

__global__ void conv_decode(const float* __restrict__ xt, float* __restrict__ state, const float* __restrict__ w,
                            const float* __restrict__ bias, float* __restrict__ yt, int D, int BD)
{
    const int g = blockIdx.x * BLOCK + threadIdx.x;
    if (g >= BD) return;
    const int d = g % D;
    float* s = state + static_cast<size_t>(g) * 3;
    const float s0 = s[0], s1 = s[1], s2 = s[2], v = xt[g];
    const float wr[KW] = {w[d * KW], w[d * KW + 1], w[d * KW + 2], w[d * KW + 3]};
    yt[g] = silu(conv4(wr, bias[d], s0, s1, s2, v));
    s[0] = s1; s[1] = s2; s[2] = v;
}


// ============================================================
// 8. CHUNKED PREFILL WITH CARRIED STATE
// ============================================================
// Definition: process [cs, cs + CH) of every row per launch; the values
//   before cs come from state_in (the last 3 inputs of the previous chunk);
//   the thread holding the chunk's last outputs writes state_out.
// Idea: long prompts processed in pieces (memory limits, overlap with other
//   work, streaming input) give exactly the same result as one pass.
// What it does: strategy 4's thread layout over the chunk; halo from state
//   at the chunk start. state_in / state_out are separate buffers (ping-pong).
// Advantages: bounded memory per step, exact. Disadvantages: one launch per chunk.

__global__ void conv_chunk(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
                           float* __restrict__ y, const float* __restrict__ state_in, float* __restrict__ state_out,
                           int D, int L, int cs, int CH, size_t groups)
{
    const size_t g = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (g >= groups) return;
    const int per = CH / 8;
    const size_t row = g / per;
    const int t0 = cs + static_cast<int>(g % per) * 8;
    const int d = static_cast<int>(row % D);
    const float4* x4 = reinterpret_cast<const float4*>(x + row * L);
    const float4 c0 = x4[t0 / 4], c1 = x4[t0 / 4 + 1];
    float h0, h1, h2;
    if (t0 == cs) { h0 = state_in[row * 3]; h1 = state_in[row * 3 + 1]; h2 = state_in[row * 3 + 2]; }
    else { const float4 p = x4[t0 / 4 - 1]; h0 = p.y; h1 = p.z; h2 = p.w; }
    const float win[11] = {h0, h1, h2, c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    const float wr[KW] = {w[d * KW], w[d * KW + 1], w[d * KW + 2], w[d * KW + 3]};
    const float bb = bias[d];
    float o[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) o[q] = silu(conv4(wr, bb, win[q], win[q + 1], win[q + 2], win[q + 3]));
    float4* y4 = reinterpret_cast<float4*>(y + row * L);
    y4[t0 / 4] = make_float4(o[0], o[1], o[2], o[3]);
    y4[t0 / 4 + 1] = make_float4(o[4], o[5], o[6], o[7]);
    if (t0 + 8 == cs + CH) { state_out[row * 3] = c1.y; state_out[row * 3 + 1] = c1.z; state_out[row * 3 + 2] = c1.w; }
}


// ============================================================
// HOST
// ============================================================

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
    const int iterations = one_ms > 100.0f ? 2 : (one_ms > 5.0f ? 10 : 100);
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

int main()
{
    const int B = 4, D = 2048, L = 4096;                          // L % 256 == 0, D % 4 == 0
    const size_t total = static_cast<size_t>(B) * D * L;
    const int BD = B * D;

    int dev = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;
    std::printf("GPU: %s, ~%.0f GB/s. x: [B=%d, D=%d, L=%d], width %d, SiLU fused unless noted.\n\n", prop.name, peakGBs, B, D, L, KW);

    // ---------------- data + 1. CPU reference ----------------
    std::vector<float> hx(total), hw(static_cast<size_t>(D) * KW), hb(D), ref(total);
    std::vector<__half> hxh(total);
    uint32_t s = 77u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return ((s >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f; };
    for (size_t i = 0; i < total; ++i) { hxh[i] = __float2half(rnd()); hx[i] = __half2float(hxh[i]); }   // same values for FP16
    for (auto& v : hw) v = 0.5f * rnd();
    for (auto& v : hb) v = 0.1f * rnd();
    for (size_t row = 0; row < static_cast<size_t>(BD); ++row) {
        const int d = static_cast<int>(row % D);
        const float* xr = hx.data() + row * L;
        for (int t = 0; t < L; ++t) {
            const float a = t >= 3 ? xr[t - 3] : 0.0f, b = t >= 2 ? xr[t - 2] : 0.0f, c = t >= 1 ? xr[t - 1] : 0.0f;
            ref[row * L + t] = silu(conv4(&hw[d * KW], hb[d], a, b, c, xr[t]));
        }
    }

    float *d_x, *d_y, *d_w, *d_b, *d_xcl, *d_ycl, *d_sA, *d_sB, *d_xt, *d_yt;
    __half *d_xh, *d_yh;
    CUDA_CHECK(cudaMalloc(&d_x, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xcl, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ycl, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xh, total * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_yh, total * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w, hw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sA, BD * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sB, BD * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xt, BD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_yt, BD * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, hx.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xh, hxh.data(), total * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, hb.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    {   // channel-last copy of x: x_cl[b][t][d]
        std::vector<float> xcl(total);
        for (int b = 0; b < B; ++b)
            for (int d = 0; d < D; ++d)
                for (int t = 0; t < L; ++t) xcl[(static_cast<size_t>(b) * L + t) * D + d] = hx[(static_cast<size_t>(b) * D + d) * L + t];
        CUDA_CHECK(cudaMemcpy(d_xcl, xcl.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    }

    const unsigned g1 = static_cast<unsigned>((total + BLOCK - 1) / BLOCK);
    const size_t groups8 = total / 8;
    const unsigned g8 = static_cast<unsigned>((groups8 + BLOCK - 1) / BLOCK);
    const size_t warps = total / 256;
    const unsigned gw = static_cast<unsigned>((warps * 32 + BLOCK - 1) / BLOCK);
    const unsigned gcl = static_cast<unsigned>((static_cast<size_t>(B) * (L / TC) * (D / 4) + BLOCK - 1) / BLOCK);
    const int CH = 1024;                                          // strategy 8 chunk

    enum Kind { CF, CL, HALF };
    struct Strategy { const char* name; Kind kind; int launches; std::function<void()> run; };
    const std::vector<Strategy> st = {
        {"2. Naive conv + separate SiLU kernel",     CF,   2, [&]() { conv_naive<<<g1, BLOCK>>>(d_x, d_w, d_b, d_y, D, L, total); silu_inplace<<<g1, BLOCK>>>(d_y, total); }},
        {"3. Fused SiLU, thread per output",         CF,   1, [&]() { conv_fused<<<g1, BLOCK>>>(d_x, d_w, d_b, d_y, D, L, total); }},
        {"4. 8 outputs/thread, float4",              CF,   1, [&]() { conv_vec<<<g8, BLOCK>>>(d_x, d_w, d_b, d_y, D, L, groups8); }},
        {"5. Warp-shuffle halo",                     CF,   1, [&]() { conv_shuffle<<<gw, BLOCK>>>(d_x, d_w, d_b, d_y, D, L, warps); }},
        {"6. Channel-last [B, L, D]",                CL,   1, [&]() { conv_channel_last<<<gcl, BLOCK>>>(d_xcl, d_w, d_b, d_ycl, B, D, L); }},
        {"8. Chunked prefill, carried state (1024)", CF,   L / CH, [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_sA, 0, BD * 3 * sizeof(float)));
            const size_t gr = static_cast<size_t>(BD) * (CH / 8);
            for (int c = 0; c < L / CH; ++c)
                conv_chunk<<<static_cast<unsigned>((gr + BLOCK - 1) / BLOCK), BLOCK>>>(d_x, d_w, d_b, d_y, (c & 1) ? d_sB : d_sA,
                                                                                       (c & 1) ? d_sA : d_sB, D, L, c * CH, CH, gr); }},
        {"9. FP16 storage (strategy 4)",             HALF, 1, [&]() { conv_vec_half<<<g8, BLOCK>>>(d_xh, d_w, d_b, d_yh, D, L, groups8); }},
    };

    bool all_ok = true;
    std::vector<float> got(total), gcl_(total);
    std::vector<__half> goth(total);
    std::printf("%-44s %9s %9s %9s %8s %10s\n", "Prefill strategy", "launches", "ms", "GB/s", "% peak", "max err");
    std::printf("%s\n", std::string(96, '-').c_str());
    for (const Strategy& x : st) {
        CUDA_CHECK(cudaMemset(d_y, 0, total * sizeof(float)));
        x.run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        double e = 0;
        if (x.kind == CF) {
            CUDA_CHECK(cudaMemcpy(got.data(), d_y, total * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < total; ++i) e = std::max(e, static_cast<double>(std::fabs(got[i] - ref[i])));
        } else if (x.kind == CL) {
            CUDA_CHECK(cudaMemcpy(gcl_.data(), d_ycl, total * sizeof(float), cudaMemcpyDeviceToHost));
            for (int b = 0; b < B; ++b)
                for (int d = 0; d < D; ++d)
                    for (int t = 0; t < L; ++t)
                        e = std::max(e, static_cast<double>(std::fabs(gcl_[(static_cast<size_t>(b) * L + t) * D + d] - ref[(static_cast<size_t>(b) * D + d) * L + t])));
        } else {
            CUDA_CHECK(cudaMemcpy(goth.data(), d_yh, total * sizeof(__half), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < total; ++i) e = std::max(e, static_cast<double>(std::fabs(__half2float(goth[i]) - ref[i])));
        }
        const bool ok = e < (x.kind == HALF ? 2e-3 : 1e-5);
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        const double bytes = (x.kind == HALF ? 4.0 : 8.0) * total;
        const double gbs = bytes / (ms * 1e-3) / 1e9;
        std::printf("%-44s %9d %9.3f %9.1f %7.1f%% %10.2e %s\n", x.name, x.launches, ms, gbs, 100.0 * gbs / peakGBs, e, ok ? "OK" : "!!");
    }

    // strategy 8: the final state must be the last 3 inputs of every row
    {
        std::vector<float> stt(BD * 3);
        CUDA_CHECK(cudaMemset(d_sA, 0, BD * 3 * sizeof(float)));
        st[5].run();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(stt.data(), ((L / CH) & 1) ? d_sB : d_sA, BD * 3 * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = true;
        for (int r = 0; r < BD && ok; ++r)
            for (int k = 0; k < 3; ++k) ok = ok && stt[r * 3 + k] == hx[static_cast<size_t>(r) * L + L - 3 + k];
        all_ok = all_ok && ok;
        std::printf("   8: final conv_state == last 3 inputs of every row: %s\n", ok ? "OK" : "!!");
    }

    // ---------------- 7. Decode step ----------------
    {
        // state = x[t = L-4 .. L-2], new token = x[L-1]  ->  y must equal ref[..., L-1]
        std::vector<float> st0(BD * 3), xt(BD), yt(BD), st1(BD * 3);
        for (int r = 0; r < BD; ++r) {
            for (int k = 0; k < 3; ++k) st0[r * 3 + k] = hx[static_cast<size_t>(r) * L + L - 4 + k];
            xt[r] = hx[static_cast<size_t>(r) * L + L - 1];
        }
        CUDA_CHECK(cudaMemcpy(d_sA, st0.data(), st0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xt, xt.data(), BD * sizeof(float), cudaMemcpyHostToDevice));
        conv_decode<<<(BD + BLOCK - 1) / BLOCK, BLOCK>>>(d_xt, d_sA, d_w, d_b, d_yt, D, BD);
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(yt.data(), d_yt, BD * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st1.data(), d_sA, st1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double e = 0;
        bool sok = true;
        for (int r = 0; r < BD; ++r) {
            e = std::max(e, static_cast<double>(std::fabs(yt[r] - ref[static_cast<size_t>(r) * L + L - 1])));
            for (int k = 0; k < 3; ++k) sok = sok && st1[r * 3 + k] == hx[static_cast<size_t>(r) * L + L - 3 + k];
        }
        const bool ok = e < 1e-5 && sok;
        all_ok = all_ok && ok;
        const float ms = benchmark([&]() { conv_decode<<<(BD + BLOCK - 1) / BLOCK, BLOCK>>>(d_xt, d_sA, d_w, d_b, d_yt, D, BD); });
        std::printf("\n7. Decode step (B*D = %d channels, one token): %.2f us per call, output err %.1e, state %s\n",
                    BD, ms * 1e3, e, ok ? "OK" : "!!");
        std::printf("   -> latency-bound: the GPU is nearly idle; real engines fuse it or use CUDA graphs.\n");
    }

    std::printf("\n10. GB/s counts 8 B/element (4 for FP16); strategy 2 really moves 16 B/element.\n");
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_y), static_cast<void*>(d_xcl), static_cast<void*>(d_ycl),
                    static_cast<void*>(d_xh), static_cast<void*>(d_yh), static_cast<void*>(d_w), static_cast<void*>(d_b),
                    static_cast<void*>(d_sA), static_cast<void*>(d_sB), static_cast<void*>(d_xt), static_cast<void*>(d_yt)})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — CAUSAL CONV1D
// ============================================================================
//
//  #  | Strategy                    | Layout    | Loads / output       | Activation | Use when
//  ---+-----------------------------+-----------+----------------------+------------+--------------------------------
//  1  | CPU reference               | [B,D,L]   | —                    | —          | validation
//  2  | naive + SiLU kernel         | [B,D,L]   | 4 + re-read          | separate   | never (16 B/elt)
//  3  | fused, thread per output    | [B,D,L]   | 4 (cached)           | fused      | simple
//  4  | 8 per thread, float4        | [B,D,L]   | 3 vec / 8 outputs    | fused      | good default
//  5  | warp-shuffle halo           | [B,D,L]   | 2 vec / 8 outputs    | fused      | DEFAULT (channel-first)
//  6  | channel-last                | [B,L,D]   | 1 vec / 4 outputs    | fused      | DEFAULT (channel-last)
//  7  | decode step                 | state     | 4 / output           | fused      | generation (1 token)
//  8  | chunked prefill + state     | [B,D,L]   | as 4, per chunk      | fused      | long / streaming prompts
//  9  | FP16 storage                | [B,D,L]   | as 4, half bytes     | fused      | real models (BF16/FP16)
//  10 | bandwidth table             | —         | —                    | —          | how close to the roof
//
//  THE LESSONS:
//    1. A short causal filter is a 1D stencil with a one-sided halo: fuse
//       the activation (epilogue) and move 8 outputs per thread.
//    2. The halo comes from the neighbor lane's registers (shuffle) or, in
//       the channel-last layout, from the thread's own sliding window in time.
//    3. Prefill is bandwidth-bound; decode is latency-bound: different kernels.
//    4. Keeping the causal history as STATE makes chunked / streaming
//       processing exact (the same idea as the selective scan's carry).
// ============================================================================
