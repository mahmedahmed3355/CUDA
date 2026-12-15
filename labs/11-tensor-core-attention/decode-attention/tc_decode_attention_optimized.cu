// ============================================================================
//  DECODE ATTENTION (KV CACHE, GQA, FLASH-DECODING) — OPTIMIZATION STRATEGIES
// ============================================================================
//  LLM token generation: each sequence has ONE new query per head attending
//  over its whole KV cache. Per step:
//      o[b][h] = softmax(q[b][h] . K[b][kvh][0:len_b] / sqrt(d)) V[b][kvh][0:len_b]
//  8 sequences, 32 query heads, 8 KV heads (GQA: 4 query heads share one KV
//  head), d = 128, fp16 cache [B][Hkv][4096][128], lengths 256..4096 per sequence.
//  This is a matrix-VECTOR problem: every K/V byte is used once per query, so
//  decode attention is purely memory-bound. Goals: read the cache once (GQA
//  sharing), read it with wide coalesced loads, and keep every SM busy even
//  when B x heads is small (split the keys: flash-decoding).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo tc_decode_attention_optimized.cu -o tc_decode
//  Run:     ./tc_decode
//
//  Strategy list:
//   BASIC
//     1. Unfused: scores kernel (thread per key) -> softmax kernel -> P V kernel
//     2. Fused, block per (sequence, query head): 4 warps split the keys, online softmax, merge in smem
//   ADVANCED
//     3. GQA-aware: block per (sequence, KV head) serves its 4 query heads (cache read once, not 4x)
//     4. Split-K flash-decoding: GQA blocks over 512-key chunks + combine kernel (more blocks than SMs)
//     5. Split-K with 16-byte loads: half-warp per key row, 2 keys per warp step
//   COMBINED
//     6. Strategy 5 with the split count chosen from SM count and context length
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>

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

constexpr int B = 8, HQ = 32, HKV = 8, GRP = HQ / HKV, D = 128, LMAX = 4096;
constexpr int MAX_SPLITS = LMAX / 64;
constexpr float SCALE = 0.08838834764f;          // 1 / sqrt(128)
constexpr int WARPS = 4;

__device__ __forceinline__ size_t kv_index(int b, int kvh, int j) { return ((static_cast<size_t>(b) * HKV + kvh) * LMAX + j) * D; }


// ============================================================
// STRATEGY 1: UNFUSED
// ============================================================
// Scores: thread per key reads its own 256-byte row (neighbouring threads 256 B
// apart: poorly coalesced); scores go to DRAM, are read twice more.

__global__ void u_scores(const __half* __restrict__ Q, const __half* __restrict__ Kc, const int* __restrict__ lens, float* __restrict__ S)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x, bh = blockIdx.y, b = bh / HQ, h = bh % HQ;
    if (j >= lens[b]) return;
    const __half* q = Q + static_cast<size_t>(bh) * D;
    const __half* k = Kc + kv_index(b, h / GRP, j);
    float s = 0.f;
    for (int t = 0; t < D; ++t) s += __half2float(q[t]) * __half2float(k[t]);
    S[static_cast<size_t>(bh) * LMAX + j] = s * SCALE;
}
__global__ void u_softmax(float* __restrict__ S, const int* __restrict__ lens)
{
    __shared__ float sh[32];
    const int bh = blockIdx.x, len = lens[bh / HQ], lane = threadIdx.x % 32, w = threadIdx.x / 32, nw = blockDim.x / 32;
    float* s = S + static_cast<size_t>(bh) * LMAX;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < len; j += blockDim.x) m = fmaxf(m, s[j]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) sh[w] = m;
    __syncthreads();
    m = sh[0];
    for (int i = 1; i < nw; ++i) m = fmaxf(m, sh[i]);
    __syncthreads();
    float d = 0.f;
    for (int j = threadIdx.x; j < len; j += blockDim.x) d += __expf(s[j] - m);
    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
    if (lane == 0) sh[w] = d;
    __syncthreads();
    d = 0.f;
    for (int i = 0; i < nw; ++i) d += sh[i];
    const float inv = 1.0f / d;
    for (int j = threadIdx.x; j < len; j += blockDim.x) s[j] = __expf(s[j] - m) * inv;
}
__global__ void u_pv(const float* __restrict__ S, const __half* __restrict__ Vc, const int* __restrict__ lens, float* __restrict__ O)
{
    const int bh = blockIdx.x, b = bh / HQ, h = bh % HQ, dim = threadIdx.x, len = lens[b];
    const float* p = S + static_cast<size_t>(bh) * LMAX;
    float acc = 0.f;
    for (int j = 0; j < len; ++j) acc += p[j] * __half2float(Vc[kv_index(b, h / GRP, j) + dim]);
    O[static_cast<size_t>(bh) * D + dim] = acc;
}


// ============================================================
// STRATEGIES 2-6: ONE FUSED KERNEL TEMPLATE
// ============================================================
// G     : query heads per block (1 = one head; GRP = the whole GQA group, so
//         each K/V row is loaded once and used G times)
// VEC   : false -> a warp handles one key per step, lane holds 4 dims (8-byte loads),
//                  dot product all-reduced over 32 lanes;
//         true  -> each HALF-warp handles one key, lane holds 8 dims (16-byte
//                  loads), all-reduce over 16 lanes: 2 keys per warp step.
// SPLIT : block covers keys [split * chunk, (split + 1) * chunk) and writes
//         partial (m, l, unnormalized o); a combine kernel merges the splits.
// Every "stream" (warp or half-warp) keeps its own online (m, l, o); the
// streams of a block are merged through shared memory at the end:
//     M = max m_s,  l = sum l_s e^(m_s - M),  o = sum o_s e^(m_s - M)

template <int G, bool VEC>
struct Cfg {
    static constexpr int DPL = VEC ? 8 : 4;                      // dims per lane
    static constexpr int LANES = D / DPL;                        // lanes per key row (32 or 16)
    static constexpr int STREAMS = WARPS * 32 / LANES;           // 4 or 8
};

template <int LANES>
__device__ __forceinline__ float group_sum(float v)
{
    #pragma unroll
    for (int o = LANES / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int G, bool VEC, bool SPLIT>
__global__ void __launch_bounds__(WARPS * 32)
decode_fused(const __half* __restrict__ Q, const __half* __restrict__ Kc, const __half* __restrict__ Vc, const int* __restrict__ lens,
             int chunk, float* __restrict__ O, float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ po)
{
    using C = Cfg<G, VEC>;
    constexpr int DPL = C::DPL, LANES = C::LANES, NS = C::STREAMS;
    __shared__ float sm_m[NS][G], sm_l[NS][G];
    __shared__ float sm_o[NS][G][D];
    const int groups = HQ / G;
    const int b = blockIdx.y / groups, hg = blockIdx.y % groups;
    const int h0 = hg * G, kvh = h0 / GRP;
    const int len = lens[b];
    const int split = blockIdx.x;
    const int start = split * chunk, end = min(len, start + chunk);
    const int tid = threadIdx.x, stream = tid / LANES, sub = tid % LANES, d0 = sub * DPL;

    float q[G][DPL], o[G][DPL], m[G], l[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const __half* qp = Q + (static_cast<size_t>(b) * HQ + h0 + g) * D + d0;
        #pragma unroll
        for (int t = 0; t < DPL; ++t) { q[g][t] = __half2float(qp[t]) * SCALE; o[g][t] = 0.f; }
        m[g] = -INFINITY; l[g] = 0.f;
    }
    // Warp-uniform loop: in VEC mode the two half-warps of a warp take keys
    // jb and jb + 1; when only one of them is valid the other still joins the
    // shuffles (full-mask __shfl_xor_sync needs all 32 lanes) but skips the update.
    constexpr int KPW = 32 / LANES;                              // keys per warp step (1 or 2)
    const int warp = tid / 32;
    for (int jb = start + warp * KPW; jb < end; jb += NS) {
        const int j = jb + (tid % 32) / LANES;
        const bool valid = j < end;
        const int jj = valid ? j : jb;                           // safe address for the idle half-warp
        const __half* kr = Kc + kv_index(b, kvh, jj) + d0;
        const __half* vr = Vc + kv_index(b, kvh, jj) + d0;
        float kf[DPL], vf[DPL];
        if (VEC) {
            const uint4 kv = *reinterpret_cast<const uint4*>(kr), vv = *reinterpret_cast<const uint4*>(vr);
            const __half* kh = reinterpret_cast<const __half*>(&kv);
            const __half* vh = reinterpret_cast<const __half*>(&vv);
            #pragma unroll
            for (int t = 0; t < DPL; ++t) { kf[t] = __half2float(kh[t]); vf[t] = __half2float(vh[t]); }
        } else {
            const uint2 kv = *reinterpret_cast<const uint2*>(kr), vv = *reinterpret_cast<const uint2*>(vr);
            const __half* kh = reinterpret_cast<const __half*>(&kv);
            const __half* vh = reinterpret_cast<const __half*>(&vv);
            #pragma unroll
            for (int t = 0; t < DPL; ++t) { kf[t] = __half2float(kh[t]); vf[t] = __half2float(vh[t]); }
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float s = 0.f;
            #pragma unroll
            for (int t = 0; t < DPL; ++t) s += q[g][t] * kf[t];
            s = group_sum<LANES>(s);
            if (!valid) continue;
            const float mn = fmaxf(m[g], s), c = __expf(m[g] - mn), p = __expf(s - mn);
            l[g] = l[g] * c + p;
            #pragma unroll
            for (int t = 0; t < DPL; ++t) o[g][t] = o[g][t] * c + p * vf[t];
            m[g] = mn;
        }
    }
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        if (sub == 0) { sm_m[stream][g] = m[g]; sm_l[stream][g] = l[g]; }
        #pragma unroll
        for (int t = 0; t < DPL; ++t) sm_o[stream][g][d0 + t] = o[g][t];
    }
    __syncthreads();
    for (int idx = tid; idx < G * D; idx += WARPS * 32) {
        const int g = idx / D, dim = idx % D;
        float M = -INFINITY;
        #pragma unroll
        for (int s2 = 0; s2 < NS; ++s2) M = fmaxf(M, sm_m[s2][g]);
        float Lsum = 0.f, Osum = 0.f;
        if (M != -INFINITY) {
            #pragma unroll
            for (int s2 = 0; s2 < NS; ++s2) {
                const float w = __expf(sm_m[s2][g] - M);
                Lsum += sm_l[s2][g] * w;
                Osum += sm_o[s2][g][dim] * w;
            }
        }
        const size_t bhq = static_cast<size_t>(b) * HQ + h0 + g;
        if (SPLIT) {
            if (dim == 0) { pm[bhq * MAX_SPLITS + split] = M; pl[bhq * MAX_SPLITS + split] = Lsum; }
            po[(bhq * MAX_SPLITS + split) * D + dim] = Osum;
        } else {
            O[bhq * D + dim] = Osum / Lsum;
        }
    }
}

// Combine the splits of one (sequence, query head): thread per output dim
__global__ void decode_combine(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ po,
                               const int* __restrict__ lens, int chunk, float* __restrict__ O)
{
    const int bhq = blockIdx.x, dim = threadIdx.x;
    const int ns = (lens[bhq / HQ] + chunk - 1) / chunk;
    float M = -INFINITY;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, pm[static_cast<size_t>(bhq) * MAX_SPLITS + s]);
    float Lsum = 0.f, Osum = 0.f;
    for (int s = 0; s < ns; ++s) {
        const float ms = pm[static_cast<size_t>(bhq) * MAX_SPLITS + s];
        if (ms == -INFINITY) continue;
        const float w = __expf(ms - M);
        Lsum += pl[static_cast<size_t>(bhq) * MAX_SPLITS + s] * w;
        Osum += po[(static_cast<size_t>(bhq) * MAX_SPLITS + s) * D + dim] * w;
    }
    O[static_cast<size_t>(bhq) * D + dim] = Osum / Lsum;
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
    for (int i = 0; i < 50; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop)); CUDA_CHECK(cudaEventSynchronize(stop)); CUDA_CHECK(cudaGetLastError());
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
    return ms / 50;
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    const size_t cache = static_cast<size_t>(B) * HKV * LMAX * D;
    std::vector<__half> hQ(static_cast<size_t>(B) * HQ * D), hK(cache), hV(cache);
    std::vector<int> lens(B);
    uint32_t s = 404u;
    auto u = [&]() { s = s * 1664525u + 1013904223u; return static_cast<float>((s >> 8) / 16777216.0 * 2.0 - 1.0); };
    for (auto& x : hQ) x = __float2half(2.0f * u());
    for (auto& x : hK) x = __float2half(u());
    for (auto& x : hV) x = __float2half(u());
    size_t total_keys = 0;
    for (int b = 0; b < B; ++b) { lens[b] = 256 + static_cast<int>((std::fabs(u())) * (LMAX - 256)); total_keys += lens[b]; }
    lens[0] = LMAX;                                              // at least one full-length sequence
    total_keys = 0;
    for (int b = 0; b < B; ++b) total_keys += lens[b];
    const double kv_bytes = static_cast<double>(total_keys) * HKV * D * 2 * 2;
    std::printf("GPU: %s (sm_%d%d, %d SMs). Decode attention: B = %d, Hq = %d, Hkv = %d, d = %d. Lengths:",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, B, HQ, HKV, D);
    for (int b = 0; b < B; ++b) std::printf(" %d", lens[b]);
    std::printf("\n  KV bytes that must be read once: %.1f MB\n\n", kv_bytes / 1e6);

    __half *d_Q, *d_K, *d_V;
    float *d_O, *d_S, *d_pm, *d_pl, *d_po;
    int* d_len;
    const size_t BHQ = static_cast<size_t>(B) * HQ;
    CUDA_CHECK(cudaMalloc(&d_Q, hQ.size() * 2)); CUDA_CHECK(cudaMalloc(&d_K, cache * 2)); CUDA_CHECK(cudaMalloc(&d_V, cache * 2));
    CUDA_CHECK(cudaMalloc(&d_O, BHQ * D * 4)); CUDA_CHECK(cudaMalloc(&d_S, BHQ * LMAX * 4));
    CUDA_CHECK(cudaMalloc(&d_pm, BHQ * MAX_SPLITS * 4)); CUDA_CHECK(cudaMalloc(&d_pl, BHQ * MAX_SPLITS * 4)); CUDA_CHECK(cudaMalloc(&d_po, BHQ * MAX_SPLITS * D * 4));
    CUDA_CHECK(cudaMalloc(&d_len, B * 4));
    CUDA_CHECK(cudaMemcpy(d_Q, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_K, hK.data(), cache * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, hV.data(), cache * 2, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_len, lens.data(), B * 4, cudaMemcpyHostToDevice));

    // adaptive split (strategy 6): aim for >= 2 blocks per SM, chunks of at least 64 keys
    const int base_blocks = B * HKV;
    int splits = std::max(1, (2 * prop.multiProcessorCount + base_blocks - 1) / base_blocks);
    int chunk6 = (LMAX + splits - 1) / splits;
    chunk6 = std::max(64, (chunk6 + 63) / 64 * 64);
    const int chunk_fixed = 512;
    auto run_split = [&](auto kern, int chunk) {
        const int ns = (LMAX + chunk - 1) / chunk;
        kern<<<dim3(ns, B * (HQ / GRP)), WARPS * 32>>>(d_Q, d_K, d_V, d_len, chunk, d_O, d_pm, d_pl, d_po);
        decode_combine<<<static_cast<int>(BHQ), D>>>(d_pm, d_pl, d_po, d_len, chunk, d_O);
    };
    struct St { std::string name; std::function<void()> run; };
    const std::vector<St> st = {
        {"1. Unfused: scores -> softmax -> PV",           [&]() { u_scores<<<dim3(LMAX / 128, static_cast<int>(BHQ)), 128>>>(d_Q, d_K, d_len, d_S);
                                                                  u_softmax<<<static_cast<int>(BHQ), 256>>>(d_S, d_len);
                                                                  u_pv<<<static_cast<int>(BHQ), D>>>(d_S, d_V, d_len, d_O); }},
        {"2. Fused, block per (seq, q-head)",             [&]() { decode_fused<1, false, false><<<dim3(1, static_cast<int>(BHQ)), WARPS * 32>>>(d_Q, d_K, d_V, d_len, LMAX, d_O, d_pm, d_pl, d_po); }},
        {"3. GQA: block per (seq, kv-head)",              [&]() { decode_fused<GRP, false, false><<<dim3(1, B * HKV), WARPS * 32>>>(d_Q, d_K, d_V, d_len, LMAX, d_O, d_pm, d_pl, d_po); }},
        {"4. Split-K (512 keys) + combine, GQA",          [&]() { run_split(decode_fused<GRP, false, true>, chunk_fixed); }},
        {"5. Split-K + 16-byte loads (half-warp/key)",    [&]() { run_split(decode_fused<GRP, true, true>, chunk_fixed); }},
        {"6. 5 + adaptive split (chunk " + std::to_string(chunk6) + ")", [&]() { run_split(decode_fused<GRP, true, true>, chunk6); }},
    };
    // full double reference
    std::vector<double> ref(BHQ * D);
    for (int b = 0; b < B; ++b)
        for (int h = 0; h < HQ; ++h) {
            const int kvh = h / GRP, len = lens[b];
            std::vector<double> p(len);
            double m = -INFINITY, sum = 0;
            for (int j = 0; j < len; ++j) {
                double a = 0;
                const size_t kb = ((static_cast<size_t>(b) * HKV + kvh) * LMAX + j) * D;
                for (int t = 0; t < D; ++t) a += static_cast<double>(__half2float(hQ[(static_cast<size_t>(b) * HQ + h) * D + t])) * __half2float(hK[kb + t]);
                p[j] = a * SCALE; m = std::max(m, p[j]);
            }
            for (int j = 0; j < len; ++j) { p[j] = std::exp(p[j] - m); sum += p[j]; }
            for (int t = 0; t < D; ++t) {
                double a = 0;
                for (int j = 0; j < len; ++j) a += p[j] * __half2float(hV[((static_cast<size_t>(b) * HKV + kvh) * LMAX + j) * D + t]);
                ref[(static_cast<size_t>(b) * HQ + h) * D + t] = a / sum;
            }
        }
    bool all_ok = true;
    std::vector<float> got(BHQ * D);
    std::printf("  %-46s %10s %12s %12s %6s\n", "Strategy", "us", "KV GB/s*", "max abs err", "ok");
    std::printf("  %s\n", std::string(92, '-').c_str());
    for (const St& x : st) {
        CUDA_CHECK(cudaMemset(d_O, 0, BHQ * D * 4));
        x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_O, got.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0;
        for (size_t i = 0; i < got.size(); ++i) err = std::max(err, std::fabs(got[i] - ref[i]));
        const bool ok = err < 1e-4;
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        std::printf("  %-46s %10.1f %12.1f %12.2e %6s\n", x.name.c_str(), ms * 1e3, kv_bytes / (ms * 1e-3) / 1e9, err, ok ? "yes" : "NO");
    }
    std::printf("  * KV cache bytes read once / time (strategies without GQA sharing really read %dx more)\n\n6. All outputs checked against a double reference. %s\n",
                GRP, all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_Q), static_cast<void*>(d_K), static_cast<void*>(d_V), static_cast<void*>(d_O), static_cast<void*>(d_S),
                    static_cast<void*>(d_pm), static_cast<void*>(d_pl), static_cast<void*>(d_po), static_cast<void*>(d_len)}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — DECODE ATTENTION
// ============================================================================
//
//  #  | Strategy                      | KV reads | Blocks        | Loads    | Use when
//  ---+-------------------------------+----------+---------------+----------+-----------------------------------
//  1  | unfused 3 kernels             | 4x (GQA) | many          | strided  | reference only
//  2  | fused, per query head         | 4x       | B x Hq        | 8 B      | MHA (no GQA)
//  3  | fused, per KV head (GQA)      | 1x       | B x Hkv (few!)| 8 B      | many sequences, short contexts
//  4  | split-K + combine             | 1x       | x splits      | 8 B      | long contexts, small batch
//  5  | split-K + 16-byte loads       | 1x       | x splits      | 16 B     | DEFAULT (flash-decoding)
//  6  | 5 + adaptive splits           | 1x       | ~2 per SM     | 16 B     | DEFAULT when B and lengths vary
//
//  THE LESSONS:
//    1. Decode attention is memory-bound: the KV cache must be read exactly once.
//    2. GQA: let one block serve all query heads of a KV head.
//    3. Few (sequence, head) pairs cannot fill the GPU: split the keys and merge (m, l, o) partials.
//    4. Merging online-softmax partials is exact: M = max m, l = sum l e^(m - M), o = sum o e^(m - M).
// ============================================================================
