// ============================================================================
//  EMBEDDING LOOKUP (ROW GATHER) + EMBEDDINGBAG — OPTIMIZATION STRATEGIES
// ============================================================================
//  The first layer of every language model and recommender:
//      out[t, :] = W[token[t], :]          W: [V x D] fp16, V = 32,000, D = 4,096
//  A GATHER OF ROWS: the index is irregular, but each gathered element is a
//  contiguous 8 KB row -> unlike scalar gathers it can run at full memory
//  bandwidth IF each row is read with wide, coalesced loads.
//  EmbeddingBag (recommendation models, DLRM): the rows of a "bag" of
//  indices are gathered AND summed: out[b, :] = sum_k W[idx[b, k], :].
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo gs_embedding_lookup_optimized.cu -o gs_embedding
//  Run:     ./gs_embedding
//
//  Strategy list (lookup, T = 16,384 tokens):
//   BASIC
//     1. Thread per output element (index re-read per element, 2-byte accesses)
//     2. Block per token, 2-byte (half) loads
//   ADVANCED
//     3. Block per token, 16-byte vector loads (uint4 = 8 halves)
//     4. Warp per token, uint4, 8 tokens per block, 4 independent 16-byte loads per lane in flight
//     5. Fused: lookup x sqrt(D) scale + positional embedding add (one pass instead of three)
//   EMBEDDINGBAG (B = 65,536 bags x 20 indices, D = 128 fp32)
//     6a. Two passes: gather rows to a temp buffer, then sum per bag
//     6b. Fused: warp per bag, float4 per lane, sum in registers
//   COMBINED
//     7. Token distribution sweep: uniform vs Zipf-like (hot rows stay in L2)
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

constexpr int V = 32000, D = 4096, T = 16384, S_POS = 4096;
constexpr int D8 = D / 8;                       // uint4 per row
constexpr int BLOCK = 256;
constexpr int BAGS = 65536, BAG_L = 20, VB = 1000000, DB = 128;
constexpr unsigned FULL_MASK = 0xffffffffu;


// ============================================================
// 1. THREAD PER OUTPUT ELEMENT
// ============================================================
// Definition: thread (t, d) copies one half: out[t*D + d] = W[tok[t]*D + d].
// Idea: flat 1D mapping, like a copy kernel.
// Advantages: simplest. Disadvantages: every thread re-reads tok[t] (a
//   broadcast load, cached, but an instruction); 2-byte accesses -> 16x
//   more memory instructions than 16-byte vectors; 64-bit index math.

__global__ void __launch_bounds__(BLOCK)
e_elementwise(const __half* __restrict__ W, const int* __restrict__ tok, __half* __restrict__ out)
{
    const size_t e = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (e >= static_cast<size_t>(T) * D) return;
    const size_t t = e / D, d = e % D;
    out[e] = W[static_cast<size_t>(tok[t]) * D + d];
}


// ============================================================
// 2 / 3. BLOCK PER TOKEN (half loads / uint4 loads)
// ============================================================
// Definition: block t reads tok[t] once and copies the 4,096-half row.
//   VEC: thread k copies 16 bytes (8 halves) at k, k+256: 2 x uint4 each.
// Idea: one index load per row; coalesced row copy; 16-byte accesses use
//   the widest load/store instructions (LDG.128 / STG.128).
// Advantages (3): ~row-copy bandwidth. Disadvantages: one block per token
//   = 16K tiny blocks; block scheduling overhead is visible.

template <bool VEC>
__global__ void __launch_bounds__(BLOCK)
e_block_per_token(const __half* __restrict__ W, const int* __restrict__ tok, __half* __restrict__ out)
{
    const size_t row = static_cast<size_t>(__ldg(&tok[blockIdx.x])) * D;
    const size_t orow = static_cast<size_t>(blockIdx.x) * D;
    if (VEC) {
        const uint4* src = reinterpret_cast<const uint4*>(W + row);
        uint4* dst = reinterpret_cast<uint4*>(out + orow);
        for (int k = threadIdx.x; k < D8; k += BLOCK) dst[k] = __ldg(&src[k]);
    } else {
        for (int k = threadIdx.x; k < D; k += BLOCK) out[orow + k] = W[row + k];
    }
}


// ============================================================
// 4. WARP PER TOKEN, uint4, 4 LOADS IN FLIGHT
// ============================================================
// Definition: each warp copies one row (512 uint4 = 16 per lane); the
//   loop issues 4 independent 16-byte loads before storing them.
// Idea: fewer, fuller blocks (8 rows per block); explicit ILP keeps 64 B
//   per lane in flight to cover DRAM latency.
// Advantages: best plain lookup. Disadvantages: more registers.

__global__ void __launch_bounds__(BLOCK)
e_warp_per_token(const __half* __restrict__ W, const int* __restrict__ tok, __half* __restrict__ out)
{
    const int t = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    const uint4* src = reinterpret_cast<const uint4*>(W + static_cast<size_t>(__ldg(&tok[t])) * D);
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * D);
    for (int k = lane; k < D8; k += 4 * 32) {                    // D8 = 512 = 4 x 128: no tail
        const uint4 a = __ldg(&src[k]), b = __ldg(&src[k + 32]), c = __ldg(&src[k + 64]), d = __ldg(&src[k + 96]);
        dst[k] = a; dst[k + 32] = b; dst[k + 64] = c; dst[k + 96] = d;
    }
}


// ============================================================
// 5. FUSED: SCALE + POSITIONAL EMBEDDING
// ============================================================
// Definition: out = half(fma(float(W[tok]), sqrt(D), float(P[pos]))) per
//   element (Gemma-style scaling, GPT-2-style learned positions), computed
//   while the row is in registers. Explicit __fmaf_rn so CPU and GPU round
//   identically.
// Idea: without fusion: lookup (R+W), scale (R+W), add (2R+W) = 3 passes;
//   fused: 2 reads + 1 write.
// Advantages: ~2x less traffic than three kernels. Disadvantages: a
//   specialized kernel per model variant.

__global__ void __launch_bounds__(BLOCK)
e_fused_scale_pos(const __half* __restrict__ W, const __half* __restrict__ P, const int* __restrict__ tok,
                  float scale, __half* __restrict__ out)
{
    const int t = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    const uint4* w = reinterpret_cast<const uint4*>(W + static_cast<size_t>(__ldg(&tok[t])) * D);
    const uint4* p = reinterpret_cast<const uint4*>(P + static_cast<size_t>(t % S_POS) * D);
    uint4* o = reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * D);
    for (int k = lane; k < D8; k += 32) {
        uint4 wv = __ldg(&w[k]), pv = __ldg(&p[k]), ov;
        const __half* wh = reinterpret_cast<const __half*>(&wv);
        const __half* ph = reinterpret_cast<const __half*>(&pv);
        __half* oh = reinterpret_cast<__half*>(&ov);
        #pragma unroll
        for (int j = 0; j < 8; ++j) oh[j] = __float2half_rn(__fmaf_rn(__half2float(wh[j]), scale, __half2float(ph[j])));
        o[k] = ov;
    }
}


// ============================================================
// 6a / 6b. EMBEDDINGBAG
// ============================================================
// 6a: gather all B x L rows into a temp [B*L x D] buffer, then a second
//     kernel sums each bag's L rows: the temp buffer is written and re-read
//     (B*L*D*4 = 671 MB of extra traffic).
// 6b: warp per bag: lane j holds columns 4j..4j+3 as a float4 (D = 128 =
//     32 lanes x 4); loop over the L indices, add each row in registers,
//     store once. No temp buffer; same summation order as 6a.

__global__ void __launch_bounds__(BLOCK)
b_gather_rows(const float* __restrict__ W, const int* __restrict__ idx, float* __restrict__ tmp)
{
    const int r = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= BAGS * BAG_L) return;
    reinterpret_cast<float4*>(tmp + static_cast<size_t>(r) * DB)[lane] =
        __ldg(&reinterpret_cast<const float4*>(W + static_cast<size_t>(idx[r]) * DB)[lane]);
}

__global__ void __launch_bounds__(BLOCK)
b_sum_rows(const float* __restrict__ tmp, float* __restrict__ out)
{
    const int b = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= BAGS) return;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < BAG_L; ++k) {
        const float4 v = reinterpret_cast<const float4*>(tmp + (static_cast<size_t>(b) * BAG_L + k) * DB)[lane];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    reinterpret_cast<float4*>(out + static_cast<size_t>(b) * DB)[lane] = acc;
}

__global__ void __launch_bounds__(BLOCK)
b_fused(const float* __restrict__ W, const int* __restrict__ idx, float* __restrict__ out)
{
    const int b = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= BAGS) return;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < BAG_L; ++k) {
        const int r = __ldg(&idx[b * BAG_L + k]);
        const float4 v = __ldg(&reinterpret_cast<const float4*>(W + static_cast<size_t>(r) * DB)[lane]);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    reinterpret_cast<float4*>(out + static_cast<size_t>(b) * DB)[lane] = acc;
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
    const int iterations = one_ms > 100.0f ? 2 : (one_ms > 5.0f ? 10 : 50);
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
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s. Table %d x %d fp16 (%.0f MB), %d tokens. GB/s = (row read + row write) / time.\n\n",
                prop.name, V, D, V * static_cast<double>(D) * 2 / 1e6, T);

    uint32_t s = 5u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    std::vector<__half> hW(static_cast<size_t>(V) * D), hP(static_cast<size_t>(S_POS) * D);
    for (auto& x : hW) x = __float2half(static_cast<float>((rnd() >> 8) / 16777216.0 - 0.5));
    for (auto& x : hP) x = __float2half(static_cast<float>((rnd() >> 8) / 16777216.0 * 0.1));
    __half *d_W, *d_P, *d_out;
    int* d_tok;
    CUDA_CHECK(cudaMalloc(&d_W, hW.size() * 2)); CUDA_CHECK(cudaMalloc(&d_P, hP.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(T) * D * 2)); CUDA_CHECK(cudaMalloc(&d_tok, T * 4));
    CUDA_CHECK(cudaMemcpy(d_W, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_P, hP.data(), hP.size() * 2, cudaMemcpyHostToDevice));
    const float scale = std::sqrt(static_cast<float>(D));
    const double bytes = 2.0 * T * D * 2;
    bool all_ok = true;
    std::vector<__half> got(static_cast<size_t>(T) * D);
    std::vector<int> tok(T);

    for (int dist = 0; dist < 2; ++dist) {
        for (int t = 0; t < T; ++t) {
            const double u = (rnd() >> 8) / 16777216.0;
            tok[t] = dist == 0 ? static_cast<int>(u * V) % V : std::min(V - 1, static_cast<int>(V * u * u * u * u));
        }
        CUDA_CHECK(cudaMemcpy(d_tok, tok.data(), T * 4, cudaMemcpyHostToDevice));
        const std::vector<std::pair<const char*, std::function<void()>>> st = {
            {"1. Thread per element (2 B)",        [&]() { e_elementwise<<<static_cast<unsigned>((static_cast<size_t>(T) * D + BLOCK - 1) / BLOCK), BLOCK>>>(d_W, d_tok, d_out); }},
            {"2. Block per token, half loads",      [&]() { e_block_per_token<false><<<T, BLOCK>>>(d_W, d_tok, d_out); }},
            {"3. Block per token, uint4",           [&]() { e_block_per_token<true><<<T, BLOCK>>>(d_W, d_tok, d_out); }},
            {"4. Warp per token, uint4 x4 in flight", [&]() { e_warp_per_token<<<T / (BLOCK / 32), BLOCK>>>(d_W, d_tok, d_out); }},
        };
        std::printf("Tokens: %s\n", dist == 0 ? "uniform" : "Zipf-like (hot rows)");
        std::printf("  %-42s %10s %10s %8s\n", "Strategy", "ms", "GB/s", "exact");
        std::printf("  %s\n", std::string(74, '-').c_str());
        for (const auto& [name, run] : st) {
            CUDA_CHECK(cudaMemset(d_out, 0, got.size() * 2));
            run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 2, cudaMemcpyDeviceToHost));
            bool ok = true;
            for (int t = 0; t < T && ok; ++t) ok = std::memcmp(&got[static_cast<size_t>(t) * D], &hW[static_cast<size_t>(tok[t]) * D], D * 2) == 0;
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-42s %10.3f %10.1f %8s\n", name, ms, bytes / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
        }
        // 5. fused scale + position
        {
            auto run = [&]() { e_fused_scale_pos<<<T / (BLOCK / 32), BLOCK>>>(d_W, d_P, d_tok, scale, d_out); };
            run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 2, cudaMemcpyDeviceToHost));
            bool ok = true;
            for (int t = 0; t < T && ok; t += 7)
                for (int d = 0; d < D && ok; ++d) {
                    const __half e = __float2half_rn(std::fma(__half2float(hW[static_cast<size_t>(tok[t]) * D + d]), scale,
                                                              __half2float(hP[static_cast<size_t>(t % S_POS) * D + d])));
                    ok = std::memcmp(&e, &got[static_cast<size_t>(t) * D + d], 2) == 0;
                }
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-42s %10.3f %10.1f %8s\n", "5. Fused lookup x sqrt(D) + position", ms, 3.0 * T * D * 2 / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
            std::printf("     (unfused = lookup + scale + add kernels: ~%.0f MB moved vs %.0f MB fused)\n\n",
                        (2.0 + 2.0 + 3.0) * T * D * 2 / 1e6, 3.0 * T * D * 2 / 1e6);
        }
    }

    // ---------------- 6. EmbeddingBag ----------------
    {
        std::vector<float> hB(static_cast<size_t>(VB) * DB);
        for (auto& x : hB) x = static_cast<float>((rnd() >> 8) / 16777216.0 - 0.5);
        std::vector<int> bidx(static_cast<size_t>(BAGS) * BAG_L);
        for (auto& x : bidx) x = static_cast<int>(rnd() % VB);
        float *d_B, *d_tmp, *d_bout;
        int* d_bidx;
        CUDA_CHECK(cudaMalloc(&d_B, hB.size() * 4)); CUDA_CHECK(cudaMalloc(&d_bidx, bidx.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_tmp, bidx.size() * DB * 4ull)); CUDA_CHECK(cudaMalloc(&d_bout, static_cast<size_t>(BAGS) * DB * 4));
        CUDA_CHECK(cudaMemcpy(d_B, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bidx, bidx.data(), bidx.size() * 4, cudaMemcpyHostToDevice));
        std::vector<float> ref(static_cast<size_t>(BAGS) * DB, 0.f), gb(ref.size());
        for (int b = 0; b < BAGS; ++b)
            for (int k = 0; k < BAG_L; ++k)
                for (int d = 0; d < DB; ++d) ref[static_cast<size_t>(b) * DB + d] += hB[static_cast<size_t>(bidx[b * BAG_L + k]) * DB + d];
        const unsigned wpb = BLOCK / 32;
        auto two = [&]() {
            b_gather_rows<<<(BAGS * BAG_L + wpb - 1) / wpb, BLOCK>>>(d_B, d_bidx, d_tmp);
            b_sum_rows<<<(BAGS + wpb - 1) / wpb, BLOCK>>>(d_tmp, d_bout);
        };
        auto fused = [&]() { b_fused<<<(BAGS + wpb - 1) / wpb, BLOCK>>>(d_B, d_bidx, d_bout); };
        std::printf("EmbeddingBag: %d bags x %d rows, D = %d fp32, table %d rows\n", BAGS, BAG_L, DB, VB);
        for (int k = 0; k < 2; ++k) {
            const auto& run = k == 0 ? std::function<void()>(two) : std::function<void()>(fused);
            CUDA_CHECK(cudaMemset(d_bout, 0, gb.size() * 4));
            run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(gb.data(), d_bout, gb.size() * 4, cudaMemcpyDeviceToHost));
            const bool ok = std::memcmp(gb.data(), ref.data(), gb.size() * 4) == 0;   // same summation order -> exact
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-42s %10.3f ms %10.1f GB/s of rows gathered %6s\n", k == 0 ? "6a. Gather to temp + sum (2 passes)" : "6b. Fused warp per bag",
                        ms, static_cast<double>(BAGS) * BAG_L * DB * 4 / (ms * 1e-3) / 1e9, ok ? "exact" : "NO");
        }
        for (void* p : {static_cast<void*>(d_B), static_cast<void*>(d_bidx), static_cast<void*>(d_tmp), static_cast<void*>(d_bout)}) CUDA_CHECK(cudaFree(p));
    }

    std::printf("\n7. Uniform vs Zipf = the two lookup tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_W), static_cast<void*>(d_P), static_cast<void*>(d_out), static_cast<void*>(d_tok)}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — EMBEDDING LOOKUP
// ============================================================================
//
//  #  | Strategy                       | Access width | Index loads    | Passes | Use when
//  ---+--------------------------------+--------------+----------------+--------+---------------------------
//  1  | thread per element             | 2 B          | per element    | 1      | never
//  2  | block per token, half          | 2 B          | per row        | 1      | baseline
//  3  | block per token, uint4         | 16 B         | per row        | 1      | good
//  4  | warp per token, uint4, ILP x4  | 16 B         | per row        | 1      | DEFAULT lookup
//  5  | fused scale + position         | 16 B         | per row        | 1      | model input layer
//  6a | EmbeddingBag, temp + sum       | 16 B         | per row        | 2      | never (temp traffic)
//  6b | EmbeddingBag, warp per bag     | 16 B         | per row        | 1      | DEFAULT bag pooling
//
//  THE LESSONS:
//    1. A row gather is only irregular at row granularity: copy rows with 16-byte vectors.
//    2. Map one row to a warp, several rows per block, loads in flight.
//    3. Fuse what follows the gather (scale, add, pooling) to avoid extra passes.
// ============================================================================
