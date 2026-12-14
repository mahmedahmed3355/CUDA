// ============================================================================
//  EMBEDDING BACKWARD (ROW SCATTER-ADD OF GRADIENTS) — OPTIMIZATION STRATEGIES
// ============================================================================
//  The backward of a lookup is a scatter-add of ROWS:
//      for t: dW[token[t], :] += dOut[t, :]          dW: [V x D] fp32
//  Every repeated token adds into the same row: with real text (Zipf), the
//  most frequent tokens appear thousands of times per batch -> heavy
//  contention on a few rows, while most rows get no gradient at all.
//  PyTorch's deterministic embedding backward = sort tokens + segmented
//  reduction; the default (non-deterministic) path uses atomics.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo gs_embedding_backward_optimized.cu -o gs_embedding_bwd
//  Run:     ./gs_embedding_bwd
//
//  Strategy list (T = 65,536 tokens, V = 32,000, D = 1,024):
//   BASIC
//     1. Warp per token row, float4 loads, 4 scalar float atomics per float4
//   ADVANCED
//     2. Vector atomics: one 16-byte atomicAdd(float4*) (sm_90+; scalar fallback elsewhere)
//     3. Sort + segment per unique token (warp per segment, sum in registers, one plain store): deterministic
//     4. Sort + fixed 32-row chunks (balanced work): segmented sums inside a chunk, atomics only at
//        segment boundaries — fixes the load imbalance of 3 on hot tokens
//     5. Sparse gradient output: like 3 but writes only the U touched rows ([U x D] + ids),
//        skipping the dense V x D clear
//   COMBINED
//     6. Token sweep: uniform vs Zipf-like + determinism check (two runs compared bitwise)
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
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

constexpr int V = 32000, D = 1024, T = 65536;
constexpr int D4 = D / 4;                       // float4 per row = 256
constexpr int PER_LANE = D4 / 32;               // 8 float4 per lane
constexpr int CHUNK = 32;                       // sorted rows per warp in strategy 4
constexpr int BLOCK = 256;
constexpr int WPB = BLOCK / 32;

__device__ __forceinline__ void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

__device__ __forceinline__ void atomic_add4(float* dst, float4 v)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    atomicAdd(reinterpret_cast<float4*>(dst), v);                 // one 16-byte vector atomic
#else
    atomicAdd(dst, v.x); atomicAdd(dst + 1, v.y); atomicAdd(dst + 2, v.z); atomicAdd(dst + 3, v.w);
#endif
}


// ============================================================
// 1 / 2. ATOMIC ROW SCATTER-ADD
// ============================================================
// Definition: warp t reads dOut row t with float4 loads and adds it into
//   dW[token[t]] with atomics: 4 scalar atomics per float4 (1), or one
//   16-byte vector atomic (2, Hopper).
// Idea: simplest parallelization over tokens.
// Advantages: one pass; vector atomics cut the atomic instruction count 4x.
// Disadvantages: hot tokens serialize in L2; non-deterministic rounding;
//   the dense dW (V x D) must be cleared first.

template <bool VEC>
__global__ void __launch_bounds__(BLOCK)
k_atomic_rows(const float* __restrict__ dOut, const int* __restrict__ tok, float* __restrict__ dW)
{
    const int t = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    const float4* src = reinterpret_cast<const float4*>(dOut + static_cast<size_t>(t) * D);
    float* dst = dW + static_cast<size_t>(__ldg(&tok[t])) * D;
    #pragma unroll
    for (int j = 0; j < PER_LANE; ++j) {
        const int k = lane + 32 * j;
        const float4 v = __ldg(&src[k]);
        if (VEC) atomic_add4(dst + 4 * k, v);
        else { atomicAdd(dst + 4 * k, v.x); atomicAdd(dst + 4 * k + 1, v.y); atomicAdd(dst + 4 * k + 2, v.z); atomicAdd(dst + 4 * k + 3, v.w); }
    }
}


// ============================================================
// 3 / 5. SORT + SEGMENT PER UNIQUE TOKEN
// ============================================================
// Definition: once per batch: SortPairs(token -> position), RunLengthEncode
//   (unique tokens + counts), ExclusiveSum (segment offsets). Then warp u
//   sums the rows of segment u in a FIXED order (sorted, stable) in 32
//   float registers per lane, and stores the row once:
//     DENSE (3): dW[uniq[u]] = sum  (dW cleared before, untouched rows = 0)
//     SPARSE (5): rows[u] = sum, ids[u] = uniq[u]  (no V x D clear at all)
// Idea: no atomics, deterministic, every gradient row written exactly once.
// Advantages: reproducible; sparse output is what sparse optimizers
//   (SparseAdam, row-wise Adagrad in recsys) consume.
// Disadvantages: a sort per batch; ONE warp sums a whole segment: the
//   hottest token (thousands of rows) becomes the critical path.

template <bool SPARSE>
__global__ void __launch_bounds__(BLOCK)
k_segment(const float* __restrict__ dOut, const int* __restrict__ perm, const int* __restrict__ uniq,
          const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ num,
          float* __restrict__ dW, float* __restrict__ rows, int* __restrict__ ids)
{
    const int u = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (u >= *num) return;
    float4 acc[PER_LANE];
    #pragma unroll
    for (int j = 0; j < PER_LANE; ++j) acc[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    const int b = off[u], e = b + cnt[u];
    for (int k = b; k < e; ++k) {
        const float4* src = reinterpret_cast<const float4*>(dOut + static_cast<size_t>(perm[k]) * D);
        #pragma unroll
        for (int j = 0; j < PER_LANE; ++j) add4(acc[j], __ldg(&src[lane + 32 * j]));
    }
    float4* dst = reinterpret_cast<float4*>(SPARSE ? rows + static_cast<size_t>(u) * D : dW + static_cast<size_t>(uniq[u]) * D);
    #pragma unroll
    for (int j = 0; j < PER_LANE; ++j) dst[lane + 32 * j] = acc[j];
    if (SPARSE && lane == 0) ids[u] = uniq[u];
}


// ============================================================
// 4. SORT + FIXED-SIZE CHUNKS + BOUNDARY ATOMICS
// ============================================================
// Definition: the sorted positions are cut into chunks of 32 rows; warp c
//   walks its chunk, accumulating while the token stays the same and
//   flushing (vector atomics) when it changes and at the chunk end.
// Idea: every warp gets the same amount of work regardless of how the
//   tokens are distributed; a hot token spanning 1,000 rows is summed by
//   ~31 warps in parallel, each issuing ONE flush, instead of 1,000 atomics
//   (strategy 1) or 1 warp doing 1,000 rows serially (strategy 3).
// Advantages: balanced + few atomics. Disadvantages: not deterministic
//   (boundary flushes race); needs the sort.

__global__ void __launch_bounds__(BLOCK)
k_chunks(const float* __restrict__ dOut, const int* __restrict__ skey, const int* __restrict__ perm, float* __restrict__ dW)
{
    const int c = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int b = c * CHUNK;
    if (b >= T) return;
    const int e = min(T, b + CHUNK);
    float4 acc[PER_LANE];
    int cur = skey[b];
    #pragma unroll
    for (int j = 0; j < PER_LANE; ++j) acc[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = b; k <= e; ++k) {
        const int key = k < e ? skey[k] : -1;
        if (key != cur) {                                         // flush the finished segment piece
            float* dst = dW + static_cast<size_t>(cur) * D;
            #pragma unroll
            for (int j = 0; j < PER_LANE; ++j) { atomic_add4(dst + 4 * (lane + 32 * j), acc[j]); acc[j] = make_float4(0.f, 0.f, 0.f, 0.f); }
            cur = key;
        }
        if (k < e) {
            const float4* src = reinterpret_cast<const float4*>(dOut + static_cast<size_t>(perm[k]) * D);
            #pragma unroll
            for (int j = 0; j < PER_LANE; ++j) add4(acc[j], __ldg(&src[lane + 32 * j]));
        }
    }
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
    const int iterations = one_ms > 100.0f ? 2 : (one_ms > 5.0f ? 10 : 30);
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
    std::printf("GPU: %s (sm_%d%d; vector float4 atomics %s). T = %d tokens, V = %d, D = %d fp32.\n\n",
                prop.name, prop.major, prop.minor, prop.major >= 9 ? "native" : "emulated with 4 scalar atomics", T, V, D);

    uint32_t s = 8u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    std::vector<float> hdo(static_cast<size_t>(T) * D);
    for (auto& x : hdo) x = static_cast<float>((rnd() >> 8) / 16777216.0 * 2.0 - 1.0);
    float *d_do, *d_dW, *d_rows;
    int *d_tok, *d_skey, *d_perm, *d_iota, *d_uniq, *d_cnt, *d_off, *d_num, *d_ids;
    CUDA_CHECK(cudaMalloc(&d_do, hdo.size() * 4)); CUDA_CHECK(cudaMalloc(&d_dW, static_cast<size_t>(V) * D * 4));
    CUDA_CHECK(cudaMalloc(&d_rows, static_cast<size_t>(T) * D * 4));
    for (int** p : {&d_tok, &d_skey, &d_perm, &d_iota, &d_uniq, &d_cnt, &d_off, &d_ids}) CUDA_CHECK(cudaMalloc(p, T * 4));
    CUDA_CHECK(cudaMalloc(&d_num, 4));
    CUDA_CHECK(cudaMemcpy(d_do, hdo.data(), hdo.size() * 4, cudaMemcpyHostToDevice));
    std::vector<int> iota(T);
    std::iota(iota.begin(), iota.end(), 0);
    CUDA_CHECK(cudaMemcpy(d_iota, iota.data(), T * 4, cudaMemcpyHostToDevice));
    size_t b1 = 0, b2 = 0, b3 = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, b1, d_tok, d_skey, d_iota, d_perm, T));
    CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(nullptr, b2, d_skey, d_uniq, d_cnt, d_num, T));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b3, d_cnt, d_off, T));
    const size_t tmp_bytes = std::max(b1, std::max(b2, b3));
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    auto sort_segments = [&]() {
        size_t b = tmp_bytes;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, b, d_tok, d_skey, d_iota, d_perm, T, 0, 15));   // V < 2^15
        b = tmp_bytes;
        CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(d_tmp, b, d_skey, d_uniq, d_cnt, d_num, T));
        b = tmp_bytes;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_cnt, d_off, T));   // entries past *num are unused
    };
    const size_t dW_bytes = static_cast<size_t>(V) * D * 4;
    auto clear = [&]() { CUDA_CHECK(cudaMemsetAsync(d_dW, 0, dW_bytes)); };
    const unsigned gT = T / WPB, gU = T / WPB, gC = (T / CHUNK + WPB - 1) / WPB;

    struct S { const char* name; bool sparse; std::function<void()> run; };
    const std::vector<S> st = {
        {"1. Atomic rows, 4 scalar atomics / float4", false, [&]() { clear(); k_atomic_rows<false><<<gT, BLOCK>>>(d_do, d_tok, d_dW); }},
        {"2. Atomic rows, float4 vector atomics",     false, [&]() { clear(); k_atomic_rows<true><<<gT, BLOCK>>>(d_do, d_tok, d_dW); }},
        {"3. Sort + warp per segment (dense dW)",     false, [&]() { sort_segments(); clear(); k_segment<false><<<gU, BLOCK>>>(d_do, d_perm, d_uniq, d_cnt, d_off, d_num, d_dW, d_rows, d_ids); }},
        {"4. Sort + 32-row chunks + boundary atomics", false, [&]() { sort_segments(); clear(); k_chunks<<<gC, BLOCK>>>(d_do, d_skey, d_perm, d_dW); }},
        {"5. Sort + segment, sparse rows (no clear)", true,  [&]() { sort_segments(); k_segment<true><<<gU, BLOCK>>>(d_do, d_perm, d_uniq, d_cnt, d_off, d_num, d_dW, d_rows, d_ids); }},
    };

    bool all_ok = true;
    for (int dist = 0; dist < 2; ++dist) {
        std::vector<int> tok(T);
        for (auto& x : tok) { const double u = (rnd() >> 8) / 16777216.0; x = dist == 0 ? static_cast<int>(u * V) % V : std::min(V - 1, static_cast<int>(V * std::pow(u, 6.0))); }
        CUDA_CHECK(cudaMemcpy(d_tok, tok.data(), T * 4, cudaMemcpyHostToDevice));
        std::vector<double> ref(static_cast<size_t>(V) * D, 0.0);
        std::vector<int> count(V, 0);
        for (int t = 0; t < T; ++t) { count[tok[t]]++; for (int d = 0; d < D; ++d) ref[static_cast<size_t>(tok[t]) * D + d] += hdo[static_cast<size_t>(t) * D + d]; }
        int uniqN = 0, hottest = 0;
        for (int v = 0; v < V; ++v) { uniqN += count[v] > 0; hottest = std::max(hottest, count[v]); }

        std::printf("Tokens: %s (%d unique rows, hottest token %d times)\n", dist == 0 ? "uniform" : "Zipf-like", uniqN, hottest);
        std::printf("  %-44s %10s %12s %12s %8s\n", "Strategy", "ms", "max |err|", "repeatable", "ok");
        std::printf("  %s\n", std::string(92, '-').c_str());
        std::vector<float> r1(static_cast<size_t>(V) * D), r2(r1.size());
        for (const S& x : st) {
            auto fetch = [&](std::vector<float>& r) {
                x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
                if (!x.sparse) { CUDA_CHECK(cudaMemcpy(r.data(), d_dW, dW_bytes, cudaMemcpyDeviceToHost)); return; }
                int n = 0;
                CUDA_CHECK(cudaMemcpy(&n, d_num, 4, cudaMemcpyDeviceToHost));
                std::vector<float> rows(static_cast<size_t>(n) * D);
                std::vector<int> ids(n);
                CUDA_CHECK(cudaMemcpy(rows.data(), d_rows, rows.size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ids.data(), d_ids, n * 4, cudaMemcpyDeviceToHost));
                std::fill(r.begin(), r.end(), 0.f);              // densify on the host for checking only
                for (int u = 0; u < n; ++u) std::memcpy(&r[static_cast<size_t>(ids[u]) * D], &rows[static_cast<size_t>(u) * D], D * 4);
            };
            fetch(r1);
            fetch(r2);
            double err = 0;
            for (size_t k = 0; k < r1.size(); ++k) err = std::max(err, std::fabs(r1[k] - ref[k]));
            const bool repeat = std::memcmp(r1.data(), r2.data(), r1.size() * 4) == 0;
            const bool ok = err < 1e-5 * std::max(1, hottest) + 1e-6;
            all_ok = all_ok && ok;
            const float ms = benchmark(x.run);
            std::printf("  %-44s %10.3f %12.2e %12s %8s\n", x.name, ms, err, repeat ? "yes" : "no", ok ? "yes" : "NO");
        }
        std::printf("\n");
    }
    std::printf("6. Uniform vs Zipf = the two tables; strategies 3 and 5 must print 'yes' in 'repeatable'.\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_do), static_cast<void*>(d_dW), static_cast<void*>(d_rows), static_cast<void*>(d_tok),
                    static_cast<void*>(d_skey), static_cast<void*>(d_perm), static_cast<void*>(d_iota), static_cast<void*>(d_uniq),
                    static_cast<void*>(d_cnt), static_cast<void*>(d_off), static_cast<void*>(d_num), static_cast<void*>(d_ids), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — EMBEDDING BACKWARD
// ============================================================================
//
//  #  | Strategy                          | Atomics per row  | Balance on hot tokens | Deterministic | Use when
//  ---+-----------------------------------+------------------+-----------------------+---------------+-------------------
//  1  | atomic rows, scalar               | 4 per float4     | contention            | no            | uniform tokens
//  2  | atomic rows, float4 (sm_90)       | 1 per float4     | contention            | no            | Hopper, uniform
//  3  | sort + warp per segment           | 0                | 1 warp per hot token  | YES           | reproducible training
//  4  | sort + 32-row chunks              | 1 per chunk piece| balanced              | no            | DEFAULT for Zipf text
//  5  | sort + segment, sparse output     | 0                | like 3                | YES           | sparse optimizers (recsys)
//
//  THE LESSONS:
//    1. Row scatter-add = scatter-reduce at row granularity: vectorize everything (loads AND atomics).
//    2. Sorting turns atomics into segmented sums; split segments into equal chunks for balance.
//    3. Most rows get no gradient: a sparse output skips a V x D clear and write.
// ============================================================================
