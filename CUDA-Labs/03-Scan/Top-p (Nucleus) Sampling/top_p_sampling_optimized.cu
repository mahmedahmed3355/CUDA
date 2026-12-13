// ============================================================================
//  TOP-P (NUCLEUS) SAMPLING — OPTIMIZATION STRATEGIES
// ============================================================================
//  One decoding step of an LLM: for every sequence in the batch (row), the
//  model gives V logits. Top-p sampling:
//    probs        = softmax(logits)
//    nucleus      = the SMALLEST set of most-likely tokens whose total
//                   probability >= top_p             (e.g. top_p = 0.9)
//    token        = sample from the nucleus, renormalized
//
//  The textbook (PyTorch / HF) way:
//    sort probs descending -> cumsum (SCAN) -> cut where cdf >= top_p ->
//    renormalize -> inverse-CDF sample with u ~ U(0,1)
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo top_p_sampling_optimized.cu -o topp
//  Run:     ./topp
//
//  Where it is used: every LLM serving engine (vLLM, SGLang, TensorRT-LLM,
//  llama.cpp) samples with top-p / top-k / min-p after every decoding step;
//  FlashInfer ships sort-free sampling kernels for exactly this reason.
//
//  What is NEW:
//
//    1. SORTING 128K FLOATS PER ROW IS THE EXPENSIVE PART, and it is not
//       needed. The nucleus is just { i : p_i >= tau } for one THRESHOLD tau
//       (the probability of the k-th largest token). Find tau with a SELECT
//       (bisection or radix select), never a full sort.
//
//    2. THE SAMPLE DOES NOT NEED SORTED ORDER. Inverse-CDF sampling over the
//       nucleus in ORIGINAL index order draws from the same distribution as
//       sampling in sorted order — it just maps a given u to a different
//       token. So the sort-free strategies scan in index order. (Validation
//       therefore has two references: "sorted order" and "index order".)
//
//    3. RADIX SELECT = HISTOGRAM + SCAN. Positive floats compare like their
//       bit patterns. Pass d: histogram of PROBABILITY MASS per digit of the
//       bits (among tokens matching the prefix so far), then a scan of the
//       bins from the high digit down finds the digit where the cumulative
//       mass crosses top_p. 4 passes of 8 bits (or 3 of 11) give tau EXACTLY.
//
//    4. WORK ON UNNORMALIZED e_i = exp(x_i - max): order is the same, compare
//       masses against top_p * sum. No probs array is ever written.
//
//    5. ONE BLOCK PER ROW leaves the GPU empty at batch 1 (the common
//       decoding case) -> strategy 8 measures it.
//
//  Strategy list:
//   BASIC
//     1. One thread per row: max, sum, bisection, sample (sequential)
//     2. PyTorch-style: softmax | CUB segmented sort | full cumsum + cutoff + sample
//     3. + early exit: the scan stops at the nucleus boundary
//   ADVANCED
//     4. Sort-free bisection on the float bits (~30 block reductions per row)
//     5. Sort-free radix select: 4 passes of 8-bit MASS histograms + bin scan
//     6. + online softmax (max and sum in one pass) + 11-bit digits (3 passes)
//   COMBINED
//     7. Distribution sweep: flat (huge nucleus) vs peaked (tiny nucleus)
//     8. Batch sweep: B = 64 vs B = 1 (one block per row -> 1 SM busy)
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <set>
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

constexpr int BLOCK = 1024;                     // one block per row
constexpr int WARPS = BLOCK / 32;
constexpr unsigned FULL_MASK = 0xffffffffu;


// ============================================================
// BLOCK HELPERS (1024 threads)
// ============================================================

__device__ __forceinline__ float warp_sum(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, o));
    return v;
}

__device__ __forceinline__ float block_sum(float v)
{
    __shared__ float ws[WARPS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    v = warp_sum(ws[lane]);                                       // WARPS == 32: every warp reduces the 32 partials
    __syncthreads();
    return v;
}

__device__ __forceinline__ float block_max(float v)
{
    __shared__ float ws[WARPS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    v = warp_max(ws[lane]);
    __syncthreads();
    return v;
}

// Exclusive block scan of floats; 'total' = block sum.
__device__ __forceinline__ float block_excl_sum(float v, float& total)
{
    __shared__ float ws[WARPS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float incl = v;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const float t = __shfl_up_sync(FULL_MASK, incl, d);
        if (lane >= d) incl += t;
    }
    if (lane == 31) ws[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        float w = ws[lane];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const float t = __shfl_up_sync(FULL_MASK, w, d);
            if (lane >= d) w += t;
        }
        ws[lane] = w;
    }
    __syncthreads();
    const float r = incl - v + ((warp > 0) ? ws[warp - 1] : 0.0f);
    total = ws[WARPS - 1];
    __syncthreads();
    return r;
}

// Online softmax pair (m, s): s = sum exp(x - m). Merge rescales the smaller max.
struct MS { float m; float s; };
__device__ __forceinline__ MS ms_merge(MS a, MS b)
{
    const float m = fmaxf(a.m, b.m);
    const float s = (a.s == 0.0f ? 0.0f : a.s * __expf(a.m - m)) + (b.s == 0.0f ? 0.0f : b.s * __expf(b.m - m));
    return MS{m, s};
}

__device__ __forceinline__ MS block_ms(MS v)
{
    __shared__ MS ws[WARPS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        MS t{__shfl_xor_sync(FULL_MASK, v.m, o), __shfl_xor_sync(FULL_MASK, v.s, o)};
        v = ms_merge(v, t);
    }
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    v = ws[lane];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        MS t{__shfl_xor_sync(FULL_MASK, v.m, o), __shfl_xor_sync(FULL_MASK, v.s, o)};
        v = ms_merge(v, t);
    }
    __syncthreads();
    return v;
}

// e_i = exp(x_i - m): the SAME expression everywhere, so every pass sees
// bit-identical values (the threshold compares bit patterns).
__device__ __forceinline__ float e_of(float x, float m) { return expf(x - m); }

// Find the first position i in [0, len) (in the order given by val(i)) where
// the running sum of val crosses 'target'. Chunks of BLOCK with a carry.
//   early = true : stop at the chunk that contains the crossing
//   cdf_at_found : the inclusive cumulative sum at the found position
template <typename Val>
__device__ int block_find_first(int len, float target, bool early, Val val, float* cdf_at_found)
{
    __shared__ int s_found, s_last;
    __shared__ float s_carry, s_cdf;
    if (threadIdx.x == 0) { s_found = INT_MAX; s_last = -1; s_carry = 0.0f; s_cdf = 0.0f; }
    __syncthreads();
    for (int base = 0; base < len; base += BLOCK) {
        const int i = base + threadIdx.x;
        const float v = (i < len) ? val(i) : 0.0f;
        float tot;
        const float before = s_carry + block_excl_sum(v, tot);
        const float after  = before + v;
        if (v > 0.0f) {
            atomicMax(&s_last, i);
            if (before < target && after >= target) atomicMin(&s_found, i);
        }
        __syncthreads();
        if (i == s_found) s_cdf = after;
        if (threadIdx.x == 0) s_carry += tot;
        __syncthreads();
        if (early && s_found != INT_MAX) break;                   // uniform: shared value after a barrier
    }
    // Rounding can leave the target just above the computed total: take the last non-zero.
    const int r = (s_found != INT_MAX) ? s_found : s_last;
    if (cdf_at_found) *cdf_at_found = (s_found != INT_MAX) ? s_cdf : s_carry;
    __syncthreads();
    return r;
}


// ============================================================
// 1. ONE THREAD PER ROW (sequential)
// ============================================================
// How it works: max, sum, bisection over the float bits of e_i (positive
//   floats order like unsigned ints), then an index-order inverse-CDF sample.
// Advantages: the simplest sort-free definition.  Disadvantages: one thread
//   reads the row ~33 times.

__global__ void topp_sequential(const float* __restrict__ logits, int B, int V, float top_p,
                                const float* __restrict__ u, int* __restrict__ tokens)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= B) return;
    const float* x = logits + static_cast<size_t>(row) * V;
    float m = -INFINITY;
    for (int i = 0; i < V; ++i) m = fmaxf(m, x[i]);
    float total = 0.0f;
    for (int i = 0; i < V; ++i) total += e_of(x[i], m);
    const float need = top_p * total;
    unsigned lo = 0, hi = __float_as_uint(1.0f) + 1;              // e_max = 1.0 exactly
    float mass_lo = total;
    while (hi - lo > 1) {
        const unsigned mid = lo + (hi - lo) / 2;
        float mass = 0.0f;
        for (int i = 0; i < V; ++i) { const float e = e_of(x[i], m); if (__float_as_uint(e) >= mid) mass += e; }
        if (mass >= need) { lo = mid; mass_lo = mass; } else hi = mid;
    }
    const float target = u[row] * mass_lo;
    float run = 0.0f;
    int tok = -1;
    for (int i = 0; i < V; ++i) {
        const float e = e_of(x[i], m);
        if (__float_as_uint(e) >= lo) { tok = i; run += e; if (run >= target) break; }
    }
    tokens[row] = tok;
}


// ============================================================
// 2 / 3. PYTORCH-STYLE: SOFTMAX | SEGMENTED SORT | CUMSUM + CUTOFF + SAMPLE
// ============================================================
// How it works: (A) one block per row writes e_i and ids and the row total;
//   (B) cub::DeviceSegmentedRadixSort::SortPairsDescending sorts every row;
//   (C) one block per row scans the sorted values: the first position where
//   cdf >= top_p * total ends the nucleus (k, mass_k); a second scan finds
//   the first position where cdf >= u * mass_k: that sorted id is the token.
//   EARLY = false scans the whole row (like torch.cumsum over everything);
//   EARLY = true stops at the boundary (the nucleus is often a few hundred
//   tokens out of 128K).
// Advantages: matches the definition literally; sorted order is handy if
//   top-k is also applied.
// Disadvantages: the sort moves 8 bytes per token several times — the most
//   expensive step by far — only to find ONE threshold.

__global__ void __launch_bounds__(BLOCK)
softmax_rows(const float* __restrict__ logits, int V, float* __restrict__ keys, int* __restrict__ ids,
             float* __restrict__ totals)
{
    const size_t off = static_cast<size_t>(blockIdx.x) * V;
    const float* x = logits + off;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < V; i += BLOCK) m = fmaxf(m, x[i]);
    m = block_max(m);
    float s = 0.0f;
    for (int i = threadIdx.x; i < V; i += BLOCK) {
        const float e = e_of(x[i], m);
        keys[off + i] = e;
        ids[off + i]  = i;
        s += e;
    }
    s = block_sum(s);
    if (threadIdx.x == 0) totals[blockIdx.x] = s;
}

template <bool EARLY>
__global__ void __launch_bounds__(BLOCK)
sample_sorted(const float* __restrict__ keys, const int* __restrict__ ids, int V,
              const float* __restrict__ totals, float top_p, const float* __restrict__ u, int* __restrict__ tokens)
{
    const size_t off = static_cast<size_t>(blockIdx.x) * V;
    const float* k = keys + off;
    float mass_k = 0.0f;
    const int last = block_find_first(V, top_p * totals[blockIdx.x], EARLY,
                                      [&](int i) { return k[i]; }, &mass_k);
    const float target = u[blockIdx.x] * mass_k;
    const int pos = block_find_first(last + 1, target, true, [&](int i) { return k[i]; }, nullptr);
    if (threadIdx.x == 0) tokens[blockIdx.x] = ids[off + pos];
}


// ============================================================
// 4. SORT-FREE BISECTION ON THE FLOAT BITS
// ============================================================
// How it works: find the LARGEST bit pattern b such that
//     mass(b) = sum of e_i with bits(e_i) >= b   is still >= top_p * total.
//   mass(b) only decreases as b grows, so bisect: each step = one block
//   reduction over the row (~30 steps for [0, bits(1.0)]). The largest such b
//   is exactly the bits of the k-th largest e. Then sample in index order.
// Advantages: no sort, no extra memory, exact threshold.
// Disadvantages: ~33 reads of the row (from L2 if it fits); each step is a
//   barrier-heavy block reduction.

__global__ void __launch_bounds__(BLOCK)
topp_bisect(const float* __restrict__ logits, int V, float top_p, const float* __restrict__ u, int* __restrict__ tokens)
{
    const float* x = logits + static_cast<size_t>(blockIdx.x) * V;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < V; i += BLOCK) m = fmaxf(m, x[i]);
    m = block_max(m);
    float s = 0.0f;
    for (int i = threadIdx.x; i < V; i += BLOCK) s += e_of(x[i], m);
    const float total = block_sum(s);
    const float need = top_p * total;

    unsigned lo = 0, hi = __float_as_uint(1.0f) + 1;
    float mass_lo = total;
    while (hi - lo > 1) {                                         // uniform loop: every thread has lo, hi
        const unsigned mid = lo + (hi - lo) / 2;
        float part = 0.0f;
        for (int i = threadIdx.x; i < V; i += BLOCK) {
            const float e = e_of(x[i], m);
            if (__float_as_uint(e) >= mid) part += e;
        }
        const float mass = block_sum(part);
        if (mass >= need) { lo = mid; mass_lo = mass; } else hi = mid;
    }
    const unsigned b = lo;
    const int tok = block_find_first(V, u[blockIdx.x] * mass_lo, true,
        [&](int i) { const float e = e_of(x[i], m); return __float_as_uint(e) >= b ? e : 0.0f; }, nullptr);
    if (threadIdx.x == 0) tokens[blockIdx.x] = tok;
}


// ============================================================
// 5 / 6. SORT-FREE RADIX SELECT ON PROBABILITY MASS
// ============================================================
// How it works (DB = bits per digit, from the most significant bits):
//   prefix = 0, mass_above = 0
//   for each digit position:
//     (1) histogram: bins[digit(e_i)] += e_i   for tokens whose higher bits == prefix
//     (2) scan the bins from the HIGH digit down: the digit d where
//            mass_above + (bins above d) < need <= mass_above + (bins above d) + bins[d]
//         is the threshold's digit; mass_above += bins above d
//     (3) prefix |= d
//   After 32 bits: tau = prefix exactly; nucleus mass = mass_above + bins[d].
//   ONLINE = true: max and sum in ONE pass (online softmax, Reduction file).
//   Row reads: 5 -> max, sum, 4 digits, sample = 7;  6 -> (max,sum), 3 digits, sample = 5.
// Advantages:
//   - Exact tau in 3-4 passes instead of ~30 (each pass = histogram + tiny scan,
//     exactly the Histogram -> CDF file's structure).
// Disadvantages:
//   - Shared float atomics: the top digits of floats in [0, 1] (sign +
//     exponent) fall in FEW bins -> contention in the first pass;
//     float atomics make the bin sums order-dependent (tolerated: the
//     selection has a fallback to the lowest non-empty digit).

template <int DB, bool ONLINE>
__global__ void __launch_bounds__(BLOCK)
topp_radix(const float* __restrict__ logits, int V, float top_p, const float* __restrict__ u, int* __restrict__ tokens)
{
    constexpr int NB = 1 << DB;
    constexpr int K  = (NB + BLOCK - 1) / BLOCK;                  // bins per thread in the bin scan
    __shared__ float bins[NB];
    __shared__ int s_d, s_min_nonempty;
    __shared__ float s_above, s_bin;

    const float* x = logits + static_cast<size_t>(blockIdx.x) * V;
    float m, total;
    if (ONLINE) {
        MS p{-INFINITY, 0.0f};
        for (int i = threadIdx.x; i < V; i += BLOCK) p = ms_merge(p, MS{x[i], 1.0f});
        p = block_ms(p);
        m = p.m;
        total = p.s;                                              // __expf rescaling: tiny rounding difference vs e_of
    } else {
        float mm = -INFINITY;
        for (int i = threadIdx.x; i < V; i += BLOCK) mm = fmaxf(mm, x[i]);
        m = block_max(mm);
        float s = 0.0f;
        for (int i = threadIdx.x; i < V; i += BLOCK) s += e_of(x[i], m);
        total = block_sum(s);
    }
    const float need = top_p * total;

    unsigned prefix = 0, pmask = 0;
    float mass_above = 0.0f, mass_set = total;
    int hi_bit = 32;
    while (hi_bit > 0) {
        const int w  = (DB < hi_bit) ? DB : hi_bit;
        const int sh = hi_bit - w;
        const unsigned dmask = (1u << w) - 1u;
        for (int j = threadIdx.x; j < NB; j += BLOCK) bins[j] = 0.0f;
        if (threadIdx.x == 0) { s_d = -1; s_min_nonempty = INT_MAX; }
        __syncthreads();

        // (1) mass histogram of the current digit
        for (int i = threadIdx.x; i < V; i += BLOCK) {
            const float e = e_of(x[i], m);
            const unsigned bits = __float_as_uint(e);
            if ((bits & pmask) == prefix) atomicAdd(&bins[(bits >> sh) & dmask], e);
        }
        __syncthreads();

        // (2) scan of the bins from the high digit down (thread t owns digits NB-1-t*K ... down)
        float mine = 0.0f;
        #pragma unroll
        for (int q = 0; q < K; ++q) { const int d = NB - 1 - (threadIdx.x * K + q); if (d >= 0) mine += bins[d]; }
        float tot;
        const float excl = block_excl_sum(mine, tot);
        const float need_here = need - mass_above;
        float run = excl;
        #pragma unroll
        for (int q = 0; q < K; ++q) {
            const int d = NB - 1 - (threadIdx.x * K + q);
            if (d < 0) break;
            const float bd = bins[d];
            if (bd > 0.0f) {
                atomicMin(&s_min_nonempty, d);
                if (run < need_here && run + bd >= need_here) s_d = d;
            }
            run += bd;
        }
        __syncthreads();
        if (threadIdx.x == 0 && s_d < 0) s_d = s_min_nonempty;    // rounding fallback: lowest non-empty digit
        __syncthreads();
        const int d = s_d;
        {   // the owner of digit d publishes the mass of the bins above it
            const int owner = (NB - 1 - d) / K;
            if (static_cast<int>(threadIdx.x) == owner) {
                float above = excl;
                for (int q = 0; q < K; ++q) {
                    const int dd = NB - 1 - (threadIdx.x * K + q);
                    if (dd == d) break;
                    above += bins[dd];
                }
                s_above = above;
                s_bin = bins[d];
            }
        }
        __syncthreads();
        mass_above += s_above;
        mass_set = mass_above + s_bin;
        prefix |= static_cast<unsigned>(d) << sh;
        pmask  |= dmask << sh;
        hi_bit = sh;
        __syncthreads();
    }

    const unsigned b = prefix;
    const int tok = block_find_first(V, u[blockIdx.x] * mass_set, true,
        [&](int i) { const float e = e_of(x[i], m); return __float_as_uint(e) >= b ? e : 0.0f; }, nullptr);
    if (threadIdx.x == 0) tokens[blockIdx.x] = tok;
}


// ============================================================
// HOST: DATA, REFERENCES, TIMING
// ============================================================

static void make_logits(std::vector<float>& a, float sigma, uint32_t seed)
{
    uint32_t s = seed;
    auto unif = [&]() { s = s * 1664525u + 1013904223u; return ((s >> 8) + 0.5f) * (1.0f / 16777216.0f); };
    for (size_t i = 0; i < a.size(); i += 2) {
        const float r = std::sqrt(-2.0f * std::log(unif())), t = 6.2831853f * unif();
        a[i] = sigma * r * std::cos(t);
        if (i + 1 < a.size()) a[i + 1] = sigma * r * std::sin(t);
    }
}

// Acceptable tokens for one row under one ORDER convention, with tolerance on
// top_p and on the target (GPU float sums vs CPU double sums).
struct RowRef { std::set<int> sorted_ok, index_ok; int nucleus; };

static RowRef cpu_row(const float* x, int V, double top_p, double u)
{
    RowRef r;
    double m = -1e300;
    for (int i = 0; i < V; ++i) m = std::max(m, static_cast<double>(x[i]));
    std::vector<double> e(V);
    double total = 0;
    for (int i = 0; i < V; ++i) { e[i] = std::exp(x[i] - m); total += e[i]; }
    std::vector<int> ord(V);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return e[a] > e[b]; });
    std::vector<double> cdf(V);
    double run = 0;
    for (int j = 0; j < V; ++j) { run += e[ord[j]]; cdf[j] = run; }

    const double eps = 2e-4;
    for (double pf : {top_p * (1 - eps), top_p, std::min(1.0, top_p * (1 + eps))}) {
        const int k = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), pf * total) - cdf.begin());
        const int kk = std::min(k, V - 1);
        if (pf == top_p) r.nucleus = kk + 1;
        const double mass_k = cdf[kk];
        const double lo = (u - eps) * mass_k, hi = (u + eps) * mass_k;
        // sorted order
        for (int j = 0; j <= kk; ++j) {
            const double before = j ? cdf[j - 1] : 0.0;
            if (before > hi) break;
            if (cdf[j] >= lo) r.sorted_ok.insert(ord[j]);
        }
        // index order over { e_i >= e[ord[kk]] }
        const double tau = e[ord[kk]];
        double mass_s = 0;
        for (int i = 0; i < V; ++i) if (e[i] >= tau) mass_s += e[i];
        const double lo2 = (u - eps) * mass_s, hi2 = (u + eps) * mass_s;
        double c = 0;
        for (int i = 0; i < V; ++i) {
            if (e[i] < tau) continue;
            const double before = c;
            c += e[i];
            if (before > hi2) break;
            if (c >= lo2) r.index_ok.insert(i);
        }
    }
    return r;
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
    const int iterations = one_ms > 50.0f ? 2 : (one_ms > 5.0f ? 10 : 50);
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


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int B = 64;                                              // batch (rows)
    const int V = 128256;                                          // Llama-3 vocabulary
    const float TOP_P = 0.9f;
    const float SIGMA[2] = {1.0f, 4.0f};                           // strategy 7: flat vs peaked
    const char* DIST[2]  = {"flat (sigma 1)", "peaked (sigma 4)"};

    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s, %d SMs\n", prop.name, numSMs);
    std::printf("B = %d rows, V = %d, top_p = %.2f\n\n", B, V, TOP_P);

    const size_t BV = static_cast<size_t>(B) * V;
    std::vector<float> h_logits[2];
    std::vector<float> h_u(B);
    {
        uint32_t s = 999u;
        for (auto& x : h_u) { s = s * 1664525u + 1013904223u; x = ((s >> 8) + 0.5f) * (1.0f / 16777216.0f); }
    }
    std::vector<RowRef> ref[2];
    for (int k = 0; k < 2; ++k) {
        h_logits[k].resize(BV);
        make_logits(h_logits[k], SIGMA[k], 31u + k);
        for (int r = 0; r < B; ++r) ref[k].push_back(cpu_row(h_logits[k].data() + static_cast<size_t>(r) * V, V, TOP_P, h_u[r]));
    }

    float *d_logits, *d_keys, *d_keys2, *d_totals, *d_u;
    int *d_ids, *d_ids2, *d_tokens, *d_seg;
    CUDA_CHECK(cudaMalloc(&d_logits, BV * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_keys,   BV * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_keys2,  BV * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids,    BV * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_ids2,   BV * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_totals, B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u,      B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tokens, B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_seg,    (B + 1) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), B * sizeof(float), cudaMemcpyHostToDevice));
    {
        std::vector<int> seg(B + 1);
        for (int r = 0; r <= B; ++r) seg[r] = r * V;
        CUDA_CHECK(cudaMemcpy(d_seg, seg.data(), (B + 1) * sizeof(int), cudaMemcpyHostToDevice));
    }
    size_t sort_bytes = 0;
    CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairsDescending(nullptr, sort_bytes, d_keys, d_keys2, d_ids, d_ids2,
                                                                  static_cast<int>(BV), B, d_seg, d_seg + 1));
    void* d_sort = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sort, sort_bytes));

    // rows = how many rows to process (B, or 1 for strategy 8)
    auto s1 = [&](int rows) { topp_sequential<<<(rows + 63) / 64, 64>>>(d_logits, rows, V, TOP_P, d_u, d_tokens); };
    auto sorted_pipeline = [&](int rows, bool early) {
        softmax_rows<<<rows, BLOCK>>>(d_logits, V, d_keys, d_ids, d_totals);
        size_t b = sort_bytes;
        CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairsDescending(d_sort, b, d_keys, d_keys2, d_ids, d_ids2,
                                                                      rows * V, rows, d_seg, d_seg + 1));
        if (early) sample_sorted<true ><<<rows, BLOCK>>>(d_keys2, d_ids2, V, d_totals, TOP_P, d_u, d_tokens);
        else       sample_sorted<false><<<rows, BLOCK>>>(d_keys2, d_ids2, V, d_totals, TOP_P, d_u, d_tokens);
    };
    auto s2 = [&](int rows) { sorted_pipeline(rows, false); };
    auto s3 = [&](int rows) { sorted_pipeline(rows, true); };
    auto s4 = [&](int rows) { topp_bisect<<<rows, BLOCK>>>(d_logits, V, TOP_P, d_u, d_tokens); };
    auto s5 = [&](int rows) { topp_radix<8,  false><<<rows, BLOCK>>>(d_logits, V, TOP_P, d_u, d_tokens); };
    auto s6 = [&](int rows) { topp_radix<11, true ><<<rows, BLOCK>>>(d_logits, V, TOP_P, d_u, d_tokens); };

    struct Strategy { const char* name; const char* reads; bool sorted_order; std::function<void(int)> run; };
    const std::vector<Strategy> strategies = {
        {"1. One thread per row (sequential)",        "~33",      false, s1},
        {"2. softmax | seg. sort | full cumsum",      "sort",     true,  s2},
        {"3. + early exit at the nucleus",            "sort",     true,  s3},
        {"4. Sort-free bisection on float bits",      "~33",      false, s4},
        {"5. Sort-free radix select (4 x 8 bits)",    "7",        false, s5},
        {"6. + online softmax, 3 x 11 bits",          "5",        false, s6},
    };

    std::vector<int> h_tok(B);
    auto check = [&](int k, int rows, bool sorted_order) {
        CUDA_CHECK(cudaMemcpy(h_tok.data(), d_tokens, rows * sizeof(int), cudaMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) {
            const auto& ok = sorted_order ? ref[k][r].sorted_ok : ref[k][r].index_ok;
            if (!ok.count(h_tok[r])) return false;
        }
        return true;
    };

    int nuc[2] = {0, 0};
    for (int k = 0; k < 2; ++k) { long long s = 0; for (auto& rr : ref[k]) s += rr.nucleus; nuc[k] = static_cast<int>(s / B); }

    bool all_ok = true;
    std::printf("%-42s %-8s %-6s | %-25s | %-25s\n", "Strategy", "reads", "order", DIST[0], DIST[1]);
    std::printf("%-42s %-8s %-6s | %-25s | %-25s\n", "", "of row", "", "", "");
    std::printf("%-42s %-8s %-6s | avg nucleus = %-11d | avg nucleus = %-11d\n", "", "", "", nuc[0], nuc[1]);
    std::printf("%s\n", std::string(116, '-').c_str());
    for (const Strategy& st : strategies) {
        std::printf("%-42s %-8s %-6s", st.name, st.reads, st.sorted_order ? "sorted" : "index");
        for (int k = 0; k < 2; ++k) {
            CUDA_CHECK(cudaMemcpy(d_logits, h_logits[k].data(), BV * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_tokens, 0xff, B * sizeof(int)));
            st.run(B);
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            const bool ok = check(k, B, st.sorted_order);
            all_ok = all_ok && ok;
            const float ms = benchmark([&]() { st.run(B); });
            std::printf(" | %9.3f ms %6.1f us/row %s", ms, ms * 1e3f / B, ok ? "OK" : "!!");
        }
        std::printf("\n");
    }

    // ---------------- 8. Batch sweep: B = 64 vs B = 1 (peaked logits) ----------------
    std::printf("\n8. Batch sweep (peaked): one block per row -> at B = 1 only ONE SM of %d works.\n", numSMs);
    std::printf("%-42s | %14s | %14s | %s\n", "", "B=64 us/row", "B=1 us/row", "B=1 / B=64 per row");
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits[1].data(), BV * sizeof(float), cudaMemcpyHostToDevice));
    for (const Strategy& st : strategies) {
        const float t64 = benchmark([&]() { st.run(B); }) * 1e3f / B;
        st.run(1);
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool ok = check(1, 1, st.sorted_order);
        all_ok = all_ok && ok;
        const float t1 = benchmark([&]() { st.run(1); }) * 1e3f;
        std::printf("%-42s | %14.1f | %14.1f | %6.1fx %s\n", st.name, t64, t1, t1 / t64, ok ? "OK" : "!!");
    }

    std::printf("\n'order' = which inverse-CDF order the sample uses; both are exact samples of the nucleus\n"
                "distribution, so each is validated against its own CPU reference (with a 2e-4 tolerance).\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_logits)); CUDA_CHECK(cudaFree(d_keys)); CUDA_CHECK(cudaFree(d_keys2));
    CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_ids2)); CUDA_CHECK(cudaFree(d_totals));
    CUDA_CHECK(cudaFree(d_u)); CUDA_CHECK(cudaFree(d_tokens)); CUDA_CHECK(cudaFree(d_seg)); CUDA_CHECK(cudaFree(d_sort));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — TOP-P (NUCLEUS) SAMPLING
// ============================================================================
//
//  #  | Strategy                      | Finds the threshold by      | Row reads    | Extra memory      | Use when
//  ---+-------------------------------+-----------------------------+--------------+-------------------+---------------------------
//  1  | one thread per row            | sequential bisection        | ~33          | none              | reference
//  2  | softmax | sort | full cumsum  | FULL SORT of V per row      | sort (~8-10) | 4 x B x V words   | matches PyTorch / HF code
//  3  | + early exit                  | full sort                   | sort + tiny  | 4 x B x V words   | sorted order needed (top-k too)
//  4  | sort-free bisection           | ~30 block reductions        | ~33 (L2)     | none              | simple sort-free baseline
//  5  | radix select, 4 x 8 bits      | mass histogram + bin scan   | 7            | 1 KB smem         | sort-free default
//  6  | + online softmax, 3 x 11 bits | same, fewer passes          | 5            | 8 KB smem         | BEST here
//  7  | distribution sweep            | —                           | —            | —                 | nucleus size: flat vs peaked
//  8  | batch sweep (B=1)             | —                           | —            | —                 | decoding at batch 1: split rows
//
//  THE LESSONS (what top-p sampling adds):
//    1. You need ONE THRESHOLD, not an order: SELECT, don't SORT.
//    2. Sampling is order-free: any fixed order of the nucleus gives an
//       exact sample, so scan in index order and skip the permutation.
//    3. Radix select = histogram of MASS per digit + a scan of the bins:
//       the Histogram -> CDF file, applied 3-4 times on the float bits.
//    4. Never materialize probabilities: e_i = exp(x_i - max) recomputed per
//       pass is cheaper than writing and re-reading a probs array.
//    5. One block per row fails at small batch (B = 1 is normal in decoding):
//       production kernels split a row across several blocks, or use
//       rejection sampling with pivots (FlashInfer's sorting-free kernels).
// ============================================================================
