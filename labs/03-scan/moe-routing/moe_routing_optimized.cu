// ============================================================================
//  MoE TOKEN ROUTING (DISPATCH / PERMUTE / COMBINE) — OPTIMIZATION STRATEGIES
// ============================================================================
//  A Mixture-of-Experts layer (DeepSeek-V3: E = 256 experts, top-K = 8):
//    1. ROUTE     : router logits [T, E] -> top-K experts per token + weights
//    2. COUNT     : tokens per expert                     (HISTOGRAM)
//    3. OFFSETS   : exclusive scan of the counts           (SCAN)
//    4. DISPATCH  : sorted_ids = assignments grouped by expert (a = t*K + k)
//                   inv[a]     = where assignment a went  (for the combine)
//    5. PERMUTE   : Xp[p] = X[token of sorted_ids[p]]      (the big data move)
//    6. EXPERTS   : one grouped GEMM over the contiguous expert segments
//    7. COMBINE   : out[t] = sum_k w[t,k] * Y[inv[t*K+k]]  (un-permute)
//
//  Steps 2-4 are a COUNTING SORT by expert id: one radix-sort pass with
//  E bins (the Radix Sort file), and step 4's offsets are the CSR row_ptr
//  of a (expert x assignment) matrix (the CSR file).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo moe_routing_optimized.cu -o moe
//  Run:     ./moe
//
//  What is NEW:
//
//    1. GEMM-ALIGNED SEGMENTS (vLLM's moe_align_block_size): the grouped
//       GEMM processes BM = 64 rows per tile, and every tile must belong to
//       ONE expert. So each expert's count is padded up to a multiple of BM,
//       the scan runs on the PADDED counts, padding slots get a sentinel id,
//       and a tile -> expert map is written for the GEMM.
//
//    2. DETERMINISM: atomic cursors put the tokens of one expert in a random
//       order every run (the GEMM result per row is the same, but the
//       float sums in a scatter-add combine are not). The stable ranking
//       from the radix sort file (match_any + per-warp counts) gives the
//       same order every run at nearly the same cost.
//
//    3. THE ROUTING IS TINY, THE PERMUTE IS HUGE: routing touches T*K ints
//       (~0.5 MB); the permute moves T*K*H floats (~256 MB). Routing is
//       latency / launch bound; permute and combine are bandwidth bound.
//
//    4. GATHER vs SCATTER for the permute: gathering per destination row reads
//       X[t] K times; scattering per token reads X[t] ONCE into registers and
//       writes it K times.
//
//  Strategy list:
//   BASIC
//     1. One thread: top-k, count, scan, stable dispatch (sequential)
//     2. top-k | global atomic count | CUB scan | atomic-cursor scatter (non-deterministic)
//     3. top-k | CUB radix SortPairs by expert (8 bits) | offsets from segment starts
//   ADVANCED
//     4. top-k | tile histograms (digit-major) | CUB scan | STABLE ranked scatter
//     5. + GEMM alignment: padded counts, sentinels, tile -> expert map (vLLM style)
//     6. + fused top-k and tile histogram in one kernel
//   COMBINED
//     7. Permute: (a) scalar gather, (b) float4 gather, (c) float4 scatter per token
//     8. Combine: (a) gather per token (deterministic), (b) atomic scatter-add
//     9. Load-imbalance sweep: uniform router vs hot experts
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

constexpr int E   = 256;                        // experts
constexpr int K   = 8;                          // experts per token
constexpr int EPL = E / 32;                     // router logits per lane (warp per token)
constexpr int BM  = 64;                         // grouped-GEMM tile rows
constexpr int BLOCK = 256;
constexpr int WARPS = BLOCK / 32;
constexpr int TOK_PER_TILE = BLOCK;             // tokens per routing tile
constexpr int TILE_A = TOK_PER_TILE * K;        // assignments per tile (2048)
constexpr int ITEMS  = TILE_A / BLOCK;          // assignments per thread in the scatter (8)
constexpr unsigned FULL_MASK = 0xffffffffu;

static_assert(E % 32 == 0 && E <= 1024, "E must be a multiple of 32");
static_assert(K <= 32, "K <= 32");


// ============================================================
// TOP-K ROUTER (one warp per token)
// ============================================================
// Lane L holds logits L, L+32, ... (coalesced load). K rounds of a warp
// ARGMAX (ties -> smaller expert id); the winner's owner lane removes it.
// Weights = softmax over the K selected logits (Mixtral style).
//   FUSED = true: the selected experts are also counted into a shared
//   per-tile histogram and written digit-major: tilecnt[e * tiles + tile].

__device__ __forceinline__ void warp_argmax(float& v, int& idx)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(FULL_MASK, v, o);
        const int   oi = __shfl_xor_sync(FULL_MASK, idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
}

template <bool FUSED>
__global__ void __launch_bounds__(BLOCK)
topk_route(const float* __restrict__ logits, int T, int* __restrict__ ids, float* __restrict__ w,
           int* __restrict__ tilecnt, int tiles)
{
    __shared__ int s_cnt[E];
    if (FUSED) { for (int e = threadIdx.x; e < E; e += BLOCK) s_cnt[e] = 0; __syncthreads(); }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    for (int i = 0; i < TOK_PER_TILE / WARPS; ++i) {
        const int t = blockIdx.x * TOK_PER_TILE + warp * (TOK_PER_TILE / WARPS) + i;
        if (t >= T) break;                                        // warp-uniform
        float v[EPL];
        #pragma unroll
        for (int j = 0; j < EPL; ++j) v[j] = logits[static_cast<size_t>(t) * E + lane + 32 * j];

        int sel_id = 0; float sel_v = 0.0f, top = 0.0f;           // lane k keeps the k-th selection
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            float bv = -INFINITY; int bi = INT_MAX;
            #pragma unroll
            for (int j = 0; j < EPL; ++j) {
                const int id = lane + 32 * j;
                if (v[j] > bv || (v[j] == bv && id < bi)) { bv = v[j]; bi = id; }
            }
            warp_argmax(bv, bi);
            #pragma unroll
            for (int j = 0; j < EPL; ++j) if (lane + 32 * j == bi) v[j] = -INFINITY;
            if (k == 0) top = bv;
            if (lane == k) { sel_id = bi; sel_v = bv; }
        }
        const float ex = (lane < K) ? expf(sel_v - top) : 0.0f;
        float s = ex;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL_MASK, s, o);
        if (lane < K) {
            ids[t * K + lane] = sel_id;
            w[t * K + lane]   = ex / s;
            if (FUSED) atomicAdd(&s_cnt[sel_id], 1);
        }
    }
    if (FUSED) {
        __syncthreads();
        for (int e = threadIdx.x; e < E; e += BLOCK) tilecnt[e * tiles + blockIdx.x] = s_cnt[e];
    }
}


// ============================================================
// 1. ONE THREAD, SEQUENTIAL
// ============================================================

__global__ void route_sequential(const float* __restrict__ logits, int T, int* __restrict__ ids, float* __restrict__ w,
                                 int* __restrict__ offsets, int* __restrict__ sorted, int* __restrict__ inv)
{
    int cursor[E];
    for (int e = 0; e < E; ++e) cursor[e] = 0;
    for (int t = 0; t < T; ++t) {
        const float* x = logits + static_cast<size_t>(t) * E;
        float sv[K]; int si[K];
        for (int k = 0; k < K; ++k) {
            float bv = -INFINITY; int bi = INT_MAX;
            for (int e = 0; e < E; ++e) {
                bool used = false;
                for (int q = 0; q < k; ++q) used |= (si[q] == e);
                if (!used && (x[e] > bv || (x[e] == bv && e < bi))) { bv = x[e]; bi = e; }
            }
            sv[k] = bv; si[k] = bi;
        }
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += expf(sv[k] - sv[0]);
        for (int k = 0; k < K; ++k) { ids[t * K + k] = si[k]; w[t * K + k] = expf(sv[k] - sv[0]) / s; cursor[si[k]]++; }
    }
    int run = 0;
    for (int e = 0; e < E; ++e) { offsets[e] = run; run += cursor[e]; cursor[e] = offsets[e]; }
    offsets[E] = run;
    for (int a = 0; a < T * K; ++a) { const int p = cursor[ids[a]]++; sorted[p] = a; inv[a] = p; }
}


// ============================================================
// 2. GLOBAL ATOMIC COUNT | CUB SCAN | ATOMIC-CURSOR SCATTER
// ============================================================
// How it works: counts[e] += 1 per assignment (global atomics), CUB
//   ExclusiveSum -> offsets, then pos = offsets[e] + atomicAdd(&cursor[e], 1).
// Advantages: simplest parallel version.
// Disadvantages: the ORDER inside an expert segment changes every run
//   (non-deterministic); global atomics on 256 counters (hot experts!).

__global__ void __launch_bounds__(BLOCK)
count_global(const int* __restrict__ ids, int n, int* __restrict__ counts)
{
    for (int a = blockIdx.x * BLOCK + threadIdx.x; a < n; a += BLOCK * gridDim.x) atomicAdd(&counts[ids[a]], 1);
}

__global__ void __launch_bounds__(BLOCK)
scatter_atomic(const int* __restrict__ ids, int n, const int* __restrict__ offsets, int* __restrict__ cursor,
               int* __restrict__ sorted, int* __restrict__ inv)
{
    for (int a = blockIdx.x * BLOCK + threadIdx.x; a < n; a += BLOCK * gridDim.x) {
        const int e = ids[a];
        const int p = offsets[e] + atomicAdd(&cursor[e], 1);
        sorted[p] = a;
        inv[a] = p;
    }
}


// ============================================================
// 3. CUB RADIX SORT BY EXPERT + OFFSETS FROM SEGMENT STARTS
// ============================================================
// How it works: SortPairs(keys = expert ids, values = 0..n-1) on the low
//   8 bits only (end_bit = log2 E): stable, so it IS the dispatch order.
//   offsets: every segment start p fills offsets for the experts between
//   the previous key and its own key (empty experts included) — the CSR
//   file's row_ptr_from_starts. inv[sorted[p]] = p in the same kernel.
// Advantages: deterministic, library sort.
// Disadvantages: a general sort (multiple internal kernels, temp storage)
//   for what is ONE counting-sort pass.

__global__ void __launch_bounds__(BLOCK)
offsets_from_sorted(const int* __restrict__ keys, const int* __restrict__ sorted, int n,
                    int* __restrict__ offsets, int* __restrict__ inv)
{
    for (int p = blockIdx.x * BLOCK + threadIdx.x; p < n; p += BLOCK * gridDim.x) {
        const int e = keys[p];
        const int prev = (p > 0) ? keys[p - 1] : -1;
        for (int x = prev + 1; x <= e; ++x) offsets[x] = p;
        if (p == n - 1) for (int x = e + 1; x <= E; ++x) offsets[x] = n;
        inv[sorted[p]] = p;
    }
}


// ============================================================
// 4 / 5 / 6. TILE HISTOGRAMS -> SCAN -> (ALIGN) -> STABLE RANKED SCATTER
// ============================================================
// tile_hist: per tile of 2048 assignments, a shared histogram of E bins,
//   written DIGIT-MAJOR: tilecnt[e * tiles + tile] (Radix Sort file).
// CUB ExclusiveSum over E * tiles (+1): base[e * tiles + tile] = where the
//   tile's tokens of expert e start; base[e * tiles] = offsets[e].
// align<PAD>: one block of E threads:
//   cnt[e]    = base[(e+1)*tiles] - base[e*tiles]
//   PAD=false: offsets[e] = base[e*tiles]
//   PAD=true : padded = roundup(cnt, BM); block scan -> poff[e];
//              sentinels in the padding slots; tile_expert[] for the GEMM.
// stable_scatter<PAD>: ITEMS rounds of 256 assignments (striped -> rounds
//   keep the original order). In each round, __match_any_sync groups the
//   lanes with the same expert; rank = s_run[e] (earlier rounds)
//   + counts of earlier warps + popc(peers below me). Deterministic.

__global__ void __launch_bounds__(BLOCK)
tile_hist(const int* __restrict__ ids, int n, int* __restrict__ tilecnt, int tiles)
{
    __shared__ int s_cnt[E];
    for (int e = threadIdx.x; e < E; e += BLOCK) s_cnt[e] = 0;
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int a = blockIdx.x * TILE_A + j * BLOCK + threadIdx.x;
        if (a < n) atomicAdd(&s_cnt[ids[a]], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += BLOCK) tilecnt[e * tiles + blockIdx.x] = s_cnt[e];
}

__device__ __forceinline__ int block_excl_scan_int(int v, int& total)
{
    __shared__ int ws[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    int incl = v;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(FULL_MASK, incl, d); if (lane >= d) incl += t; }
    if (lane == 31) ws[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        int x = (lane < nw) ? ws[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(FULL_MASK, x, d); if (lane >= d) x += t; }
        ws[lane] = x;
    }
    __syncthreads();
    const int r = incl - v + ((warp > 0) ? ws[warp - 1] : 0);
    total = ws[nw - 1];
    __syncthreads();
    return r;
}

template <bool PAD>
__global__ void align_offsets(const int* __restrict__ base, int tiles, int n,
                              int* __restrict__ offsets, int* __restrict__ poff,
                              int* __restrict__ sorted, int* __restrict__ tile_expert)
{
    const int e = threadIdx.x;                                    // blockDim.x == E
    const int start = base[e * tiles];
    const int cnt = ((e + 1 < E) ? base[(e + 1) * tiles] : n) - start;
    offsets[e] = start;
    if (e == E - 1) offsets[E] = n;
    if (!PAD) return;
    const int padded = (cnt + BM - 1) / BM * BM;
    int total;
    const int p0 = block_excl_scan_int(padded, total);
    poff[e] = p0;
    if (e == E - 1) poff[E] = total;
    for (int p = p0 + cnt; p < p0 + padded; ++p) sorted[p] = n;             // sentinel = "no token"
    for (int tt = p0 / BM; tt < (p0 + padded) / BM; ++tt) tile_expert[tt] = e;
}

template <bool PAD>
__global__ void __launch_bounds__(BLOCK)
stable_scatter(const int* __restrict__ ids, int n, const int* __restrict__ base, int tiles,
               const int* __restrict__ offsets, const int* __restrict__ poff,
               int* __restrict__ sorted, int* __restrict__ inv)
{
    __shared__ int s_run[E];
    __shared__ int s_wc[WARPS][E];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned lt_mask = (1u << lane) - 1u;
    for (int e = threadIdx.x; e < E; e += BLOCK) s_run[e] = 0;

    for (int j = 0; j < ITEMS; ++j) {
        for (int q = threadIdx.x; q < WARPS * E; q += BLOCK) (&s_wc[0][0])[q] = 0;
        __syncthreads();
        const int a = blockIdx.x * TILE_A + j * BLOCK + threadIdx.x;
        const bool valid = a < n;
        const int e = valid ? ids[a] : -1;
        const unsigned peers = __match_any_sync(FULL_MASK, e);
        const int rank_w = __popc(peers & lt_mask);
        if (valid && lane == __ffs(static_cast<int>(peers)) - 1) s_wc[warp][e] = __popc(peers);
        __syncthreads();
        if (valid) {
            int r = s_run[e] + rank_w;
            for (int q = 0; q < warp; ++q) r += s_wc[q][e];
            int p = base[e * tiles + blockIdx.x] + r;
            if (PAD) p = p - offsets[e] + poff[e];
            sorted[p] = a;
            inv[a] = p;
        }
        __syncthreads();
        for (int x = threadIdx.x; x < E; x += BLOCK) {
            int c = 0;
            #pragma unroll
            for (int q = 0; q < WARPS; ++q) c += s_wc[q][x];
            s_run[x] += c;
        }
        __syncthreads();
    }
}


// ============================================================
// 7. PERMUTE (dispatch the hidden states)
// ============================================================
// (a) scalar gather : thread per float, row p reads X[token(p)]
// (b) float4 gather : warp per destination row, 16 B per lane access
// (c) float4 scatter: warp per TOKEN: read X[t] once into registers,
//     write it to the K rows inv[t*K + k]  (reads X once instead of K times)
// Padding rows are skipped (the GEMM ignores their results).

__global__ void __launch_bounds__(BLOCK)
permute_gather_scalar(const float* __restrict__ X, const int* __restrict__ sorted, int rows, int n, int H,
                      float* __restrict__ Xp)
{
    const long long total = static_cast<long long>(rows) * H;
    for (long long q = blockIdx.x * static_cast<long long>(BLOCK) + threadIdx.x; q < total;
         q += static_cast<long long>(BLOCK) * gridDim.x) {
        const int p = static_cast<int>(q / H), h = static_cast<int>(q % H);
        const int a = sorted[p];
        if (a < n) Xp[q] = X[static_cast<size_t>(a / K) * H + h];
    }
}

__global__ void __launch_bounds__(BLOCK)
permute_gather_vec(const float* __restrict__ X, const int* __restrict__ sorted, int rows, int n, int H,
                   float* __restrict__ Xp)
{
    const int lane = threadIdx.x & 31;
    const int H4 = H / 4;
    for (int p = (blockIdx.x * BLOCK + threadIdx.x) >> 5; p < rows; p += (BLOCK * gridDim.x) >> 5) {
        const int a = sorted[p];
        if (a >= n) continue;                                     // warp-uniform
        const float4* src = reinterpret_cast<const float4*>(X + static_cast<size_t>(a / K) * H);
        float4* dst = reinterpret_cast<float4*>(Xp + static_cast<size_t>(p) * H);
        for (int h = lane; h < H4; h += 32) dst[h] = src[h];
    }
}

template <int H4_PER_LANE>
__global__ void __launch_bounds__(BLOCK)
permute_scatter_vec(const float* __restrict__ X, const int* __restrict__ inv, int T, int H, float* __restrict__ Xp)
{
    const int lane = threadIdx.x & 31;
    for (int t = (blockIdx.x * BLOCK + threadIdx.x) >> 5; t < T; t += (BLOCK * gridDim.x) >> 5) {
        const float4* src = reinterpret_cast<const float4*>(X + static_cast<size_t>(t) * H);
        float4 r[H4_PER_LANE];
        #pragma unroll
        for (int q = 0; q < H4_PER_LANE; ++q) r[q] = src[lane + 32 * q];
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            float4* dst = reinterpret_cast<float4*>(Xp + static_cast<size_t>(inv[t * K + k]) * H);
            #pragma unroll
            for (int q = 0; q < H4_PER_LANE; ++q) dst[lane + 32 * q] = r[q];
        }
    }
}


// ============================================================
// 8. COMBINE (un-permute + weighted sum)
// ============================================================
// Stand-in expert: Y[p] = Xp[p] * (e + 1) (applied inside the combine).
// (a) gather per token: out[t] = sum_k w * (e+1) * Xp[inv[t*K+k]]
//     — fixed summation order -> deterministic; reads K rows, writes 1.
// (b) atomic scatter-add per expert row: atomicAdd(out[t], w*(e+1)*Xp[p])
//     — order of float additions varies -> bitwise non-deterministic;
//     needs a zeroed output and H atomics per row.

template <int H4_PER_LANE>
__global__ void __launch_bounds__(BLOCK)
combine_gather(const float* __restrict__ Xp, const int* __restrict__ inv, const int* __restrict__ ids,
               const float* __restrict__ w, int T, int H, float* __restrict__ out)
{
    const int lane = threadIdx.x & 31;
    for (int t = (blockIdx.x * BLOCK + threadIdx.x) >> 5; t < T; t += (BLOCK * gridDim.x) >> 5) {
        float4 acc[H4_PER_LANE];
        #pragma unroll
        for (int q = 0; q < H4_PER_LANE; ++q) acc[q] = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            const int a = t * K + k;
            const float s = w[a] * static_cast<float>(ids[a] + 1);
            const float4* y = reinterpret_cast<const float4*>(Xp + static_cast<size_t>(inv[a]) * H);
            #pragma unroll
            for (int q = 0; q < H4_PER_LANE; ++q) {
                const float4 v = y[lane + 32 * q];
                acc[q].x += s * v.x; acc[q].y += s * v.y; acc[q].z += s * v.z; acc[q].w += s * v.w;
            }
        }
        float4* o = reinterpret_cast<float4*>(out + static_cast<size_t>(t) * H);
        #pragma unroll
        for (int q = 0; q < H4_PER_LANE; ++q) o[lane + 32 * q] = acc[q];
    }
}

__global__ void __launch_bounds__(BLOCK)
combine_atomic(const float* __restrict__ Xp, const int* __restrict__ sorted, const int* __restrict__ ids,
               const float* __restrict__ w, int rows, int n, int H, float* __restrict__ out)
{
    const int lane = threadIdx.x & 31;
    for (int p = (blockIdx.x * BLOCK + threadIdx.x) >> 5; p < rows; p += (BLOCK * gridDim.x) >> 5) {
        const int a = sorted[p];
        if (a >= n) continue;
        const float s = w[a] * static_cast<float>(ids[a] + 1);
        const float* y = Xp + static_cast<size_t>(p) * H;
        float* o = out + static_cast<size_t>(a / K) * H;
        for (int h = lane; h < H; h += 32) atomicAdd(&o[h], s * y[h]);
    }
}


// ============================================================
// HOST: DATA, CPU REFERENCE, TIMING
// ============================================================

static void make_logits(std::vector<float>& a, int T, bool hot, uint32_t seed)
{
    uint32_t s = seed;
    auto unif = [&]() { s = s * 1664525u + 1013904223u; return ((s >> 8) + 0.5f) * (1.0f / 16777216.0f); };
    for (int t = 0; t < T; ++t)
        for (int e = 0; e < E; ++e) {
            const float g = std::sqrt(-2.0f * std::log(unif())) * std::cos(6.2831853f * unif());
            a[static_cast<size_t>(t) * E + e] = g + ((hot && e < 8) ? 2.0f : 0.0f);   // 8 hot experts
        }
}

struct Ref {
    std::vector<int> ids, offsets, sorted, poff, sorted_pad, tile_expert;
    std::vector<float> w;
};

static Ref cpu_route(const std::vector<float>& logits, int T)
{
    Ref r;
    const int n = T * K;
    r.ids.resize(n); r.w.resize(n);
    std::vector<int> idx(E);
    for (int t = 0; t < T; ++t) {
        const float* x = logits.data() + static_cast<size_t>(t) * E;
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                          [&](int a, int b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
        double s = 0;
        for (int k = 0; k < K; ++k) s += std::exp(static_cast<double>(x[idx[k]]) - x[idx[0]]);
        for (int k = 0; k < K; ++k) {
            r.ids[t * K + k] = idx[k];
            r.w[t * K + k] = static_cast<float>(std::exp(static_cast<double>(x[idx[k]]) - x[idx[0]]) / s);
        }
    }
    std::vector<int> cnt(E, 0);
    for (int e : r.ids) cnt[e]++;
    r.offsets.assign(E + 1, 0);
    r.poff.assign(E + 1, 0);
    for (int e = 0; e < E; ++e) {
        r.offsets[e + 1] = r.offsets[e] + cnt[e];
        r.poff[e + 1] = r.poff[e] + (cnt[e] + BM - 1) / BM * BM;
    }
    r.sorted.resize(n);
    r.sorted_pad.assign(r.poff[E], n);
    std::vector<int> cur(r.offsets.begin(), r.offsets.end() - 1), curp(r.poff.begin(), r.poff.end() - 1);
    for (int a = 0; a < n; ++a) { r.sorted[cur[r.ids[a]]++] = a; r.sorted_pad[curp[r.ids[a]]++] = a; }
    r.tile_expert.resize(r.poff[E] / BM);
    for (int e = 0; e < E; ++e) for (int tt = r.poff[e] / BM; tt < r.poff[e + 1] / BM; ++tt) r.tile_expert[tt] = e;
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
    const int iterations = one_ms > 50.0f ? 2 : (one_ms > 5.0f ? 10 : 100);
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
    const int T = 16384;                                           // tokens (a prefill chunk)
    const int H = 512;                                             // hidden size used for permute / combine
    constexpr int H4_PER_LANE = 512 / 4 / 32;                      // = 4
    const int n = T * K;                                           // assignments
    const int tiles = (T + TOK_PER_TILE - 1) / TOK_PER_TILE;
    const int max_rows = n + E * (BM - 1);

    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s, %d SMs\n", prop.name, numSMs);
    std::printf("T = %d tokens, E = %d experts, top-K = %d, BM = %d, H = %d\n\n", T, E, K, BM, H);

    // ---------------- Data + references ----------------
    std::vector<float> h_logits[2];
    Ref ref[2];
    const char* DIST[2] = {"uniform router", "8 hot experts"};
    for (int k = 0; k < 2; ++k) {
        h_logits[k].resize(static_cast<size_t>(T) * E);
        make_logits(h_logits[k], T, k == 1, 77u + k);
        ref[k] = cpu_route(h_logits[k], T);
    }

    // ---------------- Device buffers ----------------
    float *d_logits, *d_w;
    int *d_ids, *d_counts, *d_offsets, *d_cursor, *d_sorted, *d_inv, *d_keys, *d_iota, *d_tilecnt, *d_base, *d_poff, *d_tile_expert;
    CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(T) * E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w,      n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids,    n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_counts, (E + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_offsets,(E + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cursor, E * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_sorted, max_rows * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_inv,    n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_keys,   n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_iota,   n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tilecnt,(E * tiles + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_base,   (E * tiles + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_poff,   (E + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tile_expert, (max_rows / BM + 1) * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_tilecnt, 0, (E * tiles + 1) * sizeof(int)));   // the last entry stays 0
    {
        std::vector<int> io(n);
        std::iota(io.begin(), io.end(), 0);
        CUDA_CHECK(cudaMemcpy(d_iota, io.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    }
    int ebits = 0;
    while ((1 << ebits) < E) ++ebits;

    size_t b1 = 0, b2 = 0, b3 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b1, d_counts, d_offsets, E + 1));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b2, d_tilecnt, d_base, E * tiles + 1));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, b3, d_ids, d_keys, d_iota, d_sorted, n, 0, ebits));
    const size_t cub_bytes = std::max(b1, std::max(b2, b3));
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    const int G = numSMs * 8;

    // ---------------- Routing pipelines ----------------
    auto topk = [&]() { topk_route<false><<<tiles, BLOCK>>>(d_logits, T, d_ids, d_w, nullptr, tiles); };
    auto s1 = [&]() { route_sequential<<<1, 1>>>(d_logits, T, d_ids, d_w, d_offsets, d_sorted, d_inv); };
    auto s2 = [&]() {
        topk();
        CUDA_CHECK(cudaMemsetAsync(d_counts, 0, (E + 1) * sizeof(int)));
        count_global<<<G, BLOCK>>>(d_ids, n, d_counts);
        size_t b = cub_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub, b, d_counts, d_offsets, E + 1));
        CUDA_CHECK(cudaMemsetAsync(d_cursor, 0, E * sizeof(int)));
        scatter_atomic<<<G, BLOCK>>>(d_ids, n, d_offsets, d_cursor, d_sorted, d_inv);
    };
    auto s3 = [&]() {
        topk();
        size_t b = cub_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_cub, b, d_ids, d_keys, d_iota, d_sorted, n, 0, ebits));
        offsets_from_sorted<<<G, BLOCK>>>(d_keys, d_sorted, n, d_offsets, d_inv);
    };
    auto scan_tiles = [&]() {
        size_t b = cub_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub, b, d_tilecnt, d_base, E * tiles + 1));
    };
    auto s4 = [&]() {
        topk();
        tile_hist<<<tiles, BLOCK>>>(d_ids, n, d_tilecnt, tiles);
        scan_tiles();
        align_offsets<false><<<1, E>>>(d_base, tiles, n, d_offsets, d_poff, d_sorted, d_tile_expert);
        stable_scatter<false><<<tiles, BLOCK>>>(d_ids, n, d_base, tiles, d_offsets, d_poff, d_sorted, d_inv);
    };
    auto s5 = [&]() {
        topk();
        tile_hist<<<tiles, BLOCK>>>(d_ids, n, d_tilecnt, tiles);
        scan_tiles();
        align_offsets<true><<<1, E>>>(d_base, tiles, n, d_offsets, d_poff, d_sorted, d_tile_expert);
        stable_scatter<true><<<tiles, BLOCK>>>(d_ids, n, d_base, tiles, d_offsets, d_poff, d_sorted, d_inv);
    };
    auto s6 = [&]() {
        topk_route<true><<<tiles, BLOCK>>>(d_logits, T, d_ids, d_w, d_tilecnt, tiles);
        scan_tiles();
        align_offsets<true><<<1, E>>>(d_base, tiles, n, d_offsets, d_poff, d_sorted, d_tile_expert);
        stable_scatter<true><<<tiles, BLOCK>>>(d_ids, n, d_base, tiles, d_offsets, d_poff, d_sorted, d_inv);
    };

    enum Order { STABLE, ANY_ORDER, STABLE_PADDED };
    struct Strategy { const char* name; int launches; Order order; std::function<void()> run; };
    const std::vector<Strategy> strategies = {
        {"1. One thread, sequential",                     1, STABLE,        s1},
        {"2. atomic count | scan | atomic cursors",       6, ANY_ORDER,     s2},
        {"3. CUB radix sort by expert | seg. starts",     3, STABLE,        s3},
        {"4. tile hist | scan | stable ranked scatter",   5, STABLE,        s4},
        {"5. + GEMM alignment (padded, tile->expert)",    5, STABLE_PADDED, s5},
        {"6. + fused top-k and tile histogram",           4, STABLE_PADDED, s6},
    };

    // ---------------- Validation ----------------
    std::vector<int> h_ids(n), h_off(E + 1), h_sorted(max_rows), h_inv(n), h_poff(E + 1), h_te(max_rows / BM + 1);
    std::vector<float> h_w(n);
    auto check = [&](int k, Order order) {
        const Ref& R = ref[k];
        CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids, n * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_w.data(), d_w, n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_off.data(), d_offsets, (E + 1) * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_inv.data(), d_inv, n * sizeof(int), cudaMemcpyDeviceToHost));
        if (h_ids != R.ids || h_off != R.offsets) return false;
        for (int a = 0; a < n; ++a) if (std::fabs(h_w[a] - R.w[a]) > 1e-5f) return false;
        int rows = n;
        if (order == STABLE_PADDED) {
            CUDA_CHECK(cudaMemcpy(h_poff.data(), d_poff, (E + 1) * sizeof(int), cudaMemcpyDeviceToHost));
            if (h_poff != R.poff) return false;
            rows = R.poff[E];
            CUDA_CHECK(cudaMemcpy(h_te.data(), d_tile_expert, (rows / BM) * sizeof(int), cudaMemcpyDeviceToHost));
            if (!std::equal(R.tile_expert.begin(), R.tile_expert.end(), h_te.begin())) return false;
        }
        CUDA_CHECK(cudaMemcpy(h_sorted.data(), d_sorted, rows * sizeof(int), cudaMemcpyDeviceToHost));
        for (int a = 0; a < n; ++a) if (h_sorted[h_inv[a]] != a) return false;
        if (order == STABLE)        return std::equal(R.sorted.begin(), R.sorted.end(), h_sorted.begin());
        if (order == STABLE_PADDED) return std::equal(R.sorted_pad.begin(), R.sorted_pad.end(), h_sorted.begin());
        for (int e = 0; e < E; ++e) {                              // ANY_ORDER: same set per expert
            std::sort(h_sorted.begin() + R.offsets[e], h_sorted.begin() + R.offsets[e + 1]);
            if (!std::equal(h_sorted.begin() + R.offsets[e], h_sorted.begin() + R.offsets[e + 1], R.sorted.begin() + R.offsets[e]))
                return false;
        }
        return true;
    };

    // ---------------- Routing table (strategy 9 = columns) ----------------
    bool all_ok = true;
    std::printf("%-46s %8s %-8s | %-22s | %-22s\n", "Routing strategy", "launches", "order", DIST[0], DIST[1]);
    std::printf("%s\n", std::string(116, '-').c_str());
    for (const Strategy& st : strategies) {
        std::printf("%-46s %8d %-8s", st.name, st.launches,
                    st.order == ANY_ORDER ? "random" : (st.order == STABLE ? "stable" : "padded"));
        for (int k = 0; k < 2; ++k) {
            CUDA_CHECK(cudaMemcpy(d_logits, h_logits[k].data(), static_cast<size_t>(T) * E * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_sorted, 0xff, max_rows * sizeof(int)));
            st.run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            const bool ok = check(k, st.order);
            all_ok = all_ok && ok;
            const float ms = benchmark(st.run);
            std::printf(" | %10.1f us %8s", ms * 1e3f, ok ? "OK" : "!!");
        }
        std::printf("\n");
    }
    for (int k = 0; k < 2; ++k) {
        int mx = 0;
        for (int e = 0; e < E; ++e) mx = std::max(mx, ref[k].offsets[e + 1] - ref[k].offsets[e]);
        std::printf("   %-16s: busiest expert %6d tokens (mean %d), padding overhead %.1f%%\n", DIST[k], mx, n / E,
                    100.0 * (ref[k].poff[E] - n) / n);
    }

    // ---------------- 7 / 8. Permute + combine (uniform router, strategy 6 routing) ----------------
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits[0].data(), static_cast<size_t>(T) * E * sizeof(float), cudaMemcpyHostToDevice));
    s6();
    CUDA_CHECK(cudaDeviceSynchronize());
    const int rows = ref[0].poff[E];

    std::vector<float> h_X(static_cast<size_t>(T) * H);
    {
        uint32_t s = 5u;
        for (auto& x : h_X) { s = s * 1664525u + 1013904223u; x = ((s >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f; }
    }
    float *d_X, *d_Xp, *d_out;
    CUDA_CHECK(cudaMalloc(&d_X,   static_cast<size_t>(T) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Xp,  static_cast<size_t>(max_rows) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(T) * H * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), static_cast<size_t>(T) * H * sizeof(float), cudaMemcpyHostToDevice));

    // CPU reference for the combine: out[t] = X[t] * sum_k w * (e+1)
    std::vector<float> ref_out(static_cast<size_t>(T) * H);
    for (int t = 0; t < T; ++t) {
        double sc = 0;
        for (int k = 0; k < K; ++k) sc += static_cast<double>(ref[0].w[t * K + k]) * (ref[0].ids[t * K + k] + 1);
        for (int h = 0; h < H; ++h) ref_out[static_cast<size_t>(t) * H + h] = static_cast<float>(h_X[static_cast<size_t>(t) * H + h] * sc);
    }

    const double perm_bytes = (static_cast<double>(T) + n) * H * 4.0;     // read X once (ideal) + write T*K rows
    std::printf("\n7. Permute (%d rows incl. padding, %.0f MB written)\n", rows, n * H * 4.0 / 1e6);
    struct Op { const char* name; std::function<void()> run; };
    const std::vector<Op> perms = {
        {"7a. scalar gather (thread per float)",  [&]() { permute_gather_scalar<<<G * 4, BLOCK>>>(d_X, d_sorted, rows, n, H, d_Xp); }},
        {"7b. float4 gather (warp per row)",      [&]() { permute_gather_vec<<<G * 4, BLOCK>>>(d_X, d_sorted, rows, n, H, d_Xp); }},
        {"7c. float4 scatter (warp per token)",   [&]() { permute_scatter_vec<H4_PER_LANE><<<G * 4, BLOCK>>>(d_X, d_inv, T, H, d_Xp); }},
    };
    for (const Op& op : perms) {
        CUDA_CHECK(cudaMemset(d_Xp, 0, static_cast<size_t>(max_rows) * H * sizeof(float)));
        op.run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        // check every real row: Xp[inv[a]] == X[a / K]
        std::vector<float> full(static_cast<size_t>(rows) * H);
        CUDA_CHECK(cudaMemcpy(full.data(), d_Xp, full.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_inv.data(), d_inv, n * sizeof(int), cudaMemcpyDeviceToHost));
        bool ok = true;
        for (int a = 0; a < n && ok; ++a)
            ok = std::memcmp(&full[static_cast<size_t>(h_inv[a]) * H], &h_X[static_cast<size_t>(a / K) * H], H * sizeof(float)) == 0;
        all_ok = all_ok && ok;
        const float ms = benchmark(op.run);
        std::printf("   %-40s %9.3f ms %8.1f GB/s  %s\n", op.name, ms, perm_bytes / (ms * 1e-3) / 1e9, ok ? "OK" : "!!");
    }

    const double comb_bytes = (static_cast<double>(n) + T) * H * 4.0;     // read T*K rows + write T rows
    std::printf("\n8. Combine (stand-in expert Y = Xp * (e+1), weighted sum back to tokens)\n");
    const std::vector<Op> combs = {
        {"8a. gather per token (deterministic)", [&]() { combine_gather<H4_PER_LANE><<<G * 4, BLOCK>>>(d_Xp, d_inv, d_ids, d_w, T, H, d_out); }},
        {"8b. atomic scatter-add per row",       [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_out, 0, static_cast<size_t>(T) * H * sizeof(float)));
            combine_atomic<<<G * 4, BLOCK>>>(d_Xp, d_sorted, d_ids, d_w, rows, n, H, d_out); }},
    };
    std::vector<float> h_out(static_cast<size_t>(T) * H), first(static_cast<size_t>(T) * H);
    for (const Op& op : combs) {
        op.run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(first.data(), d_out, first.size() * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = true;
        for (size_t i = 0; i < first.size() && ok; ++i)
            ok = std::fabs(first[i] - ref_out[i]) <= 1e-4f * (1.0f + std::fabs(ref_out[i]));
        all_ok = all_ok && ok;
        const float ms = benchmark(op.run);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const bool same_bits = std::memcmp(h_out.data(), first.data(), h_out.size() * sizeof(float)) == 0;
        std::printf("   %-40s %9.3f ms %8.1f GB/s  %s  bitwise-repeatable: %s\n", op.name, ms,
                    comb_bytes / (ms * 1e-3) / 1e9, ok ? "OK" : "!!", same_bits ? "yes" : "NO");
    }

    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_logits)); CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_offsets)); CUDA_CHECK(cudaFree(d_cursor)); CUDA_CHECK(cudaFree(d_sorted)); CUDA_CHECK(cudaFree(d_inv));
    CUDA_CHECK(cudaFree(d_keys)); CUDA_CHECK(cudaFree(d_iota)); CUDA_CHECK(cudaFree(d_tilecnt)); CUDA_CHECK(cudaFree(d_base));
    CUDA_CHECK(cudaFree(d_poff)); CUDA_CHECK(cudaFree(d_tile_expert)); CUDA_CHECK(cudaFree(d_cub));
    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Xp)); CUDA_CHECK(cudaFree(d_out));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — MoE TOKEN ROUTING
// ============================================================================
//
//  #   | Strategy                        | Count            | Order in expert | GEMM-aligned | Launches | Use when
//  ----+---------------------------------+------------------+-----------------+--------------+----------+--------------------------
//  1   | sequential                      | one thread       | stable          | no           | 1        | reference
//  2   | atomic count + atomic cursors   | global atomics   | RANDOM          | no           | 6        | quick prototype only
//  3   | CUB radix sort by expert        | inside the sort  | stable          | no           | 3        | simple + deterministic
//  4   | tile hist + scan + ranked scat. | shared, per tile | stable          | no           | 5        | one counting-sort pass
//  5   | + padding / tile->expert map    | shared, per tile | stable          | YES (BM=64)  | 5        | feeding a grouped GEMM
//  6   | + fused top-k & histogram       | in the router    | stable          | YES          | 4        | DEFAULT
//  7a  | permute: scalar gather          | —                | —               | —            | 1        | never
//  7b  | permute: float4 gather          | —                | —               | —            | 1        | rows are independent
//  7c  | permute: float4 scatter / token | —                | —               | —            | 1        | read X once (best)
//  8a  | combine: gather per token       | —                | —               | —            | 1        | DEFAULT (deterministic)
//  8b  | combine: atomic scatter-add     | —                | —               | —            | 2        | when fused into the GEMM epilogue
//  9   | load-imbalance sweep            | —                | —               | —            | —        | hot experts: contention + skew
//
//  THE LESSONS (what MoE routing adds):
//    1. Dispatch = ONE counting-sort pass by expert id: histogram -> scan ->
//       ranked scatter. A general sort is overkill for 256 keys.
//    2. Pad every expert segment to the GEMM tile (BM) and emit a
//       tile -> expert map: the scan runs on the PADDED counts.
//    3. Atomic cursors = non-deterministic order; stable ranking costs
//       about the same and makes runs reproducible.
//    4. Routing is latency-bound (tiny data, many launches): fuse top-k with
//       the counting; permute / combine are bandwidth-bound: float4, read
//       each token row once (scatter), keep the combine a gather.
//    5. Hot experts: atomic contention in the count, and one huge segment
//       that load-imbalances the grouped GEMM (capacity factors / token
//       dropping exist for this reason).
// ============================================================================
