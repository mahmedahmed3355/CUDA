// ============================================================================
//  TOP-K SELECTION — OPTIMIZATION STRATEGIES
// ============================================================================
//  Find the k largest values (and their indices), sorted. Sorting everything
//  is O(N log N) or 4 radix passes of N pairs; top-k only needs the k-th
//  value (a SELECTION problem) plus a sort of k elements.
//    A. Batched: 256 rows of 128,256 logits (Llama-3 vocabulary), k = 50:
//       top-k sampling in LLM decoding, beam search, retrieval re-ranking.
//    B. One large array: 64M floats, k = 1,024.
//  Floats are mapped to order-preserving uint32 (see key-encoding) so radix
//  techniques apply.
//
//  RADIX SELECT: find the k-th largest key one 8-bit digit at a time, from
//  the most significant: histogram the candidates' current digit, walk the
//  histogram from the top until k is reached -> that digit is fixed; only
//  keys with the same prefix stay candidates. 4 passes give the exact
//  threshold T; then keep keys > T plus the needed number of keys == T.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo srt_top_k_optimized.cu -o srt_topk
//  Run:     ./srt_topk
//
//  Strategy list:
//   A. BATCHED ROWS
//     1. Full sort of every row: CUB DeviceSegmentedSort::SortPairsDescending, keep the first k
//     2. CUB DeviceSegmentedRadixSort::SortPairsDescending (block per row), keep the first k
//     3. Two-stage tiles: block sorts each 4,096-element tile descending and keeps its top k,
//        then a second block per row sorts the 32 x k candidates
//     4. Radix select per row (block per row): 4 histogram passes find the threshold, one
//        filtering pass collects the k elements, a block sorts them
//   B. ONE LARGE ARRAY
//     5a. Full CUB radix SortPairsDescending, keep k
//     5b. Device-wide radix select: 4 grid-wide histogram passes (shared-memory privatized),
//         digit chosen on the host, one compaction pass, CUB sort of k pairs
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

constexpr int ROWS = 256, V = 128256, K = 50;
constexpr int TB = 256, TI = 16, TTILE = TB * TI;                 // stage-1 tile: 4,096
constexpr int NTILES = (V + TTILE - 1) / TTILE;                    // 32
constexpr int CAND = NTILES * K;                                   // 1,600 candidates per row
constexpr int SB = 256, SI = 8;                                    // stage-2: 2,048 slots
constexpr int RB = 1024;                                           // radix-select block

__host__ __device__ __forceinline__ unsigned enc(float f)
{
    unsigned b;
#ifdef __CUDA_ARCH__
    b = __float_as_uint(f);
#else
    std::memcpy(&b, &f, 4);
#endif
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}


// ============================================================
// 1 / 2. FULL SEGMENTED SORT, THEN THE FIRST K
// ============================================================

__global__ void t_iota_rows(int* __restrict__ idx)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<size_t>(ROWS) * V) idx[i] = static_cast<int>(i % V);
}

__global__ void t_take_k(const float* __restrict__ sv, const int* __restrict__ si, float* __restrict__ ov, int* __restrict__ oi)
{
    const int r = blockIdx.x, j = threadIdx.x;
    if (j < K) { ov[r * K + j] = sv[static_cast<size_t>(r) * V + j]; oi[r * K + j] = si[static_cast<size_t>(r) * V + j]; }
}


// ============================================================
// 3. TWO-STAGE TILES
// ============================================================
// Stage 1: block (tile, row) sorts 4,096 (key, index) pairs descending with
//   cub::BlockRadixSort and writes its first K pairs as candidates.
// Stage 2: block per row sorts the 1,600 candidates (padded to 2,048) and
//   writes the first K.
// Idea: the global top-k is contained in the union of the tiles' top-k.
// Advantages: no global sort; every block works on chip.
// Disadvantages: stage 1 still fully sorts every tile (more work than needed).

__global__ void __launch_bounds__(TB)
t_tile_topk(const float* __restrict__ logits, unsigned* __restrict__ ck, int* __restrict__ ci)
{
    using Sort = cub::BlockRadixSort<unsigned, TB, TI, int>;
    __shared__ typename Sort::TempStorage tmp;
    const int tile = blockIdx.x, r = blockIdx.y;
    unsigned key[TI];
    int idx[TI];
    #pragma unroll
    for (int q = 0; q < TI; ++q) {
        const int c = tile * TTILE + threadIdx.x * TI + q;
        key[q] = c < V ? enc(logits[static_cast<size_t>(r) * V + c]) : 0u;
        idx[q] = c < V ? c : -1;
    }
    Sort(tmp).SortDescending(key, idx);
    #pragma unroll
    for (int q = 0; q < TI; ++q) {
        const int rank = threadIdx.x * TI + q;                    // blocked output
        if (rank < K) { ck[(static_cast<size_t>(r) * NTILES + tile) * K + rank] = key[q]; ci[(static_cast<size_t>(r) * NTILES + tile) * K + rank] = idx[q]; }
    }
}

__global__ void __launch_bounds__(SB)
t_merge_candidates(const unsigned* __restrict__ ck, const int* __restrict__ ci, const float* __restrict__ logits,
                   float* __restrict__ ov, int* __restrict__ oi)
{
    using Sort = cub::BlockRadixSort<unsigned, SB, SI, int>;
    __shared__ typename Sort::TempStorage tmp;
    const int r = blockIdx.x;
    unsigned key[SI];
    int idx[SI];
    #pragma unroll
    for (int q = 0; q < SI; ++q) {
        const int c = threadIdx.x * SI + q;
        key[q] = c < CAND ? ck[static_cast<size_t>(r) * CAND + c] : 0u;
        idx[q] = c < CAND ? ci[static_cast<size_t>(r) * CAND + c] : -1;
    }
    Sort(tmp).SortDescending(key, idx);
    #pragma unroll
    for (int q = 0; q < SI; ++q) {
        const int rank = threadIdx.x * SI + q;
        if (rank < K) { oi[r * K + rank] = idx[q]; ov[r * K + rank] = logits[static_cast<size_t>(r) * V + idx[q]]; }
    }
}


// ============================================================
// 4. RADIX SELECT PER ROW (block per row)
// ============================================================
// Passes for shift = 24, 16, 8, 0: shared histogram of digit (key >> shift)
//   & 255 over keys whose higher digits equal the prefix found so far;
//   thread 0 walks digits from 255 down, finds the digit where the running
//   count reaches the remaining k, fixes it in the prefix.
// Collect: keys > T go to the output (atomic slot), keys == T fill the
//   remaining slots (first come). Then a 64-slot bitonic sort in shared
//   memory orders the K results (value desc, index asc).
// Advantages: reads the row 5 times but never sorts it; no global memory
//   besides the row and the K outputs.

__global__ void __launch_bounds__(RB)
t_radix_select(const float* __restrict__ logits, float* __restrict__ ov, int* __restrict__ oi)
{
    __shared__ int hist[256];
    __shared__ unsigned prefix, mask;
    __shared__ int need, n_gt, n_eq;
    __shared__ unsigned sk[64];
    __shared__ int si[64];
    const int r = blockIdx.x;
    const float* row = logits + static_cast<size_t>(r) * V;
    if (threadIdx.x == 0) { prefix = 0; mask = 0; need = K; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int d = threadIdx.x; d < 256; d += RB) hist[d] = 0;
        __syncthreads();
        const unsigned p = prefix, m = mask;
        for (int c = threadIdx.x; c < V; c += RB) {
            const unsigned u = enc(row[c]);
            if ((u & m) == p) atomicAdd(&hist[(u >> shift) & 255u], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int above = 0, d = 255;
            for (; d > 0; --d) { if (above + hist[d] >= need) break; above += hist[d]; }
            need -= above;
            prefix |= static_cast<unsigned>(d) << shift;
            mask |= 255u << shift;
        }
        __syncthreads();
    }
    const unsigned T = prefix;
    if (threadIdx.x == 0) { n_gt = 0; n_eq = 0; }
    for (int q = threadIdx.x; q < 64; q += RB) { sk[q] = 0u; si[q] = 0x7fffffff; }
    __syncthreads();
    const int eq_slots = need, gt_slots = K - need;
    for (int c = threadIdx.x; c < V; c += RB) {
        const unsigned u = enc(row[c]);
        if (u > T) { const int p = atomicAdd(&n_gt, 1); sk[p] = u; si[p] = c; }
        else if (u == T) { const int p = atomicAdd(&n_eq, 1); if (p < eq_slots) { sk[gt_slots + p] = u; si[gt_slots + p] = c; } }
    }
    __syncthreads();
    // bitonic sort of 64 slots: key descending, index ascending
    for (int k = 2; k <= 64; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (threadIdx.x < 32) {
                const int i = 2 * j * (threadIdx.x / j) + threadIdx.x % j, l = i + j;
                const bool first_desc = (i & k) == 0;
                const bool i_before_l = sk[i] > sk[l] || (sk[i] == sk[l] && si[i] < si[l]);
                if (i_before_l != first_desc) { const unsigned tk = sk[i]; sk[i] = sk[l]; sk[l] = tk; const int ti = si[i]; si[i] = si[l]; si[l] = ti; }
            }
            __syncthreads();
        }
    if (threadIdx.x < K) { oi[r * K + threadIdx.x] = si[threadIdx.x]; ov[r * K + threadIdx.x] = row[si[threadIdx.x]]; }
}


// ============================================================
// 5b. DEVICE-WIDE RADIX SELECT (one large array)
// ============================================================

__global__ void __launch_bounds__(256)
d_hist(const float* __restrict__ x, int n, unsigned prefix, unsigned mask, int shift, int* __restrict__ ghist)
{
    __shared__ int h[256];
    h[threadIdx.x] = 0;
    __syncthreads();
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const unsigned u = enc(x[i]);
        if ((u & mask) == prefix) atomicAdd(&h[(u >> shift) & 255u], 1);
    }
    __syncthreads();
    if (h[threadIdx.x]) atomicAdd(&ghist[threadIdx.x], h[threadIdx.x]);
}

__global__ void __launch_bounds__(256)
d_collect(const float* __restrict__ x, int n, unsigned T, int eq_slots, int gt_slots, float* __restrict__ ov, int* __restrict__ oi, int* __restrict__ cnt)
{
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const unsigned u = enc(x[i]);
        if (u > T) { const int p = atomicAdd(&cnt[0], 1); ov[p] = x[i]; oi[p] = i; }
        else if (u == T) { const int p = atomicAdd(&cnt[1], 1); if (p < eq_slots) { ov[gt_slots + p] = x[i]; oi[gt_slots + p] = i; } }
    }
}


// ============================================================
// HOST
// ============================================================

template <typename Launcher>
static float benchmark(Launcher launch)
{
    cudaEvent_t a{}, b{};
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    launch(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(a));
    for (int i = 0; i < 5; ++i) launch();
    CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b)); CUDA_CHECK(cudaGetLastError());
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
    return ms / 5;
}

int main()
{
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    const size_t NL = static_cast<size_t>(ROWS) * V;
    std::printf("GPU: %s. A: %d rows x %d logits, k = %d. B: 64M floats, k = 1024.\n\n", prop.name, ROWS, V, K);

    std::vector<float> h(NL);
    uint32_t s = 33u;
    for (auto& x : h) { s = s * 1664525u + 1013904223u; const double u1 = ((s >> 8) + 0.5) / 16777216.0; s = s * 1664525u + 1013904223u; const double u2 = (s >> 8) / 16777216.0;
                        x = static_cast<float>(3.0 * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307 * u2)); }
    // reference: top-K values per row, descending
    std::vector<float> ref(static_cast<size_t>(ROWS) * K);
    for (int r = 0; r < ROWS; ++r) {
        std::vector<float> row(h.begin() + static_cast<size_t>(r) * V, h.begin() + static_cast<size_t>(r + 1) * V);
        std::partial_sort(row.begin(), row.begin() + K, row.end(), std::greater<float>());
        std::copy(row.begin(), row.begin() + K, ref.begin() + static_cast<size_t>(r) * K);
    }

    float *d_x, *d_sv, *d_ov;
    int *d_idx, *d_si, *d_oi, *d_off, *d_ci;
    unsigned* d_ck;
    CUDA_CHECK(cudaMalloc(&d_x, NL * 4)); CUDA_CHECK(cudaMalloc(&d_sv, NL * 4)); CUDA_CHECK(cudaMalloc(&d_idx, NL * 4)); CUDA_CHECK(cudaMalloc(&d_si, NL * 4));
    CUDA_CHECK(cudaMalloc(&d_ov, ROWS * K * 4)); CUDA_CHECK(cudaMalloc(&d_oi, ROWS * K * 4)); CUDA_CHECK(cudaMalloc(&d_off, (ROWS + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_ck, static_cast<size_t>(ROWS) * CAND * 4)); CUDA_CHECK(cudaMalloc(&d_ci, static_cast<size_t>(ROWS) * CAND * 4));
    CUDA_CHECK(cudaMemcpy(d_x, h.data(), NL * 4, cudaMemcpyHostToDevice));
    std::vector<int> off(ROWS + 1);
    for (int r = 0; r <= ROWS; ++r) off[r] = r * V;
    CUDA_CHECK(cudaMemcpy(d_off, off.data(), (ROWS + 1) * 4, cudaMemcpyHostToDevice));
    size_t b1 = 0, b2 = 0;
    CUDA_CHECK(cub::DeviceSegmentedSort::SortPairsDescending(nullptr, b1, d_x, d_sv, d_idx, d_si, static_cast<int>(NL), ROWS, d_off, d_off + 1));
    CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairsDescending(nullptr, b2, d_x, d_sv, d_idx, d_si, static_cast<int>(NL), ROWS, d_off, d_off + 1));
    const size_t tmp_bytes = std::max(b1, b2);
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    const unsigned gI = static_cast<unsigned>((NL + 255) / 256);
    const std::vector<std::pair<const char*, std::function<void()>>> st = {
        {"1. Full sort: CUB DeviceSegmentedSort", [&]() {
            t_iota_rows<<<gI, 256>>>(d_idx);
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSegmentedSort::SortPairsDescending(d_tmp, b, d_x, d_sv, d_idx, d_si, static_cast<int>(NL), ROWS, d_off, d_off + 1));
            t_take_k<<<ROWS, 64>>>(d_sv, d_si, d_ov, d_oi); }},
        {"2. Full sort: CUB SegmentedRadixSort", [&]() {
            t_iota_rows<<<gI, 256>>>(d_idx);
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairsDescending(d_tmp, b, d_x, d_sv, d_idx, d_si, static_cast<int>(NL), ROWS, d_off, d_off + 1));
            t_take_k<<<ROWS, 64>>>(d_sv, d_si, d_ov, d_oi); }},
        {"3. Two-stage tiles (tile top-k + merge)", [&]() {
            t_tile_topk<<<dim3(NTILES, ROWS), TB>>>(d_x, d_ck, d_ci);
            t_merge_candidates<<<ROWS, SB>>>(d_ck, d_ci, d_x, d_ov, d_oi); }},
        {"4. Radix select per row (block per row)", [&]() { t_radix_select<<<ROWS, RB>>>(d_x, d_ov, d_oi); }},
    };
    bool all_ok = true;
    std::vector<float> gv(ROWS * K);
    std::vector<int> gi(ROWS * K);
    std::printf("A. Batched top-k\n  %-46s %10s %14s %8s\n", "Strategy", "ms", "Gelem/s", "exact");
    std::printf("  %s\n", std::string(82, '-').c_str());
    for (const auto& [name, run] : st) {
        run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(gv.data(), d_ov, ROWS * K * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gi.data(), d_oi, ROWS * K * 4, cudaMemcpyDeviceToHost));
        bool ok = gv == ref;
        for (int r = 0; r < ROWS && ok; ++r)
            for (int j = 0; j < K && ok; ++j) { const int c = gi[r * K + j]; ok = c >= 0 && c < V && h[static_cast<size_t>(r) * V + c] == gv[r * K + j]; }
        all_ok = all_ok && ok;
        const float ms = benchmark(run);
        std::printf("  %-46s %10.3f %14.2f %8s\n", name, ms, NL / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
    }

    // ---------------- B. one large array ----------------
    {
        const int NB = 1 << 26, KB = 1024;
        std::vector<float> hb(NB);
        for (auto& x : hb) { s = s * 1664525u + 1013904223u; x = static_cast<float>((s >> 8) / 16777216.0 * 100.0 - 50.0); }
        std::vector<float> rb(hb);
        std::partial_sort(rb.begin(), rb.begin() + KB, rb.end(), std::greater<float>());
        rb.resize(KB);
        float *d_b, *d_bs, *d_bv, *d_bv2;
        int *d_bi, *d_bis, *d_bo, *d_bo2, *d_cnt, *d_gh;
        CUDA_CHECK(cudaMalloc(&d_b, NB * 4ull)); CUDA_CHECK(cudaMalloc(&d_bs, NB * 4ull)); CUDA_CHECK(cudaMalloc(&d_bi, NB * 4ull)); CUDA_CHECK(cudaMalloc(&d_bis, NB * 4ull));
        CUDA_CHECK(cudaMalloc(&d_bv, KB * 4)); CUDA_CHECK(cudaMalloc(&d_bv2, KB * 4)); CUDA_CHECK(cudaMalloc(&d_bo, KB * 4)); CUDA_CHECK(cudaMalloc(&d_bo2, KB * 4));
        CUDA_CHECK(cudaMalloc(&d_cnt, 8)); CUDA_CHECK(cudaMalloc(&d_gh, 256 * 4));
        CUDA_CHECK(cudaMemcpy(d_b, hb.data(), NB * 4ull, cudaMemcpyHostToDevice));
        std::vector<int> iota(NB);
        std::iota(iota.begin(), iota.end(), 0);
        int* d_iota = nullptr;
        CUDA_CHECK(cudaMalloc(&d_iota, NB * 4ull));
        CUDA_CHECK(cudaMemcpy(d_iota, iota.data(), NB * 4ull, cudaMemcpyHostToDevice));
        size_t c1 = 0, c2 = 0;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(nullptr, c1, d_b, d_bs, d_iota, d_bis, NB));
        CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(nullptr, c2, d_bv, d_bv2, d_bo, d_bo2, KB));
        void* d_ct = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ct, std::max(c1, c2)));
        float* result = nullptr;
        auto full = [&]() { size_t b = c1; CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(d_ct, b, d_b, d_bs, d_iota, d_bis, NB)); result = d_bs; };
        auto select = [&]() {
            unsigned prefix = 0, mask = 0;
            int need = KB;
            std::vector<int> hh(256);
            for (int shift = 24; shift >= 0; shift -= 8) {
                CUDA_CHECK(cudaMemsetAsync(d_gh, 0, 256 * 4));
                d_hist<<<numSMs * 8, 256>>>(d_b, NB, prefix, mask, shift, d_gh);
                CUDA_CHECK(cudaMemcpy(hh.data(), d_gh, 256 * 4, cudaMemcpyDeviceToHost));
                int above = 0, d = 255;
                for (; d > 0; --d) { if (above + hh[d] >= need) break; above += hh[d]; }
                need -= above;
                prefix |= static_cast<unsigned>(d) << shift;
                mask |= 255u << shift;
            }
            CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, 8));
            d_collect<<<numSMs * 8, 256>>>(d_b, NB, prefix, need, KB - need, d_bv, d_bo, d_cnt);
            size_t b = c2; CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(d_ct, b, d_bv, d_bv2, d_bo, d_bo2, KB));
            result = d_bv2;
        };
        std::printf("\nB. One array of %d floats, k = %d\n", NB, KB);
        for (int which = 0; which < 2; ++which) {
            const std::function<void()> run = which == 0 ? std::function<void()>(full) : std::function<void()>(select);
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> g(KB);
            CUDA_CHECK(cudaMemcpy(g.data(), result, KB * 4, cudaMemcpyDeviceToHost));
            const bool ok = g == rb;
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-46s %10.3f %14.2f %8s\n", which == 0 ? "5a. Full CUB radix sort, keep k" : "5b. Device radix select (4 hist passes)",
                        ms, NB / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
        }
        for (void* p : {static_cast<void*>(d_b), static_cast<void*>(d_bs), static_cast<void*>(d_bi), static_cast<void*>(d_bis), static_cast<void*>(d_bv),
                        static_cast<void*>(d_bv2), static_cast<void*>(d_bo), static_cast<void*>(d_bo2), static_cast<void*>(d_cnt), static_cast<void*>(d_gh),
                        static_cast<void*>(d_iota), d_ct})
            CUDA_CHECK(cudaFree(p));
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_sv), static_cast<void*>(d_idx), static_cast<void*>(d_si), static_cast<void*>(d_ov),
                    static_cast<void*>(d_oi), static_cast<void*>(d_off), static_cast<void*>(d_ck), static_cast<void*>(d_ci), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — TOP-K
// ============================================================================
//
//  #   | Strategy                          | Reads of the data       | Sorts               | Use when
//  ----+-----------------------------------+-------------------------+---------------------+-------------------------
//  1   | full segmented sort               | ~4-8 (pairs, all bits)  | all N               | k close to N
//  2   | segmented radix (block per row)   | 4 digit passes          | all N               | baseline
//  3   | two-stage tiles                   | 1 + candidates          | tiles + candidates  | moderate k, simple
//  4   | radix select per row              | 5 (4 hist + collect)    | only k              | DEFAULT batched top-k
//  5a  | full radix sort (large array)     | ~8 passes of pairs      | all N               | k large / need full order
//  5b  | device radix select               | 5                       | only k              | DEFAULT one large array
//
//  THE LESSONS:
//    1. Top-k is selection, not sorting: find the k-th key, then filter and sort k elements.
//    2. Radix select = histogram passes over the digits of the candidates (the histogram pattern).
//    3. Batch independent rows into one launch (block per row).
// ============================================================================
