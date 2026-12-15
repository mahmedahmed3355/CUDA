// ============================================================================
//  SORT-MERGE EQUI-JOIN (MANY-TO-MANY) — OPTIMIZATION STRATEGIES
// ============================================================================
//  SELECT R.i, S.j FROM R JOIN S ON R.key = S.key, both tables sorted by
//  key (8M rows each, duplicates on both sides). Every left row matches a
//  CONTIGUOUS range of S: [lower_bound(key), upper_bound(key)). The join:
//      1. bounds   : the match range of every left row
//      2. counts   : range lengths -> exclusive scan -> output offsets
//      3. expand   : write the (i, j) pairs
//  The output size is data-dependent and can be very skewed: one hot key
//  present 2,000 times on each side produces 4M pairs from 2,000 left rows.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_merge_join_optimized.cu -o mrg_join
//  Run:     ./mrg_join
//
//  Strategy list:
//   BASIC
//     1. Binary-search bounds per left row + thread-per-row expansion
//   ADVANCED
//     2. Merge-based bounds (R is sorted: two merge-path passes give all lower/upper bounds in
//        O(|R| + |S|)) + thread-per-row expansion
//     3. Binary-search bounds + LOAD-BALANCED expansion (thread per OUTPUT pair; its left row found
//        by binary search in the output offsets)
//     4. Hash join: S's runs of equal keys (run-length encoding) inserted in a hash table; R probes it;
//        load-balanced expansion (works for unsorted R too)
//   COMBINED
//     5. Skew sweep: uniform duplicates vs uniform + one hot key (2,000 x 2,000 matches)
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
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

constexpr int NR = 1 << 23, NS = 1 << 23;
constexpr int BLOCK = 256, ITEMS = 8, TILE = BLOCK * ITEMS;
constexpr unsigned EMPTY = 0xffffffffu;

__device__ __forceinline__ int lower_bound_u(const unsigned* a, int n, unsigned x)
{
    int lo = 0, hi = n;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (__ldg(&a[mid]) < x) lo = mid + 1; else hi = mid; }
    return lo;
}
__device__ __forceinline__ int upper_bound_u(const unsigned* a, int n, unsigned x)
{
    int lo = 0, hi = n;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (__ldg(&a[mid]) <= x) lo = mid + 1; else hi = mid; }
    return lo;
}
__host__ __device__ __forceinline__ int merge_path(const unsigned* A, int na, const unsigned* B, int nb, int diag)
{
    int lo = diag - nb > 0 ? diag - nb : 0, hi = diag < na ? diag : na;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (A[mid] <= B[diag - 1 - mid]) lo = mid + 1; else hi = mid; }
    return lo;
}


// ============================================================
// 1 / 3. BINARY-SEARCH BOUNDS
// ============================================================

__global__ void __launch_bounds__(BLOCK)
j_bounds_search(const unsigned* __restrict__ R, const unsigned* __restrict__ S, int* __restrict__ lb, int* __restrict__ cnt)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= NR) return;
    const unsigned k = R[i];
    const int l = lower_bound_u(S, NS, k);
    lb[i] = l;
    cnt[i] = upper_bound_u(S, NS, k) - l;
}


// ============================================================
// 2. MERGE-BASED BOUNDS
// ============================================================
// Merge A and B with A winning ties; whenever an element of the RECORDED
// side is emitted, write how many elements of the other side were taken:
//   lower bounds: A = R (recorded), B = S -> #S < key
//   upper bounds: A = S, B = R (recorded) -> #S <= key
// Two streaming passes replace |R| x 2 x log|S| random loads.

template <bool RECORD_A>
__global__ void __launch_bounds__(BLOCK)
j_merge_rank(const unsigned* __restrict__ A, int na, const unsigned* __restrict__ B, int nb, int* __restrict__ rank)
{
    __shared__ unsigned s_in[TILE];
    __shared__ int range[2];
    const int total = na + nb;
    const int d0 = blockIdx.x * TILE, d1 = min(d0 + TILE, total);
    if (threadIdx.x == 0) { range[0] = merge_path(A, na, B, nb, d0); range[1] = merge_path(A, na, B, nb, d1); }
    __syncthreads();
    const int a0 = range[0], a1 = range[1], b0 = d0 - a0, b1 = d1 - a1;
    const int alen = a1 - a0, blen = b1 - b0, n = alen + blen;
    for (int k = threadIdx.x; k < n; k += BLOCK) s_in[k] = k < alen ? A[a0 + k] : B[b0 + (k - alen)];
    __syncthreads();
    const unsigned* sA = s_in;
    const unsigned* sB = s_in + alen;
    const int diag = min(static_cast<int>(threadIdx.x) * ITEMS, n);
    int i = merge_path(sA, alen, sB, blen, diag), j = diag - i;
    for (int q = 0; q < ITEMS && diag + q < n; ++q) {
        if (j >= blen || (i < alen && sA[i] <= sB[j])) { if (RECORD_A) rank[a0 + i] = b0 + j; ++i; }
        else { if (!RECORD_A) rank[b0 + j] = a0 + i; ++j; }
    }
}

__global__ void __launch_bounds__(BLOCK)
j_count_from_ranks(const int* __restrict__ lb, const int* __restrict__ ub, int* __restrict__ cnt)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < NR) cnt[i] = ub[i] - lb[i];
}


// ============================================================
// EXPANSION
// ============================================================
// Thread per left row: writes its cnt[i] pairs sequentially. A hot left
//   row with 2,000 matches keeps one thread busy while its warp idles.
// Load-balanced: thread per OUTPUT k: row = last i with off[i] <= k
//   (binary search over the offsets), j = lb[row] + (k - off[row]). Every
//   thread writes exactly one pair; consecutive threads write consecutive
//   outputs (coalesced) whatever the skew.

__global__ void __launch_bounds__(BLOCK)
j_expand_rows(const int* __restrict__ lb, const int* __restrict__ cnt, const int* __restrict__ off, int2* __restrict__ out)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= NR) return;
    const int o = off[i], l = lb[i];
    for (int t = 0; t < cnt[i]; ++t) out[o + t] = make_int2(i, l + t);
}

__global__ void __launch_bounds__(BLOCK)
j_expand_balanced(const int* __restrict__ lb, const int* __restrict__ off, int total, int2* __restrict__ out)
{
    for (int k = blockIdx.x * BLOCK + threadIdx.x; k < total; k += gridDim.x * BLOCK) {
        int lo = 0, hi = NR;                                      // last row with off[row] <= k
        while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (__ldg(&off[mid]) <= k) lo = mid; else hi = mid; }
        out[k] = make_int2(lo, __ldg(&lb[lo]) + (k - __ldg(&off[lo])));
    }
}


// ============================================================
// 4. HASH JOIN
// ============================================================
// Build: S's runs (unique key, start, length) from RunLengthEncode +
//   ExclusiveSum; insert run ids into an open-addressing table keyed by
//   the key (atomicCAS). Probe: every left row looks its key up -> (lb,
//   cnt) or (0, 0). No sortedness of R is needed.

__device__ __forceinline__ unsigned hslot(unsigned k, unsigned mask)
{
    k ^= k >> 16; k *= 0x7feb352du; k ^= k >> 15; k *= 0x846ca68bu; k ^= k >> 16;
    return k & mask;
}

__global__ void __launch_bounds__(BLOCK)
j_hash_build(const unsigned* __restrict__ ukey, const int* __restrict__ nruns, unsigned* __restrict__ tk, int* __restrict__ tv, unsigned mask)
{
    const int r = blockIdx.x * BLOCK + threadIdx.x;
    if (r >= *nruns) return;
    const unsigned k = ukey[r];
    for (unsigned s = hslot(k, mask);; s = (s + 1) & mask)
        if (atomicCAS(&tk[s], EMPTY, k) == EMPTY) { tv[s] = r; return; }   // keys are unique: no duplicate check
}

__global__ void __launch_bounds__(BLOCK)
j_hash_probe(const unsigned* __restrict__ R, const unsigned* __restrict__ tk, const int* __restrict__ tv,
             const int* __restrict__ rstart, const int* __restrict__ rlen, unsigned mask, int* __restrict__ lb, int* __restrict__ cnt)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= NR) return;
    const unsigned k = R[i];
    for (unsigned s = hslot(k, mask);; s = (s + 1) & mask) {
        const unsigned t = __ldg(&tk[s]);
        if (t == k) { const int r = __ldg(&tv[s]); lb[i] = rstart[r]; cnt[i] = rlen[r]; return; }
        if (t == EMPTY) { lb[i] = 0; cnt[i] = 0; return; }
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
    std::printf("GPU: %s. R and S: %d rows each, sorted by key.\n\n", prop.name, NR);
    const unsigned TBITS = 24, TSIZE = 1u << TBITS, TMASK = TSIZE - 1;   // hash table for <= 8M runs

    unsigned *d_R, *d_S, *d_uk, *d_tk;
    int *d_lb, *d_ub, *d_cnt, *d_off, *d_rlen, *d_rstart, *d_nruns, *d_tv;
    int2* d_out;
    CUDA_CHECK(cudaMalloc(&d_R, NR * 4ull)); CUDA_CHECK(cudaMalloc(&d_S, NS * 4ull)); CUDA_CHECK(cudaMalloc(&d_uk, NS * 4ull));
    CUDA_CHECK(cudaMalloc(&d_lb, NR * 4ull)); CUDA_CHECK(cudaMalloc(&d_ub, NR * 4ull)); CUDA_CHECK(cudaMalloc(&d_cnt, (NR + 1) * 4ull)); CUDA_CHECK(cudaMalloc(&d_off, (NR + 1) * 4ull));
    CUDA_CHECK(cudaMalloc(&d_rlen, NS * 4ull)); CUDA_CHECK(cudaMalloc(&d_rstart, NS * 4ull)); CUDA_CHECK(cudaMalloc(&d_nruns, 4));
    CUDA_CHECK(cudaMalloc(&d_tk, TSIZE * 4ull)); CUDA_CHECK(cudaMalloc(&d_tv, TSIZE * 4ull));
    const size_t OUT_MAX = 1u << 25;
    CUDA_CHECK(cudaMalloc(&d_out, OUT_MAX * 8));
    size_t b1 = 0, b2 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b1, d_cnt, d_off, NR + 1));
    CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(nullptr, b2, d_S, d_uk, d_rlen, d_nruns, NS));
    const size_t tmp_bytes = std::max(b1, b2);
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    bool all_ok = true;
    uint32_t s = 6u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    for (int skew = 0; skew < 2; ++skew) {
        std::vector<unsigned> R(NR), S(NS);
        const unsigned DOM = 1u << 23;
        for (auto& x : R) x = rnd() % DOM;
        for (auto& x : S) x = rnd() % DOM;
        if (skew) { for (int k = 0; k < 2000; ++k) { R[k] = 777u; S[k] = 777u; } }
        std::sort(R.begin(), R.end()); std::sort(S.begin(), S.end());
        // CPU merge join (left row ascending, then right ascending)
        std::vector<int2> ref;
        for (int i = 0, j = 0; i < NR; ++i) {
            while (j < NS && S[j] < R[i]) ++j;
            for (int t = j; t < NS && S[t] == R[i]; ++t) ref.push_back(make_int2(i, t));
        }
        const int total_ref = static_cast<int>(ref.size());
        CUDA_CHECK(cudaMemcpy(d_R, R.data(), NR * 4ull, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_S, S.data(), NS * 4ull, cudaMemcpyHostToDevice));
        const unsigned g = NR / BLOCK;
        int total = 0;
        auto scan_counts = [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_cnt + NR, 0, 4));
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_cnt, d_off, NR + 1));
            CUDA_CHECK(cudaMemcpy(&total, d_off + NR, 4, cudaMemcpyDeviceToHost));
        };
        auto bounds_search = [&]() { j_bounds_search<<<g, BLOCK>>>(d_R, d_S, d_lb, d_cnt); };
        auto bounds_merge = [&]() {
            const unsigned gm = (NR + NS + TILE - 1) / TILE;
            j_merge_rank<true><<<gm, BLOCK>>>(d_R, NR, d_S, NS, d_lb);     // lower bounds
            j_merge_rank<false><<<gm, BLOCK>>>(d_S, NS, d_R, NR, d_ub);    // upper bounds
            j_count_from_ranks<<<g, BLOCK>>>(d_lb, d_ub, d_cnt);
        };
        auto hash_bounds = [&]() {
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(d_tmp, b, d_S, d_uk, d_rlen, d_nruns, NS));
            b = tmp_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_rlen, d_rstart, NS));
            CUDA_CHECK(cudaMemsetAsync(d_tk, 0xff, TSIZE * 4ull));
            j_hash_build<<<NS / BLOCK, BLOCK>>>(d_uk, d_nruns, d_tk, d_tv, TMASK);
            j_hash_probe<<<g, BLOCK>>>(d_R, d_tk, d_tv, d_rstart, d_rlen, TMASK, d_lb, d_cnt);
        };
        auto expand_rows = [&]() { j_expand_rows<<<g, BLOCK>>>(d_lb, d_cnt, d_off, d_out); };
        auto expand_bal = [&]() { j_expand_balanced<<<numSMs * 16, BLOCK>>>(d_lb, d_off, total, d_out); };
        const std::vector<std::pair<const char*, std::function<void()>>> st = {
            {"1. Binary-search bounds + thread per row", [&]() { bounds_search(); scan_counts(); expand_rows(); }},
            {"2. Merge-based bounds + thread per row",   [&]() { bounds_merge(); scan_counts(); expand_rows(); }},
            {"3. Binary-search bounds + load-balanced",  [&]() { bounds_search(); scan_counts(); expand_bal(); }},
            {"4. Hash join (RLE of S) + load-balanced",  [&]() { hash_bounds(); scan_counts(); expand_bal(); }},
        };
        std::printf("%s: %d output pairs\n", skew ? "SKEWED (one key 2,000 x 2,000)" : "UNIFORM duplicates", total_ref);
        std::printf("  %-44s %10s %14s %8s\n", "Strategy", "ms", "Mpairs/s out", "exact");
        std::printf("  %s\n", std::string(82, '-').c_str());
        std::vector<int2> got;
        for (const auto& [name, run] : st) {
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            bool ok = total == total_ref;
            if (ok) {
                got.resize(total);
                CUDA_CHECK(cudaMemcpy(got.data(), d_out, total * 8ull, cudaMemcpyDeviceToHost));
                ok = std::memcmp(got.data(), ref.data(), total * 8ull) == 0;
            }
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-44s %10.3f %14.0f %8s\n", name, ms, total_ref / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
        }
        std::printf("\n");
    }
    std::printf("5. Skew sweep = the two tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_R), static_cast<void*>(d_S), static_cast<void*>(d_uk), static_cast<void*>(d_tk), static_cast<void*>(d_lb),
                    static_cast<void*>(d_ub), static_cast<void*>(d_cnt), static_cast<void*>(d_off), static_cast<void*>(d_rlen), static_cast<void*>(d_rstart),
                    static_cast<void*>(d_nruns), static_cast<void*>(d_tv), static_cast<void*>(d_out), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — MERGE JOIN
// ============================================================================
//
//  #  | Strategy                          | Bounds                   | Expansion          | Use when
//  ---+-----------------------------------+--------------------------+--------------------+------------------------------
//  1  | binary search + thread per row    | 2 log|S| per left row    | imbalanced on skew | small R, no skew
//  2  | merge bounds + thread per row     | 2 streaming merges       | imbalanced on skew | large sorted R and S
//  3  | binary search + load-balanced     | 2 log|S| per left row    | balanced           | skewed keys
//  4  | hash join + load-balanced         | RLE + hash build/probe   | balanced           | R unsorted or S reused
//
//  THE LESSONS:
//    1. A join is bounds -> counts -> scan -> expand; the expansion must be balanced over OUTPUTS.
//    2. Sorted inputs turn |R| binary searches into one streaming merge.
//    3. Hash join needs no sorted probe side; sort-merge join produces sorted output for free.
// ============================================================================
