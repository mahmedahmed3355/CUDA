// ============================================================================
//  BATCHED SPARSE VECTOR OPERATIONS (MERGE OF INDEX LISTS) — STRATEGIES
// ============================================================================
//  Sparse vectors store sorted (index, value) lists. Two core operations
//  are MERGES of the index lists:
//    dot(a, b) = sum over common indices a_v * b_v     -> intersection
//    a + b     = union of indices, values added where both exist
//  They appear in sparse x sparse products (SpGEMM rows), cosine similarity
//  of TF-IDF / bag-of-words documents, sparse embeddings (SPLADE retrieval),
//  sparse gradient accumulation.
//  Batched: P independent pairs, each pair a small merge.
//    SHORT pairs: 1M pairs, 8..56 nonzeros per vector
//    LONG  pairs: 32K pairs, 256..768 nonzeros per vector
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_sparse_vector_ops_optimized.cu -o mrg_spvec
//  Run:     ./mrg_spvec
//
//  Strategy list:
//   DOT PRODUCT (intersection)
//     1. Thread per pair: sequential two-pointer merge
//     2. Warp per pair: each lane takes elements of a, binary-searches them in b, warp reduction
//     3. Warp per pair, merge path: the merged sequence of the pair is cut into 32 equal pieces,
//        each lane walks its piece with two pointers, warp reduction (balanced inside the pair)
//   SPARSE ADD (union, output in CSR)
//     4. Thread per pair: count pass (two-pointer) -> scan -> write pass
//     5. Warp per pair, merge path: lanes count their pieces -> warp scan for positions -> write
//   COMBINED
//     6. Length sweep: SHORT vs LONG pairs
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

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

constexpr int BLOCK = 256, WPB = BLOCK / 32;
constexpr unsigned FULL_MASK = 0xffffffffu;

struct Batch { const int *aoff, *boff, *ai, *bi; const float *av, *bv; int pairs; };

__device__ __forceinline__ int merge_path_i(const int* A, int na, const int* B, int nb, int diag)
{
    int lo = diag - nb > 0 ? diag - nb : 0, hi = diag < na ? diag : na;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (A[mid] <= B[diag - 1 - mid]) lo = mid + 1; else hi = mid; }
    return lo;
}
__device__ __forceinline__ float warp_sum(float v)
{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(FULL_MASK, v, o);
    return v;
}


// ============================================================
// 1. THREAD PER PAIR (two pointers)
// ============================================================
// Definition: the classic merge loop, advancing the smaller index, adding
//   a product on equal indices.
// Advantages: optimal work, no synchronization.
// Disadvantages: threads of a warp read 32 unrelated lists (uncoalesced);
//   divergent loop lengths; long pairs serialize on one thread.

__global__ void __launch_bounds__(BLOCK)
d_thread(Batch b, float* __restrict__ out)
{
    const int p = blockIdx.x * BLOCK + threadIdx.x;
    if (p >= b.pairs) return;
    int i = b.aoff[p], ie = b.aoff[p + 1], j = b.boff[p], je = b.boff[p + 1];
    float acc = 0.f;
    while (i < ie && j < je) {
        const int x = b.ai[i], y = b.bi[j];
        if (x == y) { acc = fmaf(b.av[i], b.bv[j], acc); ++i; ++j; }
        else if (x < y) ++i; else ++j;
    }
    out[p] = acc;
}


// ============================================================
// 2. WARP PER PAIR, BINARY SEARCH
// ============================================================
// Definition: lane l takes a's elements l, l+32, ...; binary search of the
//   index in b; product if found; warp shuffle reduction.
// Advantages: coalesced reads of a, parallel inside the pair.
// Disadvantages: log|b| loads per element; lanes idle when |a| < 32.

__global__ void __launch_bounds__(BLOCK)
d_warp_search(Batch b, float* __restrict__ out)
{
    const int p = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (p >= b.pairs) return;
    const int a0 = b.aoff[p], a1 = b.aoff[p + 1], b0 = b.boff[p], nb = b.boff[p + 1] - b0;
    float acc = 0.f;
    for (int i = a0 + lane; i < a1; i += 32) {
        const int x = b.ai[i];
        int lo = 0, hi = nb;
        while (lo < hi) { const int mid = (lo + hi) >> 1; if (b.bi[b0 + mid] < x) lo = mid + 1; else hi = mid; }
        if (lo < nb && b.bi[b0 + lo] == x) acc = fmaf(b.av[i], b.bv[b0 + lo], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) out[p] = acc;
}


// ============================================================
// 3 / 5. WARP PER PAIR, MERGE PATH
// ============================================================
// The merged sequence of a pair (length na + nb) is cut into 32 equal
// pieces; lane l finds the start of its piece with a merge-path search and
// walks it with two pointers (a wins ties: an equal pair is "a then b").
// Equal indices: the lane that takes a[i] sees b[j] == a[i] and handles
// the pair (product / one union element); the lane that later takes b[j]
// sees a[i-1] == b[j] and skips it. Every element is examined once.

__global__ void __launch_bounds__(BLOCK)
d_warp_merge(Batch b, float* __restrict__ out)
{
    const int p = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (p >= b.pairs) return;
    const int a0 = b.aoff[p], na = b.aoff[p + 1] - a0, b0 = b.boff[p], nb = b.boff[p + 1] - b0;
    const int* A = b.ai + a0;
    const int* B = b.bi + b0;
    const int L = na + nb, d0 = L * lane / 32, d1 = L * (lane + 1) / 32;
    int i = merge_path_i(A, na, B, nb, d0), j = d0 - i;
    float acc = 0.f;
    for (int d = d0; d < d1; ++d) {
        if (j >= nb || (i < na && A[i] <= B[j])) {
            if (j < nb && B[j] == A[i]) acc = fmaf(b.av[a0 + i], b.bv[b0 + j], acc);
            ++i;
        } else ++j;
    }
    acc = warp_sum(acc);
    if (lane == 0) out[p] = acc;
}

// ---- sparse add ----

__global__ void __launch_bounds__(BLOCK)
u_thread(Batch b, const int* __restrict__ ooff, int* __restrict__ cnt, int* __restrict__ oi, float* __restrict__ ov, bool write)
{
    const int p = blockIdx.x * BLOCK + threadIdx.x;
    if (p >= b.pairs) return;
    int i = b.aoff[p], ie = b.aoff[p + 1], j = b.boff[p], je = b.boff[p + 1];
    int o = write ? ooff[p] : 0, c = 0;
    while (i < ie || j < je) {
        int idx; float v;
        if (j >= je || (i < ie && b.ai[i] < b.bi[j])) { idx = b.ai[i]; v = b.av[i]; ++i; }
        else if (i >= ie || b.bi[j] < b.ai[i]) { idx = b.bi[j]; v = b.bv[j]; ++j; }
        else { idx = b.ai[i]; v = b.av[i] + b.bv[j]; ++i; ++j; }
        if (write) { oi[o + c] = idx; ov[o + c] = v; }
        ++c;
    }
    if (!write) cnt[p] = c;
}

__global__ void __launch_bounds__(BLOCK)
u_warp_merge(Batch b, const int* __restrict__ ooff, int* __restrict__ cnt, int* __restrict__ oi, float* __restrict__ ov, bool write)
{
    const int p = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (p >= b.pairs) return;
    const int a0 = b.aoff[p], na = b.aoff[p + 1] - a0, b0 = b.boff[p], nb = b.boff[p + 1] - b0;
    const int* A = b.ai + a0;
    const int* B = b.bi + b0;
    const int L = na + nb, d0 = L * lane / 32, d1 = L * (lane + 1) / 32;
    const int i0 = merge_path_i(A, na, B, nb, d0);
    // pass over my piece: count (and write) union elements
    auto walk = [&](bool do_write, int pos) {
        int i = i0, j = d0 - i0, c = 0;
        for (int d = d0; d < d1; ++d) {
            if (j >= nb || (i < na && A[i] <= B[j])) {
                const bool both = j < nb && B[j] == A[i];
                if (do_write) { oi[pos + c] = A[i]; ov[pos + c] = both ? b.av[a0 + i] + b.bv[b0 + j] : b.av[a0 + i]; }
                ++c; ++i;
            } else {
                const bool dup = i > 0 && A[i - 1] == B[j];
                if (!dup) { if (do_write) { oi[pos + c] = B[j]; ov[pos + c] = b.bv[b0 + j]; } ++c; }
                ++j;
            }
        }
        return c;
    };
    const int mine = walk(false, 0);
    int inc = mine;                                               // warp inclusive scan of the counts
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL_MASK, inc, o); if (lane >= o) inc += t; }
    if (!write) { if (lane == 31) cnt[p] = inc; return; }
    walk(true, ooff[p] + inc - mine);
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
    for (int i = 0; i < 10; ++i) launch();
    CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b)); CUDA_CHECK(cudaGetLastError());
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
    return ms / 10;
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s.\n\n", prop.name);
    bool all_ok = true;
    uint32_t s = 19u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s >> 1; };

    for (int longp = 0; longp < 2; ++longp) {
        const int P = longp ? (1 << 15) : (1 << 20), lo = longp ? 256 : 8, hi = longp ? 768 : 56, dom = longp ? 16384 : 1024;
        std::vector<int> aoff(P + 1, 0), boff(P + 1, 0), ai, bi;
        std::vector<float> av, bv;
        for (int p = 0; p < P; ++p) {
            const int na = lo + static_cast<int>(rnd() % (hi - lo + 1));
            std::vector<int> va, vb;
            for (int k = 0; k < na; ++k) va.push_back(static_cast<int>(rnd() % dom));
            std::sort(va.begin(), va.end()); va.erase(std::unique(va.begin(), va.end()), va.end());
            for (int x : va) if (rnd() % 2) vb.push_back(x);                        // ~50% shared indices
            while (static_cast<int>(vb.size()) < na) vb.push_back(static_cast<int>(rnd() % dom));
            std::sort(vb.begin(), vb.end()); vb.erase(std::unique(vb.begin(), vb.end()), vb.end());
            for (int x : va) { ai.push_back(x); av.push_back(static_cast<float>(rnd() % 1000) * 0.001f); }
            for (int x : vb) { bi.push_back(x); bv.push_back(static_cast<float>(rnd() % 1000) * 0.001f); }
            aoff[p + 1] = static_cast<int>(ai.size()); boff[p + 1] = static_cast<int>(bi.size());
        }
        // references: dot products (double) and the union in CSR
        std::vector<double> dref(P), dmag(P);
        std::vector<int> uoff(P + 1, 0), ui;
        std::vector<float> uv;
        for (int p = 0; p < P; ++p) {
            int i = aoff[p], j = boff[p];
            double acc = 0, mag = 0;
            while (i < aoff[p + 1] || j < boff[p + 1]) {
                if (j >= boff[p + 1] || (i < aoff[p + 1] && ai[i] < bi[j])) { ui.push_back(ai[i]); uv.push_back(av[i]); ++i; }
                else if (i >= aoff[p + 1] || bi[j] < ai[i]) { ui.push_back(bi[j]); uv.push_back(bv[j]); ++j; }
                else { acc += static_cast<double>(av[i]) * bv[j]; mag += std::fabs(static_cast<double>(av[i]) * bv[j]); ui.push_back(ai[i]); uv.push_back(av[i] + bv[j]); ++i; ++j; }
            }
            dref[p] = acc; dmag[p] = mag; uoff[p + 1] = static_cast<int>(ui.size());
        }
        const int NA = aoff[P], NB = boff[P], NU = uoff[P];
        int *d_aoff, *d_boff, *d_ai, *d_bi, *d_cnt, *d_ooff, *d_oi;
        float *d_av, *d_bv, *d_dot, *d_ov;
        CUDA_CHECK(cudaMalloc(&d_aoff, (P + 1) * 4)); CUDA_CHECK(cudaMalloc(&d_boff, (P + 1) * 4));
        CUDA_CHECK(cudaMalloc(&d_ai, NA * 4ull)); CUDA_CHECK(cudaMalloc(&d_bi, NB * 4ull)); CUDA_CHECK(cudaMalloc(&d_av, NA * 4ull)); CUDA_CHECK(cudaMalloc(&d_bv, NB * 4ull));
        CUDA_CHECK(cudaMalloc(&d_dot, P * 4)); CUDA_CHECK(cudaMalloc(&d_cnt, (P + 1) * 4)); CUDA_CHECK(cudaMalloc(&d_ooff, (P + 1) * 4));
        CUDA_CHECK(cudaMalloc(&d_oi, (NA + NB) * 4ull)); CUDA_CHECK(cudaMalloc(&d_ov, (NA + NB) * 4ull));
        CUDA_CHECK(cudaMemcpy(d_aoff, aoff.data(), (P + 1) * 4, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_boff, boff.data(), (P + 1) * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ai, ai.data(), NA * 4ull, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_bi, bi.data(), NB * 4ull, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_av, av.data(), NA * 4ull, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_bv, bv.data(), NB * 4ull, cudaMemcpyHostToDevice));
        size_t tmp_bytes = 0;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tmp_bytes, d_cnt, d_ooff, P + 1));
        void* d_tmp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
        const Batch bt{d_aoff, d_boff, d_ai, d_bi, d_av, d_bv, P};
        const unsigned gT = (P + BLOCK - 1) / BLOCK, gW = (P + WPB - 1) / WPB;

        std::printf("%s pairs: %d pairs, %.1f + %.1f nonzeros per pair on average, %d union nonzeros\n",
                    longp ? "LONG" : "SHORT", P, double(NA) / P, double(NB) / P, NU);
        std::printf("  %-46s %10s %14s %8s\n", "Strategy", "ms", "Mnnz/s in", "valid");
        std::printf("  %s\n", std::string(84, '-').c_str());
        const std::vector<std::pair<const char*, std::function<void()>>> dots = {
            {"1. Dot: thread per pair (two pointers)", [&]() { d_thread<<<gT, BLOCK>>>(bt, d_dot); }},
            {"2. Dot: warp per pair, binary search",   [&]() { d_warp_search<<<gW, BLOCK>>>(bt, d_dot); }},
            {"3. Dot: warp per pair, merge path",      [&]() { d_warp_merge<<<gW, BLOCK>>>(bt, d_dot); }},
        };
        std::vector<float> gd(P);
        for (const auto& [name, run] : dots) {
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(gd.data(), d_dot, P * 4, cudaMemcpyDeviceToHost));
            bool ok = true;
            for (int p = 0; p < P && ok; ++p) ok = std::fabs(gd[p] - dref[p]) <= 1e-5 * std::max(1.0, dmag[p]);
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-46s %10.3f %14.0f %8s\n", name, ms, (NA + NB) / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
        }
        auto sparse_add = [&](bool warp) {
            if (warp) u_warp_merge<<<gW, BLOCK>>>(bt, d_ooff, d_cnt, d_oi, d_ov, false);
            else u_thread<<<gT, BLOCK>>>(bt, d_ooff, d_cnt, d_oi, d_ov, false);
            CUDA_CHECK(cudaMemsetAsync(d_cnt + P, 0, 4));
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_cnt, d_ooff, P + 1));
            if (warp) u_warp_merge<<<gW, BLOCK>>>(bt, d_ooff, d_cnt, d_oi, d_ov, true);
            else u_thread<<<gT, BLOCK>>>(bt, d_ooff, d_cnt, d_oi, d_ov, true);
        };
        for (int w = 0; w < 2; ++w) {
            auto run = [&]() { sparse_add(w == 1); };
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int> go(P + 1), gi(NU);
            std::vector<float> gv(NU);
            CUDA_CHECK(cudaMemcpy(go.data(), d_ooff, (P + 1) * 4, cudaMemcpyDeviceToHost));
            bool ok = go == uoff;
            if (ok) {
                CUDA_CHECK(cudaMemcpy(gi.data(), d_oi, NU * 4ull, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(gv.data(), d_ov, NU * 4ull, cudaMemcpyDeviceToHost));
                ok = gi == ui && gv == uv;                        // one float add per common index: exact
            }
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-46s %10.3f %14.0f %8s\n", w ? "5. Add: warp merge path (count/scan/write)" : "4. Add: thread per pair (count/scan/write)",
                        ms, (NA + NB) / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
        }
        std::printf("\n");
        for (void* p : {static_cast<void*>(d_aoff), static_cast<void*>(d_boff), static_cast<void*>(d_ai), static_cast<void*>(d_bi), static_cast<void*>(d_av),
                        static_cast<void*>(d_bv), static_cast<void*>(d_dot), static_cast<void*>(d_cnt), static_cast<void*>(d_ooff), static_cast<void*>(d_oi),
                        static_cast<void*>(d_ov), d_tmp})
            CUDA_CHECK(cudaFree(p));
    }
    std::printf("6. Length sweep = the two tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — BATCHED SPARSE VECTOR OPS
// ============================================================================
//
//  #  | Strategy                         | Work per pair       | Parallelism in pair | Use when
//  ---+----------------------------------+---------------------+---------------------+------------------------------
//  1  | thread per pair, two pointers    | na + nb             | none                | DEFAULT short lists (<= ~64)
//  2  | warp per pair, binary search     | na log nb           | 32 lanes            | very unbalanced pairs
//  3  | warp per pair, merge path        | na + nb (+ 32 log)  | 32 lanes, balanced  | DEFAULT long lists
//  4  | add, thread per pair, 2 passes   | 2 (na + nb)         | none                | short lists
//  5  | add, warp merge path, 2 passes   | 2 (na + nb)         | 32 lanes            | long lists
//
//  THE LESSONS:
//    1. Many small merges: match the worker (thread / warp) to the list length.
//    2. Merge path works inside a warp too: equal pieces per lane, ties handled by neighbour checks.
//    3. Variable-size outputs (union) need count -> scan -> write.
// ============================================================================
