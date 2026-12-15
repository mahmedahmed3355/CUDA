// ============================================================================
//  STABLE MERGE OF KEY-VALUE PAIRS (PAYLOAD STRATEGIES) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Merging sorted tables: each element is a key plus a payload (a value,
//  or a whole record). Stability matters (equal keys: all of A before B,
//  each side in its original order): merging time-ordered event logs,
//  combining sorted runs in external sorts, LSM-tree compaction, merging
//  two halves of a sorted dataframe.
//  A and B: 16M pairs each, keys with many duplicates (so stability is
//  actually tested), payload = 4-byte value or 32-byte record.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_merge_pairs_optimized.cu -o mrg_pairs
//  Run:     ./mrg_pairs
//
//  Strategy list:
//   BASIC
//     1. Merge path moving (key, 4-byte value): values staged in shared memory next to the keys
//     2. Merge path moving (key, 32-byte record): the payload rides through shared memory
//   ADVANCED
//     3. Merge path on keys only, emitting the SOURCE of every output (index into A or B),
//        then one gather of the 32-byte records
//     4. thrust::merge_by_key (keys + 4-byte values)
//   COMBINED
//     5. Stability check on duplicate-heavy keys (A-before-B and original order within each side)
// ============================================================================

#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/merge.h>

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

constexpr int NA = 1 << 24, NB = 1 << 24, TOTAL = NA + NB;
constexpr int BLOCK = 256, ITEMS = 8, TILE = BLOCK * ITEMS;

struct Rec { unsigned key; int src; float payload[6]; };   // 32 bytes

__host__ __device__ __forceinline__ int merge_path(const unsigned* A, int na, const unsigned* B, int nb, int diag)
{
    int lo = diag - nb > 0 ? diag - nb : 0, hi = diag < na ? diag : na;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (A[mid] <= B[diag - 1 - mid]) lo = mid + 1; else hi = mid; }
    return lo;
}


// ============================================================
// 1 / 2 / 3. MERGE PATH WITH A PAYLOAD
// ============================================================
// Keys of the block's A and B ranges are staged in shared memory (needed
// for the per-thread search and the serial merge). The payload policy:
//   MODE_VALUE  : 4-byte values staged in shared memory next to the keys
//   MODE_RECORD : 32-byte records read directly from global memory by
//                 source position (coalesced-ish: sources are increasing)
//   MODE_SOURCE : no payload at all; the kernel writes, for every output,
//                 where it came from (a in [0, NA) or NA + b), and a gather
//                 kernel moves the records afterwards.
// The key-only merge is the cheapest part; the payload decides the cost.

enum Mode { MODE_VALUE, MODE_RECORD, MODE_SOURCE };

template <Mode MODE>
__global__ void __launch_bounds__(BLOCK)
p_merge(const unsigned* __restrict__ A, const unsigned* __restrict__ B, const int* __restrict__ va, const int* __restrict__ vb,
        const Rec* __restrict__ ra, const Rec* __restrict__ rb,
        unsigned* __restrict__ ok, int* __restrict__ ov, Rec* __restrict__ orec, int* __restrict__ osrc)
{
    __shared__ unsigned s_key[TILE];
    __shared__ int s_val[MODE == MODE_VALUE ? TILE : 1];
    __shared__ int range[2];
    const int d0 = blockIdx.x * TILE, d1 = min(d0 + TILE, TOTAL);
    if (threadIdx.x == 0) { range[0] = merge_path(A, NA, B, NB, d0); range[1] = merge_path(A, NA, B, NB, d1); }
    __syncthreads();
    const int a0 = range[0], a1 = range[1], b0 = d0 - a0, b1 = d1 - a1;
    const int alen = a1 - a0, blen = b1 - b0, n = alen + blen;
    for (int k = threadIdx.x; k < n; k += BLOCK) {
        s_key[k] = k < alen ? A[a0 + k] : B[b0 + (k - alen)];
        if (MODE == MODE_VALUE) s_val[k] = k < alen ? va[a0 + k] : vb[b0 + (k - alen)];
    }
    __syncthreads();
    const unsigned* sA = s_key;
    const unsigned* sB = s_key + alen;
    const int diag = min(static_cast<int>(threadIdx.x) * ITEMS, n);
    int i = merge_path(sA, alen, sB, blen, diag), j = diag - i;
    for (int q = 0; q < ITEMS && diag + q < n; ++q) {
        const bool takeA = j >= blen || (i < alen && sA[i] <= sB[j]);
        const int out = d0 + diag + q;
        if (takeA) {
            ok[out] = sA[i];
            if (MODE == MODE_VALUE) ov[out] = s_val[i];
            if (MODE == MODE_RECORD) orec[out] = ra[a0 + i];
            if (MODE == MODE_SOURCE) osrc[out] = a0 + i;
            ++i;
        } else {
            ok[out] = sB[j];
            if (MODE == MODE_VALUE) ov[out] = s_val[alen + j];
            if (MODE == MODE_RECORD) orec[out] = rb[b0 + j];
            if (MODE == MODE_SOURCE) osrc[out] = NA + b0 + j;
            ++j;
        }
    }
}

__global__ void __launch_bounds__(BLOCK)
p_gather(const int* __restrict__ src, const Rec* __restrict__ ra, const Rec* __restrict__ rb, Rec* __restrict__ out)
{
    const int k = blockIdx.x * BLOCK + threadIdx.x;
    if (k >= TOTAL) return;
    const int s = src[k];
    out[k] = s < NA ? ra[s] : rb[s - NA];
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
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s. A, B: %d pairs each, keys in [0, 65536) (many duplicates).\n\n", prop.name, NA);

    uint32_t s = 2u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    std::vector<unsigned> ka(NA), kb(NB);
    for (auto& x : ka) x = rnd() % 65536;
    for (auto& x : kb) x = rnd() % 65536;
    std::sort(ka.begin(), ka.end()); std::sort(kb.begin(), kb.end());
    std::vector<int> va(NA), vb(NB);
    std::vector<Rec> ra(NA), rb(NB);
    for (int i = 0; i < NA; ++i) { va[i] = i; ra[i] = {ka[i], i, {1, 2, 3, 4, 5, 6}}; }
    for (int j = 0; j < NB; ++j) { vb[j] = NA + j; rb[j] = {kb[j], NA + j, {6, 5, 4, 3, 2, 1}}; }
    // reference: stable merge of (key, source) -> source order is the stability witness
    std::vector<int> ref_src(TOTAL);
    std::vector<unsigned> ref_key(TOTAL);
    {
        int i = 0, j = 0, k = 0;
        while (i < NA && j < NB) { if (ka[i] <= kb[j]) { ref_key[k] = ka[i]; ref_src[k++] = i++; } else { ref_key[k] = kb[j]; ref_src[k++] = NA + j++; } }
        while (i < NA) { ref_key[k] = ka[i]; ref_src[k++] = i++; }
        while (j < NB) { ref_key[k] = kb[j]; ref_src[k++] = NA + j++; }
    }

    unsigned *d_ka, *d_kb, *d_ok;
    int *d_va, *d_vb, *d_ov, *d_src;
    Rec *d_ra, *d_rb, *d_orec;
    CUDA_CHECK(cudaMalloc(&d_ka, NA * 4ull)); CUDA_CHECK(cudaMalloc(&d_kb, NB * 4ull)); CUDA_CHECK(cudaMalloc(&d_ok, TOTAL * 4ull));
    CUDA_CHECK(cudaMalloc(&d_va, NA * 4ull)); CUDA_CHECK(cudaMalloc(&d_vb, NB * 4ull)); CUDA_CHECK(cudaMalloc(&d_ov, TOTAL * 4ull)); CUDA_CHECK(cudaMalloc(&d_src, TOTAL * 4ull));
    CUDA_CHECK(cudaMalloc(&d_ra, NA * 32ull)); CUDA_CHECK(cudaMalloc(&d_rb, NB * 32ull)); CUDA_CHECK(cudaMalloc(&d_orec, TOTAL * 32ull));
    CUDA_CHECK(cudaMemcpy(d_ka, ka.data(), NA * 4ull, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_kb, kb.data(), NB * 4ull, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_va, va.data(), NA * 4ull, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_vb, vb.data(), NB * 4ull, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ra, ra.data(), NA * 32ull, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_rb, rb.data(), NB * 32ull, cudaMemcpyHostToDevice));

    const unsigned g = (TOTAL + TILE - 1) / TILE;
    enum Check { VAL, REC };
    struct S { const char* name; Check check; double bytes; std::function<void()> run; };
    const std::vector<S> st = {
        {"1. Merge path, (key, 4-byte value)", VAL, 16.0 * TOTAL, [&]() { p_merge<MODE_VALUE><<<g, BLOCK>>>(d_ka, d_kb, d_va, d_vb, d_ra, d_rb, d_ok, d_ov, d_orec, d_src); }},
        {"2. Merge path, (key, 32-byte record)", REC, 68.0 * TOTAL, [&]() { p_merge<MODE_RECORD><<<g, BLOCK>>>(d_ka, d_kb, d_va, d_vb, d_ra, d_rb, d_ok, d_ov, d_orec, d_src); }},
        {"3. Merge keys -> sources, then gather records", REC, 76.0 * TOTAL, [&]() {
            p_merge<MODE_SOURCE><<<g, BLOCK>>>(d_ka, d_kb, d_va, d_vb, d_ra, d_rb, d_ok, d_ov, d_orec, d_src);
            p_gather<<<(TOTAL + BLOCK - 1) / BLOCK, BLOCK>>>(d_src, d_ra, d_rb, d_orec); }},
        {"4. thrust::merge_by_key (4-byte values)", VAL, 16.0 * TOTAL, [&]() {
            thrust::merge_by_key(thrust::device, d_ka, d_ka + NA, d_kb, d_kb + NB, d_va, d_vb, d_ok, d_ov); }},
    };
    bool all_ok = true;
    std::vector<unsigned> gk(TOTAL);
    std::vector<int> gv(TOTAL);
    std::vector<Rec> gr(TOTAL);
    std::printf("  %-48s %10s %10s %12s\n", "Strategy", "ms", "GB/s", "stable+exact");
    std::printf("  %s\n", std::string(84, '-').c_str());
    for (const S& x : st) {
        CUDA_CHECK(cudaMemset(d_ok, 0, TOTAL * 4ull));
        x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        bool ok;
        if (x.check == VAL) {
            CUDA_CHECK(cudaMemcpy(gk.data(), d_ok, TOTAL * 4ull, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(gv.data(), d_ov, TOTAL * 4ull, cudaMemcpyDeviceToHost));
            ok = gk == ref_key && gv == ref_src;                  // value = source id -> checks stability
        } else {
            CUDA_CHECK(cudaMemcpy(gr.data(), d_orec, TOTAL * 32ull, cudaMemcpyDeviceToHost));
            ok = true;
            for (int k = 0; k < TOTAL && ok; ++k) {
                const Rec& want = ref_src[k] < NA ? ra[ref_src[k]] : rb[ref_src[k] - NA];
                ok = std::memcmp(&gr[k], &want, 32) == 0;
            }
        }
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        std::printf("  %-48s %10.3f %10.1f %12s\n", x.name, ms, x.bytes / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
    }
    std::printf("\n5. Stability: every strategy is checked against the source id of each output (A before B on equal keys).\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_ka), static_cast<void*>(d_kb), static_cast<void*>(d_ok), static_cast<void*>(d_va), static_cast<void*>(d_vb),
                    static_cast<void*>(d_ov), static_cast<void*>(d_src), static_cast<void*>(d_ra), static_cast<void*>(d_rb), static_cast<void*>(d_orec)})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — MERGE OF PAIRS
// ============================================================================
//
//  #  | Strategy                          | Payload handling                  | Use when
//  ---+-----------------------------------+-----------------------------------+--------------------------------
//  1  | merge path, 4-byte values         | staged in smem with the keys      | DEFAULT small payloads
//  2  | merge path, 32-byte records       | read by source, written in order  | records needed in one pass
//  3  | merge sources + gather            | key-only merge, one record gather | wide records, several columns
//  4  | thrust::merge_by_key              | library                           | production
//
//  THE LESSONS:
//    1. The merge decision needs only keys; move the payload once, by source position.
//    2. Stability = A wins ties in the diagonal search AND in the serial merge.
//    3. Validate stability with duplicate-heavy keys and source ids as payload.
// ============================================================================
