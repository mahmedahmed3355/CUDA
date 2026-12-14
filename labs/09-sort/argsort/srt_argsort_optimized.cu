// ============================================================================
//  ARGSORT / INDIRECT SORTING OF LARGE RECORDS — OPTIMIZATION STRATEGIES
// ============================================================================
//  Sorting a TABLE by one column: 16M rows, a uint32 key + 28 bytes of
//  payload (7 float columns). Every sort pass moves whatever travels with
//  the key, so the question is WHAT to move:
//    - the whole 32-byte record in every pass
//    - only (key, 4-byte index) pairs -> a PERMUTATION (argsort), then
//      move each column once with a gather
//  Plus the inverse question: the RANK of every element (its position in
//  sorted order), e.g. for percentiles or rank-based normalization.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo srt_argsort_optimized.cu -o srt_argsort
//  Run:     ./srt_argsort
//
//  Strategy list:
//   BASIC
//     1. Merge sort of whole 32-byte records with a comparator on the key (AoS)
//     2. Radix SortPairs with the 28-byte payload as the value (payload moves every pass)
//   ADVANCED
//     3. Argsort (SortPairs key -> index) + one gather of the AoS records
//     4. Argsort + 7 gathers, one per SoA column (each column moved exactly once)
//     5. Argsort with a reduced bit range: keys < 2^24 -> end_bit = 24 (3 passes)
//   COMBINED
//     6. Ranks: argsort, then scatter rank[perm[i]] = i (the inverse permutation)
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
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

constexpr int N = 1 << 24;
constexpr int COLS = 7;
constexpr int BLOCK = 256;

struct Payload { float c[COLS]; };                 // 28 bytes
struct Record { unsigned key; Payload p; };        // 32 bytes
struct ByKey { __host__ __device__ bool operator()(const Record& a, const Record& b) const { return a.key < b.key; } };


// ============================================================
// 3 / 4. APPLY THE PERMUTATION
// ============================================================
// 3: out[i] = rec[perm[i]] — one 32-byte gather per row (AoS).
// 4: col_out[c][i] = col[c][perm[i]] for each column — 7 gathers of 4 bytes
//    (SoA); a gather of 4-byte elements uses 1/8 of every 32-byte sector
//    when perm is random, so SoA gathers are less efficient per byte, but
//    only the needed columns have to be moved.

__global__ void __launch_bounds__(BLOCK)
a_gather_aos(const Record* __restrict__ rec, const int* __restrict__ perm, Record* __restrict__ out)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < N) out[i] = rec[__ldg(&perm[i])];
}

__global__ void __launch_bounds__(BLOCK)
a_gather_soa(const float* __restrict__ cols, const int* __restrict__ perm, float* __restrict__ out)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= N) return;
    const int p = __ldg(&perm[i]);
    #pragma unroll
    for (int c = 0; c < COLS; ++c) out[static_cast<size_t>(c) * N + i] = __ldg(&cols[static_cast<size_t>(c) * N + p]);
}

// key -> record split for the payload-as-value strategy
__global__ void __launch_bounds__(BLOCK)
a_split(const Record* __restrict__ rec, unsigned* __restrict__ key, Payload* __restrict__ pay)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < N) { key[i] = rec[i].key; pay[i] = rec[i].p; }
}

__global__ void __launch_bounds__(BLOCK)
a_ranks(const int* __restrict__ perm, int* __restrict__ rank)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < N) rank[perm[i]] = i;
}


// ============================================================
// HOST
// ============================================================

static float time_with_reset(const std::function<void()>& run, const std::function<void()>& reset)
{
    cudaEvent_t a{}, b{};
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    auto t = [&](const std::function<void()>& f, int it) {
        f(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(a));
        for (int i = 0; i < it; ++i) f();
        CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b)); CUDA_CHECK(cudaGetLastError());
        float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b)); return ms / it;
    };
    const float both = t([&]() { reset(); run(); }, 5), r = t(reset, 5);
    CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
    return std::max(0.0f, both - r);
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s. %d rows: uint32 key + %d float columns (32-byte records). Times exclude restoring the input.\n\n", prop.name, N, COLS);

    std::vector<Record> rec(N);
    std::vector<float> cols(static_cast<size_t>(COLS) * N);
    uint32_t s = 8u;
    for (int i = 0; i < N; ++i) {
        s = s * 1664525u + 1013904223u;
        rec[i].key = s >> 8;                                      // 24-bit keys: duplicates; strategy 5 can use end_bit = 24
        for (int c = 0; c < COLS; ++c) { rec[i].p.c[c] = static_cast<float>(i) + 0.125f * c; cols[static_cast<size_t>(c) * N + i] = rec[i].p.c[c]; }
    }
    // reference: STABLE order by key (radix sort and StableSortKeys are both stable)
    std::vector<int> perm_ref(N);
    std::iota(perm_ref.begin(), perm_ref.end(), 0);
    std::stable_sort(perm_ref.begin(), perm_ref.end(), [&](int a, int b) { return rec[a].key < rec[b].key; });

    Record *d_rorig, *d_ra, *d_rb;
    unsigned *d_kin, *d_kout;
    Payload *d_pin, *d_pout;
    int *d_iota, *d_perm, *d_rank;
    float *d_cols, *d_cout;
    CUDA_CHECK(cudaMalloc(&d_rorig, N * 32ull)); CUDA_CHECK(cudaMalloc(&d_ra, N * 32ull)); CUDA_CHECK(cudaMalloc(&d_rb, N * 32ull));
    CUDA_CHECK(cudaMalloc(&d_kin, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_kout, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_pin, N * 28ull)); CUDA_CHECK(cudaMalloc(&d_pout, N * 28ull));
    CUDA_CHECK(cudaMalloc(&d_iota, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_perm, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_rank, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_cols, COLS * N * 4ull)); CUDA_CHECK(cudaMalloc(&d_cout, COLS * N * 4ull));
    CUDA_CHECK(cudaMemcpy(d_rorig, rec.data(), N * 32ull, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cols, cols.data(), COLS * N * 4ull, cudaMemcpyHostToDevice));
    std::vector<int> iota(N);
    std::iota(iota.begin(), iota.end(), 0);
    CUDA_CHECK(cudaMemcpy(d_iota, iota.data(), N * 4ull, cudaMemcpyHostToDevice));
    const unsigned g = N / BLOCK;
    a_split<<<g, BLOCK>>>(d_rorig, d_kin, d_pin);                 // the key column (SoA) used by argsort
    CUDA_KERNEL_CHECK();
    size_t t1 = 0, t2 = 0, t3 = 0;
    CUDA_CHECK(cub::DeviceMergeSort::StableSortKeys(nullptr, t1, d_ra, N, ByKey()));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, t2, d_kin, d_kout, d_pin, d_pout, N));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, t3, d_kin, d_kout, d_iota, d_perm, N));
    const size_t tmp_bytes = std::max({t1, t2, t3});
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    auto reset = [&]() { CUDA_CHECK(cudaMemcpyAsync(d_ra, d_rorig, N * 32ull, cudaMemcpyDeviceToDevice)); };
    auto argsort = [&](int end_bit) { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, b, d_kin, d_kout, d_iota, d_perm, N, 0, end_bit)); };
    enum Out { AOS_A, AOS_B, PAIRS, SOA, PERM, RANK };
    struct S { const char* name; Out out; std::function<void()> run; };
    const std::vector<S> st = {
        {"1. Merge sort of 32-byte records (AoS)", AOS_A, [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceMergeSort::StableSortKeys(d_tmp, b, d_ra, N, ByKey())); }},
        {"2. Radix SortPairs, 28-byte payload as value", PAIRS, [&]() {
            a_split<<<g, BLOCK>>>(d_ra, d_kin, d_pin);
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, b, d_kin, d_kout, d_pin, d_pout, N)); }},
        {"3. Argsort + one AoS record gather", AOS_B, [&]() { argsort(32); a_gather_aos<<<g, BLOCK>>>(d_ra, d_perm, d_rb); }},
        {"4. Argsort + 7 SoA column gathers", SOA, [&]() { argsort(32); a_gather_soa<<<g, BLOCK>>>(d_cols, d_perm, d_cout); }},
        {"5. Argsort on 24 bits (3 passes) only", PERM, [&]() { argsort(24); }},
        {"6. Ranks: argsort + inverse-permutation scatter", RANK, [&]() { argsort(24); a_ranks<<<g, BLOCK>>>(d_perm, d_rank); }},
    };
    bool all_ok = true;
    std::printf("  %-50s %10s %12s %8s\n", "Strategy", "ms", "Mrows/s", "valid");
    std::printf("  %s\n", std::string(84, '-').c_str());
    for (const S& x : st) {
        reset(); x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        bool ok = true;
        if (x.out == AOS_A || x.out == AOS_B) {
            std::vector<Record> got(N);
            CUDA_CHECK(cudaMemcpy(got.data(), x.out == AOS_A ? d_ra : d_rb, N * 32ull, cudaMemcpyDeviceToHost));
            for (int i = 0; i < N && ok; ++i) ok = std::memcmp(&got[i], &rec[perm_ref[i]], 32) == 0;
        } else if (x.out == PAIRS) {
            std::vector<unsigned> k(N);
            std::vector<Payload> p(N);
            CUDA_CHECK(cudaMemcpy(k.data(), d_kout, N * 4ull, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(p.data(), d_pout, N * 28ull, cudaMemcpyDeviceToHost));
            for (int i = 0; i < N && ok; ++i) ok = k[i] == rec[perm_ref[i]].key && std::memcmp(&p[i], &rec[perm_ref[i]].p, 28) == 0;
        } else if (x.out == SOA) {
            std::vector<float> c(COLS * static_cast<size_t>(N));
            CUDA_CHECK(cudaMemcpy(c.data(), d_cout, COLS * N * 4ull, cudaMemcpyDeviceToHost));
            for (int i = 0; i < N && ok; i += 3) for (int q = 0; q < COLS && ok; ++q) ok = c[static_cast<size_t>(q) * N + i] == rec[perm_ref[i]].p.c[q];
        } else {
            std::vector<int> pm(N);
            CUDA_CHECK(cudaMemcpy(pm.data(), d_perm, N * 4ull, cudaMemcpyDeviceToHost));
            ok = pm == perm_ref;                                  // stable radix sort -> identical permutation
            if (ok && x.out == RANK) {
                std::vector<int> rk(N);
                CUDA_CHECK(cudaMemcpy(rk.data(), d_rank, N * 4ull, cudaMemcpyDeviceToHost));
                for (int i = 0; i < N && ok; ++i) ok = rk[perm_ref[i]] == i;
            }
        }
        all_ok = all_ok && ok;
        const float ms = time_with_reset(x.run, reset);
        std::printf("  %-50s %10.3f %12.0f %8s\n", x.name, ms, N / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_rorig), static_cast<void*>(d_ra), static_cast<void*>(d_rb), static_cast<void*>(d_kin),
                    static_cast<void*>(d_kout), static_cast<void*>(d_pin), static_cast<void*>(d_pout), static_cast<void*>(d_iota),
                    static_cast<void*>(d_perm), static_cast<void*>(d_rank), static_cast<void*>(d_cols), static_cast<void*>(d_cout), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — ARGSORT / INDIRECT SORT
// ============================================================================
//
//  #  | Strategy                          | Bytes moved per pass | Final payload move   | Use when
//  ---+-----------------------------------+----------------------+----------------------+-----------------------------
//  1  | merge sort of records             | 32 x log passes      | —                    | comparator needed, small N
//  2  | radix pairs, payload as value     | 4 + 28 per pass      | —                    | payload small (<= 8 B)
//  3  | argsort + AoS gather              | 4 + 4 per pass       | one 32-byte gather   | DEFAULT for wide records
//  4  | argsort + SoA gathers             | 4 + 4 per pass       | only needed columns  | columnar tables (dataframes)
//  5  | argsort on 24 bits                | 3 passes             | —                    | known key range
//  6  | ranks (inverse permutation)       | argsort + 1 scatter  | —                    | percentiles, rank transforms
//
//  THE LESSONS:
//    1. Sort the smallest thing that identifies a row (key + index); move the payload once.
//    2. A permutation is reusable: apply it to any number of columns, invert it for ranks.
//    3. Stable radix argsort gives a deterministic permutation.
// ============================================================================
