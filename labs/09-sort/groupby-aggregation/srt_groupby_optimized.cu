// ============================================================================
//  GROUP BY AGGREGATION: SORT-BASED vs HASH-BASED — OPTIMIZATION STRATEGIES
// ============================================================================
//  SELECT key, SUM(value), COUNT(*) FROM t GROUP BY key  over 32M rows.
//  The two classic plans (GPU databases: RAPIDS cuDF, BlazingSQL, HeavyDB):
//    SORT-BASED : sort rows by key, then reduce each run of equal keys
//                 (reduce-by-key). Output sorted by key. Cost ~ a sort.
//    HASH-BASED : insert every row into a hash table keyed by the group
//                 key, accumulating with atomics; then compact the table.
//                 Cost ~ one pass + random atomics; output unordered.
//  The number of groups G decides: G = 1K (heavy contention, table fits
//  in shared memory), 1M, 16M (table bigger than L2).
//  Values are small integers stored as float, so every sum is exact and
//  results can be compared bit for bit whatever the order of additions.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo srt_groupby_optimized.cu -o srt_groupby
//  Run:     ./srt_groupby
//
//  Strategy list:
//   SORT-BASED
//     1. SortPairs(key, value) + ReduceByKey (sums) + RunLengthEncode (counts): 2 passes after the sort
//     2. SortPairs(key, {value, 1}) + ONE ReduceByKey with a struct sum (sum and count together)
//   HASH-BASED
//     3. Global hash table (atomicCAS insert, atomicAdd sum and count) + table compaction
//     4. Shared-memory pre-aggregation: block-private hash table, merged into the global table
//        (only when the groups fit in shared memory: G = 1K)
//   DIRECT
//     5. Dense keys 0..G-1: plain atomics into arrays indexed by the key (no hashing, no sort)
//   COMBINED
//     6. Group-count sweep G = 1K / 1M / 16M
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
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

constexpr int N = 1 << 25;
constexpr int BLOCK = 256;
constexpr unsigned EMPTY = 0xffffffffu;
constexpr int SMEM_SLOTS = 2048;

struct Agg { float sum; int cnt; };
struct AggAdd { __host__ __device__ Agg operator()(const Agg& a, const Agg& b) const { return {a.sum + b.sum, a.cnt + b.cnt}; } };
struct AddF { __host__ __device__ float operator()(const float& a, const float& b) const { return a + b; } };
struct SlotUsed { const unsigned* k; __host__ __device__ bool operator()(const int& q) const { return k[q] != EMPTY; } };

__host__ __device__ __forceinline__ unsigned hslot(unsigned k, unsigned mask)
{
    k ^= k >> 16; k *= 0x7feb352du; k ^= k >> 15; k *= 0x846ca68bu; k ^= k >> 16;
    return k & mask;
}

__global__ void __launch_bounds__(BLOCK)
g_make_agg(const float* __restrict__ v, Agg* __restrict__ a)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < N) a[i] = {v[i], 1};
}


// ============================================================
// 3. GLOBAL HASH AGGREGATION
// ============================================================
// Definition: slot = hash(key); claim with atomicCAS(EMPTY -> key) or find
//   the key (linear probing); then atomicAdd(&sum[slot], v) and
//   atomicAdd(&cnt[slot], 1). Afterwards select the used slots (keys, sums,
//   counts) with three DeviceSelect::Flagged-like passes (here: If on keys
//   + gathers through the selected slot ids).
// Advantages: one pass over the rows; O(G) table.
// Disadvantages: random atomics; with few groups all threads hit the same
//   few slots (contention); unordered output.

__device__ __forceinline__ unsigned find_or_insert(unsigned* __restrict__ keys, unsigned mask, unsigned k)
{
    for (unsigned s = hslot(k, mask);; s = (s + 1) & mask) {
        const unsigned prev = atomicCAS(&keys[s], EMPTY, k);
        if (prev == EMPTY || prev == k) return s;
    }
}

__global__ void __launch_bounds__(BLOCK)
g_hash_global(const unsigned* __restrict__ key, const float* __restrict__ v, unsigned* __restrict__ tk,
              float* __restrict__ ts, int* __restrict__ tc, unsigned mask)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= N) return;
    const unsigned s = find_or_insert(tk, mask, key[i]);
    atomicAdd(&ts[s], v[i]);
    atomicAdd(&tc[s], 1);
}


// ============================================================
// 4. SHARED-MEMORY PRE-AGGREGATION
// ============================================================
// Definition: each block keeps a 2,048-slot hash table in shared memory,
//   aggregates its grid-stride share of rows there (shared atomics), then
//   merges every used slot into the global table with ONE global
//   find_or_insert + 2 atomics.
// Idea: the histogram privatization trick for arbitrary keys: global
//   atomics drop from N to (blocks x G).
// Disadvantages: only when G (per block) fits the shared table.

__global__ void __launch_bounds__(BLOCK)
g_hash_smem(const unsigned* __restrict__ key, const float* __restrict__ v, unsigned* __restrict__ tk,
            float* __restrict__ ts, int* __restrict__ tc, unsigned mask)
{
    __shared__ unsigned sk[SMEM_SLOTS];
    __shared__ float ss[SMEM_SLOTS];
    __shared__ int sc[SMEM_SLOTS];
    for (int q = threadIdx.x; q < SMEM_SLOTS; q += BLOCK) { sk[q] = EMPTY; ss[q] = 0.f; sc[q] = 0; }
    __syncthreads();
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < N; i += gridDim.x * BLOCK) {
        const unsigned k = key[i];
        unsigned s = hslot(k, SMEM_SLOTS - 1);
        for (;; s = (s + 1) & (SMEM_SLOTS - 1)) {
            const unsigned prev = atomicCAS(&sk[s], EMPTY, k);
            if (prev == EMPTY || prev == k) break;
        }
        atomicAdd(&ss[s], v[i]);
        atomicAdd(&sc[s], 1);
    }
    __syncthreads();
    for (int q = threadIdx.x; q < SMEM_SLOTS; q += BLOCK)
        if (sk[q] != EMPTY) {
            const unsigned s = find_or_insert(tk, mask, sk[q]);
            atomicAdd(&ts[s], ss[q]);
            atomicAdd(&tc[s], sc[q]);
        }
}

__global__ void __launch_bounds__(BLOCK)
g_gather_slots(const int* __restrict__ slots, const int* __restrict__ n, const unsigned* __restrict__ tk, const float* __restrict__ ts,
               const int* __restrict__ tc, unsigned* __restrict__ ok, float* __restrict__ os, int* __restrict__ oc)
{
    for (int g = blockIdx.x * BLOCK + threadIdx.x; g < *n; g += gridDim.x * BLOCK) {
        const int s = slots[g];
        ok[g] = tk[s]; os[g] = ts[s]; oc[g] = tc[s];
    }
}


// ============================================================
// 5. DENSE KEYS: DIRECT INDEXING
// ============================================================
// Definition: when keys are already 0..G-1 (dictionary-encoded columns),
//   sum[key] += v and cnt[key] += 1 with plain global atomics.
// Idea: no hashing, no probing, no compaction: a histogram with values.

__global__ void __launch_bounds__(BLOCK)
g_dense(const unsigned* __restrict__ id, const float* __restrict__ v, float* __restrict__ sum, int* __restrict__ cnt)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < N) { atomicAdd(&sum[id[i]], v[i]); atomicAdd(&cnt[id[i]], 1); }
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
    std::printf("GPU: %s. N = %d rows (uint32 key, float value). Mrows/s = input rows per second.\n\n", prop.name, N);

    unsigned *d_key, *d_id, *d_ks, *d_uk, *d_tk, *d_ok;
    float *d_v, *d_vs, *d_us, *d_ts, *d_os;
    int *d_uc, *d_runs, *d_tc, *d_oc, *d_slots, *d_ns;
    Agg *d_a, *d_as, *d_ua;
    const size_t TMAX = 1u << 25;                                 // table slots for G = 16M
    CUDA_CHECK(cudaMalloc(&d_key, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_id, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_ks, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_uk, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_v, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_vs, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_us, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_uc, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_runs, 4)); CUDA_CHECK(cudaMalloc(&d_a, N * 8ull)); CUDA_CHECK(cudaMalloc(&d_as, N * 8ull)); CUDA_CHECK(cudaMalloc(&d_ua, N * 8ull));
    CUDA_CHECK(cudaMalloc(&d_tk, TMAX * 4)); CUDA_CHECK(cudaMalloc(&d_ts, TMAX * 4)); CUDA_CHECK(cudaMalloc(&d_tc, TMAX * 4)); CUDA_CHECK(cudaMalloc(&d_slots, TMAX * 4));
    CUDA_CHECK(cudaMalloc(&d_ok, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_os, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_oc, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_ns, 4));
    size_t t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0, t6 = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, t1, d_key, d_ks, d_v, d_vs, N));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, t2, d_key, d_ks, d_a, d_as, N));
    CUDA_CHECK(cub::DeviceReduce::ReduceByKey(nullptr, t3, d_ks, d_uk, d_vs, d_us, d_runs, AddF(), N));
    CUDA_CHECK(cub::DeviceReduce::ReduceByKey(nullptr, t4, d_ks, d_uk, d_as, d_ua, d_runs, AggAdd(), N));
    CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(nullptr, t5, d_ks, d_uk, d_uc, d_runs, N));
    thrust::counting_iterator<int> ids(0);
    CUDA_CHECK(cub::DeviceSelect::If(nullptr, t6, ids, d_slots, d_ns, static_cast<int>(TMAX), SlotUsed{d_tk}));
    const size_t tmp_bytes = std::max({t1, t2, t3, t4, t5, t6}) + 1024;
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    bool all_ok = true;
    std::vector<unsigned> hk(N), hid(N);
    std::vector<float> hv(N);
    uint32_t s = 3u;
    for (int G : {1 << 10, 1 << 20, 1 << 24}) {
        for (int i = 0; i < N; ++i) {
            s = s * 1664525u + 1013904223u;
            hid[i] = (s >> 1) % static_cast<unsigned>(G);
            hk[i] = hid[i] * 2654435761u;                         // distinct ids -> distinct scattered 32-bit keys
            hv[i] = static_cast<float>(1 + (s >> 28) % 8);
        }
        std::vector<double> rsum(G, 0.0);
        std::vector<int> rcnt(G, 0);
        for (int i = 0; i < N; ++i) { rsum[hid[i]] += hv[i]; rcnt[hid[i]] += 1; }
        std::vector<std::pair<unsigned, std::pair<double, int>>> ref;
        for (int g = 0; g < G; ++g) if (rcnt[g]) ref.push_back({static_cast<unsigned>(g) * 2654435761u, {rsum[g], rcnt[g]}});
        std::sort(ref.begin(), ref.end());
        CUDA_CHECK(cudaMemcpy(d_key, hk.data(), N * 4ull, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_id, hid.data(), N * 4ull, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, hv.data(), N * 4ull, cudaMemcpyHostToDevice));
        unsigned tbits = 0;
        while ((1u << tbits) < 2u * static_cast<unsigned>(G)) ++tbits;
        const unsigned T = 1u << tbits, mask = T - 1;
        const unsigned g1 = N / BLOCK;
        auto clear_table = [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_tk, 0xff, T * 4ull)); CUDA_CHECK(cudaMemsetAsync(d_ts, 0, T * 4ull)); CUDA_CHECK(cudaMemsetAsync(d_tc, 0, T * 4ull));
        };
        auto extract = [&]() {
            size_t b = tmp_bytes;
            CUDA_CHECK(cub::DeviceSelect::If(d_tmp, b, ids, d_slots, d_ns, static_cast<int>(T), SlotUsed{d_tk}));
            g_gather_slots<<<numSMs * 8, BLOCK>>>(d_slots, d_ns, d_tk, d_ts, d_tc, d_ok, d_os, d_oc);
        };
        enum Out { SORT1, SORT2, HASH, DENSE };
        struct S { const char* name; Out out; bool enabled; std::function<void()> run; };
        const std::vector<S> st = {
            {"1. Sort pairs + ReduceByKey + RLE counts", SORT1, true, [&]() {
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, b, d_key, d_ks, d_v, d_vs, N));
                b = tmp_bytes; CUDA_CHECK(cub::DeviceReduce::ReduceByKey(d_tmp, b, d_ks, d_uk, d_vs, d_us, d_runs, AddF(), N));
                b = tmp_bytes; CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(d_tmp, b, d_ks, d_uk, d_uc, d_runs, N)); }},
            {"2. Sort pairs + one ReduceByKey on {sum, count}", SORT2, true, [&]() {
                g_make_agg<<<g1, BLOCK>>>(d_v, d_a);
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, b, d_key, d_ks, d_a, d_as, N));
                b = tmp_bytes; CUDA_CHECK(cub::DeviceReduce::ReduceByKey(d_tmp, b, d_ks, d_uk, d_as, d_ua, d_runs, AggAdd(), N)); }},
            {"3. Global hash table + compaction", HASH, true, [&]() { clear_table(); g_hash_global<<<g1, BLOCK>>>(d_key, d_v, d_tk, d_ts, d_tc, mask); extract(); }},
            {"4. Shared-memory pre-aggregation + global", HASH, G <= 1024, [&]() { clear_table(); g_hash_smem<<<numSMs * 4, BLOCK>>>(d_key, d_v, d_tk, d_ts, d_tc, mask); extract(); }},
            {"5. Dense keys, direct atomics", DENSE, true, [&]() {
                CUDA_CHECK(cudaMemsetAsync(d_us, 0, G * 4ull)); CUDA_CHECK(cudaMemsetAsync(d_uc, 0, G * 4ull));
                g_dense<<<g1, BLOCK>>>(d_id, d_v, d_us, d_uc); }},
        };
        std::printf("G = %d groups (%zu present)\n", G, ref.size());
        std::printf("  %-50s %10s %12s %8s\n", "Strategy", "ms", "Mrows/s", "exact");
        std::printf("  %s\n", std::string(84, '-').c_str());
        for (const S& x : st) {
            if (!x.enabled) { std::printf("  %-50s %10s\n", x.name, "skipped (groups do not fit shared memory)"); continue; }
            x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<std::pair<unsigned, std::pair<double, int>>> got;
            if (x.out == DENSE) {
                std::vector<float> sm(G); std::vector<int> ct(G);
                CUDA_CHECK(cudaMemcpy(sm.data(), d_us, G * 4ull, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ct.data(), d_uc, G * 4ull, cudaMemcpyDeviceToHost));
                for (int g = 0; g < G; ++g) if (ct[g]) got.push_back({static_cast<unsigned>(g) * 2654435761u, {sm[g], ct[g]}});
            } else {
                int n = 0;
                CUDA_CHECK(cudaMemcpy(&n, x.out == HASH ? d_ns : d_runs, 4, cudaMemcpyDeviceToHost));
                std::vector<unsigned> k(n); std::vector<float> sm(n); std::vector<int> ct(n); std::vector<Agg> ag(n);
                CUDA_CHECK(cudaMemcpy(k.data(), x.out == HASH ? d_ok : d_uk, n * 4ull, cudaMemcpyDeviceToHost));
                if (x.out == SORT2) CUDA_CHECK(cudaMemcpy(ag.data(), d_ua, n * 8ull, cudaMemcpyDeviceToHost));
                else {
                    CUDA_CHECK(cudaMemcpy(sm.data(), x.out == HASH ? d_os : d_us, n * 4ull, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(ct.data(), x.out == HASH ? d_oc : d_uc, n * 4ull, cudaMemcpyDeviceToHost));
                }
                for (int g = 0; g < n; ++g) got.push_back({k[g], x.out == SORT2 ? std::make_pair(static_cast<double>(ag[g].sum), ag[g].cnt) : std::make_pair(static_cast<double>(sm[g]), ct[g])});
            }
            std::sort(got.begin(), got.end());
            bool ok = got.size() == ref.size();
            for (size_t q = 0; q < got.size() && ok; ++q) ok = got[q] == ref[q];
            all_ok = all_ok && ok;
            const float ms = benchmark(x.run);
            std::printf("  %-50s %10.3f %12.0f %8s\n", x.name, ms, N / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
        }
        std::printf("\n");
    }
    std::printf("6. Group-count sweep = the three tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_key), static_cast<void*>(d_id), static_cast<void*>(d_ks), static_cast<void*>(d_uk), static_cast<void*>(d_tk),
                    static_cast<void*>(d_ok), static_cast<void*>(d_v), static_cast<void*>(d_vs), static_cast<void*>(d_us), static_cast<void*>(d_ts),
                    static_cast<void*>(d_os), static_cast<void*>(d_uc), static_cast<void*>(d_runs), static_cast<void*>(d_tc), static_cast<void*>(d_oc),
                    static_cast<void*>(d_slots), static_cast<void*>(d_ns), static_cast<void*>(d_a), static_cast<void*>(d_as), static_cast<void*>(d_ua), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — GROUP BY
// ============================================================================
//
//  #  | Strategy                          | Passes / atomics                | Output order | Use when
//  ---+-----------------------------------+---------------------------------+--------------+---------------------------
//  1  | sort + ReduceByKey + RLE          | sort + 2 scans                  | sorted       | baseline sort plan
//  2  | sort + ReduceByKey on struct      | sort + 1 scan                   | sorted       | DEFAULT sort plan, many groups
//  3  | global hash + compaction          | 1 pass, 3 atomics per row       | unordered    | DEFAULT hash plan, medium G
//  4  | smem pre-aggregation + global     | 1 pass, shared atomics          | unordered    | few groups (contention)
//  5  | dense direct atomics              | 1 pass, 2 atomics per row       | by key id    | dictionary-encoded keys
//
//  THE LESSONS:
//    1. GROUP BY = sort + segmented reduce, or hash + scatter-reduce.
//    2. Few groups: contention -> privatize (shared tables). Many groups: random access -> sort may win.
//    3. Aggregate several outputs in one struct to reduce passes; dictionary encoding makes keys dense.
// ============================================================================
