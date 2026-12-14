// ============================================================================
//  UNIQUE / DEDUPLICATION — OPTIMIZATION STRATEGIES
// ============================================================================
//  Keep one copy of every distinct key: torch.unique, SQL DISTINCT, dedup of
//  token/feature ids before an embedding lookup, unique vertices of a mesh,
//  removing duplicate edges. It is a compaction whose predicate ("first
//  time I see this key") depends on OTHER elements:
//    - on SORTED data it is local: keep x[i] if x[i] != x[i-1]
//    - on UNSORTED data it needs a shared structure (hash set, bitmap) or a sort
//  N = 16M keys from a 2^26 domain, sweeping the fraction of distinct keys.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_unique_optimized.cu -o cmp_unique
//  Run:     ./cmp_unique
//
//  Strategy list (unsorted input):
//   BASIC
//     1. Sort + unique (CUB SortKeys + DeviceSelect::Unique): sorted distinct output
//     2. GPU hash set (open addressing, atomicCAS, linear probing); the thread that inserts
//        a new key emits it (warp-aggregated): unordered, one pass
//   ADVANCED
//     3. Hash set insert, then compact the TABLE (DeviceSelect::If on non-empty slots)
//     4. Bitmap set (dense key domain): atomicOr returns the old word -> first setter emits
//     5. Bitmap + ordered emission of set bits: SORTED distinct keys without sorting
//        (counting-sort idea: mark, then compact the bitmap in order)
//     6. STABLE dedup (keep the first occurrence, original order): hash set storing the
//        smallest index per key (atomicMin), flags, ordered CUB DeviceSelect::Flagged
//   COMBINED
//     7. Duplicate sweep: keys drawn from a pool of 1% / 50% / 100% of N values
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <climits>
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

constexpr int N = 1 << 24;
constexpr int DOMAIN_BITS = 26;
constexpr unsigned DOMAIN = 1u << DOMAIN_BITS;
constexpr int TABLE_BITS = 25;                  // 32M slots = 2 x N: load factor <= 0.5
constexpr unsigned TABLE = 1u << TABLE_BITS;
constexpr unsigned EMPTY = 0xffffffffu;
constexpr int BLOCK = 256, WPB = BLOCK / 32;
constexpr unsigned FULL_MASK = 0xffffffffu;

struct NotEmpty { __host__ __device__ bool operator()(const unsigned& k) const { return k != EMPTY; } };

__device__ __forceinline__ unsigned hash_slot(unsigned k)
{
    k ^= k >> 16; k *= 0x7feb352du; k ^= k >> 15; k *= 0x846ca68bu; k ^= k >> 16;
    return k & (TABLE - 1);
}

// warp-aggregated append of `v` for lanes with emit == true
__device__ __forceinline__ void warp_append(bool emit, unsigned v, unsigned* __restrict__ out, int* __restrict__ count)
{
    const int lane = threadIdx.x & 31;
    const unsigned m = __ballot_sync(FULL_MASK, emit);
    int base = 0;
    if (lane == 0 && m) base = atomicAdd(count, __popc(m));
    base = __shfl_sync(FULL_MASK, base, 0);
    if (emit) out[base + __popc(m & ((1u << lane) - 1u))] = v;
}


// ============================================================
// 2 / 3. HASH SET (atomicCAS, linear probing)
// ============================================================
// Definition: slot = hash(k); prev = atomicCAS(&table[slot], EMPTY, k):
//   EMPTY -> this thread inserted the key (first one: EMIT), k -> already
//   present (duplicate), anything else -> collision, try slot + 1.
// 2: emit during insertion (warp-aggregated append).
// 3: insert only; afterwards compact the table's non-empty slots.
// Idea: one pass over the input, O(1) expected per key at load <= 0.5.
// Advantages: no sort; works for any key domain.
// Disadvantages: random accesses to a 128 MB table; output unordered (2)
//   or in hash order (3); table must be cleared.

template <bool EMIT>
__global__ void __launch_bounds__(BLOCK)
u_hash_insert(const unsigned* __restrict__ in, unsigned* __restrict__ table, unsigned* __restrict__ out, int* __restrict__ count)
{
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i - lane < N; i += gridDim.x * BLOCK) {
        bool fresh = false;
        unsigned k = 0;
        if (i < N) {
            k = in[i];
            for (unsigned slot = hash_slot(k);; slot = (slot + 1) & (TABLE - 1)) {
                const unsigned prev = atomicCAS(&table[slot], EMPTY, k);
                if (prev == EMPTY) { fresh = true; break; }
                if (prev == k) break;
            }
        }
        if (EMIT) warp_append(fresh, k, out, count);
    }
}


// ============================================================
// 4 / 5. BITMAP SET (dense key domain)
// ============================================================
// Definition: one bit per possible key (2^26 bits = 8 MB).
// 4: old = atomicOr(&bits[k / 32], 1 << (k % 32)); if the bit was 0 in
//    `old`, this thread was first -> emit (warp-aggregated).
// 5: mark all bits (atomicOr, no emission), then emit the set bits IN
//    ORDER: per-word popcounts -> scan -> each word writes its keys. The
//    output is the SORTED distinct set, produced without any sort.
// Advantages: 16x smaller than the hash table, one atomic per key, no
//   probing; 5 gives sorted output for the price of a scan over 2M words.
// Disadvantages: only when the domain is small enough for a bitmap.

__global__ void __launch_bounds__(BLOCK)
u_bitmap_emit(const unsigned* __restrict__ in, unsigned* __restrict__ bits, unsigned* __restrict__ out, int* __restrict__ count)
{
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i - lane < N; i += gridDim.x * BLOCK) {
        bool fresh = false;
        unsigned k = 0;
        if (i < N) {
            k = in[i];
            const unsigned bit = 1u << (k & 31);
            fresh = !(atomicOr(&bits[k >> 5], bit) & bit);
        }
        warp_append(fresh, k, out, count);
    }
}

__global__ void __launch_bounds__(BLOCK)
u_bitmap_mark(const unsigned* __restrict__ in, unsigned* __restrict__ bits)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < N) { const unsigned k = in[i]; atomicOr(&bits[k >> 5], 1u << (k & 31)); }
}

__global__ void __launch_bounds__(BLOCK)
u_word_popc(const unsigned* __restrict__ bits, int* __restrict__ wc, int nwords)
{
    const int w = blockIdx.x * BLOCK + threadIdx.x;
    if (w < nwords) wc[w] = __popc(bits[w]);
}

__global__ void __launch_bounds__(BLOCK)
u_bits_emit(const unsigned* __restrict__ bits, const int* __restrict__ woff, unsigned* __restrict__ out, int nwords)
{
    const int w = blockIdx.x * BLOCK + threadIdx.x;
    if (w >= nwords) return;
    unsigned v = bits[w];
    int p = woff[w];
    while (v) { const int j = __ffs(static_cast<int>(v)) - 1; out[p++] = static_cast<unsigned>(w) * 32 + j; v &= v - 1; }
}


// ============================================================
// 6. STABLE DEDUP (first occurrence, original order)
// ============================================================
// Definition: insert as in 2 but also atomicMin(&first[slot], i) and
//   remember the slot of every element; then flag[i] = (first[slot[i]]
//   == i); an ordered CUB DeviceSelect::Flagged keeps flagged elements.
// Idea: "first occurrence" is a min over indices per key -> an atomicMin
//   reduction; order comes from the final ordered compaction.
// Advantages: pandas drop_duplicates / Python dict semantics.
// Disadvantages: 3 passes + slot array + table of indices.

__global__ void __launch_bounds__(BLOCK)
u_stable_insert(const unsigned* __restrict__ in, unsigned* __restrict__ table, int* __restrict__ first, unsigned* __restrict__ slot_of)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= N) return;
    const unsigned k = in[i];
    unsigned slot = hash_slot(k);
    for (;; slot = (slot + 1) & (TABLE - 1)) {
        const unsigned prev = atomicCAS(&table[slot], EMPTY, k);
        if (prev == EMPTY || prev == k) break;
    }
    atomicMin(&first[slot], i);
    slot_of[i] = slot;
}

__global__ void __launch_bounds__(BLOCK)
u_stable_flags(const int* __restrict__ first, const unsigned* __restrict__ slot_of, uint8_t* __restrict__ flag)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < N) flag[i] = first[slot_of[i]] == i;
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

static uint64_t fp_keys(const unsigned* p, size_t n)
{
    uint64_t h = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t z = p[i] + 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        h += z ^ (z >> 31);
    }
    return h;
}

int main()
{
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    const int NWORDS = DOMAIN / 32;
    std::printf("GPU: %s. N = %d keys from a 2^%d domain; hash table %u slots; bitmap %d KB. Mkeys/s = input keys per second.\n\n",
                prop.name, N, DOMAIN_BITS, TABLE, NWORDS * 4 / 1024);

    unsigned *d_in, *d_sorted, *d_out, *d_table, *d_bits, *d_slot;
    int *d_count, *d_first, *d_wc, *d_woff;
    uint8_t* d_flag;
    CUDA_CHECK(cudaMalloc(&d_in, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_sorted, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_out, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_table, TABLE * 4ull)); CUDA_CHECK(cudaMalloc(&d_first, TABLE * 4ull)); CUDA_CHECK(cudaMalloc(&d_slot, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_bits, NWORDS * 4ull)); CUDA_CHECK(cudaMalloc(&d_wc, NWORDS * 4ull)); CUDA_CHECK(cudaMalloc(&d_woff, NWORDS * 4ull));
    CUDA_CHECK(cudaMalloc(&d_count, 4)); CUDA_CHECK(cudaMalloc(&d_flag, N));
    size_t b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, b1, d_in, d_sorted, N, 0, DOMAIN_BITS));
    CUDA_CHECK(cub::DeviceSelect::Unique(nullptr, b2, d_sorted, d_out, d_count, N));
    CUDA_CHECK(cub::DeviceSelect::If(nullptr, b3, d_table, d_out, d_count, static_cast<int>(TABLE), NotEmpty()));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b4, d_wc, d_woff, NWORDS));
    CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, b5, d_in, d_flag, d_out, d_count, N));
    const size_t tmp_bytes = std::max({b1, b2, b3, b4, b5});
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    const unsigned g1 = (N + BLOCK - 1) / BLOCK, gW = numSMs * 8, gWords = (NWORDS + BLOCK - 1) / BLOCK;
    auto clear_table = [&]() { CUDA_CHECK(cudaMemsetAsync(d_table, 0xff, TABLE * 4ull)); };
    auto clear_count = [&]() { CUDA_CHECK(cudaMemsetAsync(d_count, 0, 4)); };
    bool all_ok = true;
    std::vector<unsigned> h(N), got(N);
    for (double ratio : {0.01, 0.5, 1.0}) {
        const unsigned D = static_cast<unsigned>(ratio * N);
        uint32_t s = 99u;
        for (auto& x : h) { s = s * 1664525u + 1013904223u; x = ((s >> 1) % D * 2654435761u) & (DOMAIN - 1); }
        CUDA_CHECK(cudaMemcpy(d_in, h.data(), N * 4ull, cudaMemcpyHostToDevice));
        std::vector<char> seen(DOMAIN, 0);
        std::vector<unsigned> first_order;
        for (unsigned k : h) if (!seen[k]) { seen[k] = 1; first_order.push_back(k); }
        std::vector<unsigned> sorted_ref(first_order);
        std::sort(sorted_ref.begin(), sorted_ref.end());
        const size_t U = sorted_ref.size();
        const uint64_t ref_fp = fp_keys(sorted_ref.data(), U);

        enum Check { SORTED, UNORDERED, STABLE };
        struct S { const char* name; Check check; bool count_on_device; std::function<void()> run; };
        const std::vector<S> st = {
            {"1. Sort + unique (CUB)", SORTED, true, [&]() {
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, d_in, d_sorted, N, 0, DOMAIN_BITS));
                b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::Unique(d_tmp, b, d_sorted, d_out, d_count, N)); }},
            {"2. Hash set, emit on insert", UNORDERED, true, [&]() { clear_table(); clear_count(); u_hash_insert<true><<<gW, BLOCK>>>(d_in, d_table, d_out, d_count); }},
            {"3. Hash set, then compact the table", UNORDERED, true, [&]() {
                clear_table(); u_hash_insert<false><<<gW, BLOCK>>>(d_in, d_table, d_out, d_count);
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::If(d_tmp, b, d_table, d_out, d_count, static_cast<int>(TABLE), NotEmpty())); }},
            {"4. Bitmap, first setter emits", UNORDERED, true, [&]() {
                CUDA_CHECK(cudaMemsetAsync(d_bits, 0, NWORDS * 4ull)); clear_count(); u_bitmap_emit<<<gW, BLOCK>>>(d_in, d_bits, d_out, d_count); }},
            {"5. Bitmap + ordered bit emission (sorted)", SORTED, false, [&]() {
                CUDA_CHECK(cudaMemsetAsync(d_bits, 0, NWORDS * 4ull));
                u_bitmap_mark<<<g1, BLOCK>>>(d_in, d_bits);
                u_word_popc<<<gWords, BLOCK>>>(d_bits, d_wc, NWORDS);
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_wc, d_woff, NWORDS));
                u_bits_emit<<<gWords, BLOCK>>>(d_bits, d_woff, d_out, NWORDS); }},
            {"6. Stable dedup (first occurrence order)", STABLE, true, [&]() {
                clear_table(); CUDA_CHECK(cudaMemsetAsync(d_first, 0x7f, TABLE * 4ull));
                u_stable_insert<<<g1, BLOCK>>>(d_in, d_table, d_first, d_slot);
                u_stable_flags<<<g1, BLOCK>>>(d_first, d_slot, d_flag);
                size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::Flagged(d_tmp, b, d_in, d_flag, d_out, d_count, N)); }},
        };
        std::printf("Key pool = %.0f%% of N (%zu distinct keys among %d)\n", ratio * 100, U, N);
        std::printf("  %-44s %10s %10s %8s\n", "Strategy", "ms", "Mkeys/s", "valid");
        std::printf("  %s\n", std::string(76, '-').c_str());
        for (const S& x : st) {
            x.run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            int cnt = 0;
            if (x.count_on_device) CUDA_CHECK(cudaMemcpy(&cnt, d_count, 4, cudaMemcpyDeviceToHost));
            else {
                int lo = 0, lc = 0;
                CUDA_CHECK(cudaMemcpy(&lo, d_woff + NWORDS - 1, 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&lc, d_wc + NWORDS - 1, 4, cudaMemcpyDeviceToHost));
                cnt = lo + lc;
            }
            bool ok = cnt == static_cast<int>(U);
            if (ok) {
                CUDA_CHECK(cudaMemcpy(got.data(), d_out, U * 4, cudaMemcpyDeviceToHost));
                if (x.check == SORTED) ok = std::equal(sorted_ref.begin(), sorted_ref.end(), got.begin());
                else if (x.check == STABLE) ok = std::equal(first_order.begin(), first_order.end(), got.begin());
                else ok = fp_keys(got.data(), U) == ref_fp;
            }
            all_ok = all_ok && ok;
            const float ms = benchmark(x.run);
            std::printf("  %-44s %10.3f %10.0f %8s\n", x.name, ms, N / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
        }
        std::printf("\n");
    }
    std::printf("7. Distinct-ratio sweep = the three tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_in), static_cast<void*>(d_sorted), static_cast<void*>(d_out), static_cast<void*>(d_table),
                    static_cast<void*>(d_first), static_cast<void*>(d_slot), static_cast<void*>(d_bits), static_cast<void*>(d_wc),
                    static_cast<void*>(d_woff), static_cast<void*>(d_count), static_cast<void*>(d_flag), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — UNIQUE / DEDUP
// ============================================================================
//
//  #  | Strategy                         | Extra memory        | Output order     | Use when
//  ---+----------------------------------+---------------------+------------------+--------------------------------
//  1  | sort + unique                    | sorted copy         | sorted           | sorted output needed, any domain
//  2  | hash set, emit on insert         | table 2 x N         | arbitrary        | DEFAULT unordered, any domain
//  3  | hash set + table compaction      | table 2 x N         | hash order       | when insertion and output are separate
//  4  | bitmap, first setter emits       | domain / 8 bytes    | arbitrary        | small domains, fastest
//  5  | bitmap + ordered emission        | domain / 8 + scan   | sorted           | small domains, sorted output
//  6  | stable (first occurrence)        | table + indices     | first occurrence | drop_duplicates semantics
//
//  THE LESSONS:
//    1. On unsorted data, "first time seen" needs a shared set: hash table (any keys) or bitmap (small domain).
//    2. The atomic's RETURN VALUE (CAS / Or) tells the thread it was first: emit then.
//    3. Marking + ordered compaction of the marks = sorting for free over a dense domain.
// ============================================================================
