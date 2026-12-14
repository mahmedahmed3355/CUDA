// ============================================================================
//  DEVICE-WIDE LSD RADIX SORT — OPTIMIZATION STRATEGIES
// ============================================================================
//  Least-significant-digit radix sort: for each digit of b bits, from the
//  lowest, do a STABLE counting sort on that digit. After 32/b passes the
//  keys are sorted. Each pass is   histogram -> scan -> scatter   (the
//  histogram, scan and scatter patterns of this repository, combined).
//  64M uint32 keys.
//
//  The design question is the digit width b:
//    small b -> many passes over the data (32 passes for b = 1)
//    large b -> 2^b counters per tile (more histogram and scan work,
//               scattered writes to 2^b destinations)
//  and how to keep the scatter coalesced: sort each TILE locally by the
//  digit first, so equal digits form contiguous runs written together
//  (Satish et al., Merrill & Grimshaw).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo srt_radix_sort_optimized.cu -o srt_radix
//  Run:     ./srt_radix
//
//  Strategy list:
//   BASIC
//     1. 1-bit split per pass: flags -> CUB scan -> stable scatter (32 passes x 3 kernels)
//   ADVANCED
//     2. 4-bit digits (8 passes): tile histograms (digit-major) -> scan -> tile-local stable
//        sort (cub::BlockRadixSort on the digit, striped) -> coalesced scatter of digit runs
//     3. 8-bit digits (4 passes): same structure, 256 counters per tile
//     4. CUB DeviceRadixSort::SortKeys (onesweep: decoupled look-back, single scatter pass per digit)
//   COMBINED
//     5. CUB with a reduced bit range (keys < 2^20 -> end_bit = 20: 3 passes instead of 4)
//     6. Key-value pairs (SortPairs, 4-byte values): the cost of moving a payload
//     7. cub::DoubleBuffer: no extra output copy, CUB picks the final buffer
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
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

constexpr int N = 1 << 26;
constexpr int BLOCK = 256, ITEMS = 8, TILE = BLOCK * ITEMS;
constexpr int TILES = N / TILE;


// ============================================================
// 1. ONE-BIT SPLIT
// ============================================================
// Pass b: flag[i] = bit b of key is 0; scan -> zeros before i; scatter:
//   zeros go to scan[i], ones go to zeros_total + (i - scan[i]). Stable.
// Advantages: simplest correct radix sort. Disadvantages: 32 passes, each
//   reading/writing the keys ~3 times (flags, scan, scatter).

__global__ void __launch_bounds__(BLOCK)
r_bit_flags(const unsigned* __restrict__ in, int* __restrict__ flag, int bit)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < N) flag[i] = !((in[i] >> bit) & 1u);
}

__global__ void __launch_bounds__(BLOCK)
r_bit_scatter(const unsigned* __restrict__ in, const int* __restrict__ flag, const int* __restrict__ scan, unsigned* __restrict__ out, int bit)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= N) return;
    const int zeros = scan[N - 1] + flag[N - 1];
    const unsigned k = in[i];
    out[((k >> bit) & 1u) ? zeros + (i - scan[i]) : scan[i]] = k;
}


// ============================================================
// 2 / 3. DIGIT PASSES WITH TILE-LOCAL SORT (b = 4 or 8)
// ============================================================
// Histogram kernel: tile of 2,048 keys -> 2^b counters in shared memory ->
//   counts[digit * TILES + tile]  (digit-major: a scan over this array
//   gives, for every (digit, tile), the number of keys with a smaller
//   digit anywhere + the same digit in earlier tiles = the global start).
// Scatter kernel: load the tile, sort it by the digit with
//   cub::BlockRadixSort (stable, only b bits, STRIPED output so lane k of a
//   warp holds consecutive positions), compute the tile's digit starts
//   (exclusive scan of the tile histogram), and write
//   out[global_start[d][tile] + (pos - tile_start[d])].
//   Keys of one digit are contiguous in the sorted tile -> runs of
//   consecutive addresses -> coalesced writes.

template <int BITS>
__global__ void __launch_bounds__(BLOCK)
r_digit_hist(const unsigned* __restrict__ in, int* __restrict__ counts, int shift)
{
    constexpr int RADIX = 1 << BITS;
    __shared__ int h[RADIX];
    for (int d = threadIdx.x; d < RADIX; d += BLOCK) h[d] = 0;
    __syncthreads();
    const size_t base = static_cast<size_t>(blockIdx.x) * TILE;
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) atomicAdd(&h[(in[base + q * BLOCK + threadIdx.x] >> shift) & (RADIX - 1)], 1);
    __syncthreads();
    for (int d = threadIdx.x; d < RADIX; d += BLOCK) counts[d * TILES + blockIdx.x] = h[d];
}

template <int BITS>
__global__ void __launch_bounds__(BLOCK)
r_digit_scatter(const unsigned* __restrict__ in, const int* __restrict__ offsets, unsigned* __restrict__ out, int shift)
{
    constexpr int RADIX = 1 << BITS;
    using Sort = cub::BlockRadixSort<unsigned, BLOCK, ITEMS>;
    __shared__ typename Sort::TempStorage tmp;
    __shared__ int h[RADIX], start[RADIX];
    for (int d = threadIdx.x; d < RADIX; d += BLOCK) h[d] = 0;
    const size_t base = static_cast<size_t>(blockIdx.x) * TILE;
    unsigned k[ITEMS];
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) k[q] = in[base + threadIdx.x * ITEMS + q];      // blocked load (keeps stability)
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) atomicAdd(&h[(k[q] >> shift) & (RADIX - 1)], 1);
    __syncthreads();
    if (threadIdx.x == 0) { int run = 0; for (int d = 0; d < RADIX; ++d) { start[d] = run; run += h[d]; } }
    Sort(tmp).SortBlockedToStriped(k, shift, shift + BITS);       // stable sort of the tile by this digit only
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) {
        const int pos = q * BLOCK + threadIdx.x;                  // striped position in the sorted tile
        const int d = (k[q] >> shift) & (RADIX - 1);
        out[offsets[d * TILES + blockIdx.x] + (pos - start[d])] = k[q];
    }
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
    std::printf("GPU: %s. N = %d uint32 keys. Times exclude restoring the unsorted input.\n\n", prop.name, N);

    std::vector<unsigned> h(N), hv(N);
    uint32_t s = 9u;
    for (auto& x : h) { s = s * 1664525u + 1013904223u; x = s ^ (s >> 13); }
    std::iota(hv.begin(), hv.end(), 0u);
    std::vector<unsigned> ref(h);
    std::sort(ref.begin(), ref.end());

    unsigned *d_orig, *d_a, *d_b, *d_vorig, *d_va, *d_vb;
    int *d_flag, *d_scan, *d_counts, *d_offsets;
    CUDA_CHECK(cudaMalloc(&d_orig, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_a, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_b, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_vorig, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_va, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_vb, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_flag, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_scan, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_counts, 256ull * TILES * 4)); CUDA_CHECK(cudaMalloc(&d_offsets, 256ull * TILES * 4));
    CUDA_CHECK(cudaMemcpy(d_orig, h.data(), N * 4ull, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vorig, hv.data(), N * 4ull, cudaMemcpyHostToDevice));
    size_t b1 = 0, b2 = 0, b3 = 0, b4 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b1, d_flag, d_scan, N));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b2, d_counts, d_offsets, 256 * TILES));
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, b3, d_a, d_b, N));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, b4, d_a, d_b, d_va, d_vb, N));
    const size_t tmp_bytes = std::max({b1, b2, b3, b4});
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    const unsigned g = N / BLOCK;
    unsigned* result = nullptr;                                   // which buffer holds the sorted keys
    auto reset = [&]() { CUDA_CHECK(cudaMemcpyAsync(d_a, d_orig, N * 4ull, cudaMemcpyDeviceToDevice)); };
    auto reset_kv = [&]() { reset(); CUDA_CHECK(cudaMemcpyAsync(d_va, d_vorig, N * 4ull, cudaMemcpyDeviceToDevice)); };

    auto one_bit = [&]() {
        unsigned *src = d_a, *dst = d_b;
        for (int bit = 0; bit < 32; ++bit) {
            r_bit_flags<<<g, BLOCK>>>(src, d_flag, bit);
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_flag, d_scan, N));
            r_bit_scatter<<<g, BLOCK>>>(src, d_flag, d_scan, dst, bit);
            std::swap(src, dst);
        }
        result = src;
    };
    auto digits = [&](auto bits_tag) {
        constexpr int BITS = decltype(bits_tag)::value;
        unsigned *src = d_a, *dst = d_b;
        for (int shift = 0; shift < 32; shift += BITS) {
            r_digit_hist<BITS><<<TILES, BLOCK>>>(src, d_counts, shift);
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_counts, d_offsets, (1 << BITS) * TILES));
            r_digit_scatter<BITS><<<TILES, BLOCK>>>(src, d_offsets, dst, shift);
            std::swap(src, dst);
        }
        result = src;
    };
    struct S { const char* name; bool kv; const std::vector<unsigned>* want; std::function<void()> run; };
    std::vector<unsigned> ref20(h);
    for (auto& x : ref20) x &= (1u << 20) - 1;
    std::vector<unsigned> h20(ref20);
    std::sort(ref20.begin(), ref20.end());
    const std::vector<S> st = {
        {"1. 1-bit split (32 passes)", false, &ref, one_bit},
        {"2. 4-bit digits + tile-local sort (8 passes)", false, &ref, [&]() { digits(std::integral_constant<int, 4>()); }},
        {"3. 8-bit digits + tile-local sort (4 passes)", false, &ref, [&]() { digits(std::integral_constant<int, 8>()); }},
        {"4. CUB DeviceRadixSort::SortKeys", false, &ref, [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, d_a, d_b, N)); result = d_b; }},
        {"6. CUB SortPairs (4-byte values)", true, &ref, [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, b, d_a, d_b, d_va, d_vb, N)); result = d_b; }},
        {"7. CUB SortKeys with DoubleBuffer", false, &ref, [&]() {
            cub::DoubleBuffer<unsigned> db(d_a, d_b);
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, db, N));
            result = db.Current(); }},
    };
    bool all_ok = true;
    std::vector<unsigned> got(N), gv(N);
    std::printf("  %-48s %10s %12s %8s\n", "Strategy", "ms", "Mkeys/s", "sorted");
    std::printf("  %s\n", std::string(82, '-').c_str());
    for (const S& x : st) {
        if (x.kv) reset_kv(); else reset();
        x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), result, N * 4ull, cudaMemcpyDeviceToHost));
        bool ok = got == *x.want;
        if (ok && x.kv) {                                         // values must follow their keys (stable: original index)
            CUDA_CHECK(cudaMemcpy(gv.data(), d_vb, N * 4ull, cudaMemcpyDeviceToHost));
            for (int i = 0; i < N && ok; i += 97) ok = h[gv[i]] == got[i] && (i == 0 || got[i - 1] != got[i] || gv[i - 1] < gv[i]);
        }
        all_ok = all_ok && ok;
        const float ms = time_with_reset(x.run, x.kv ? std::function<void()>(reset_kv) : std::function<void()>(reset));
        std::printf("  %-48s %10.3f %12.0f %8s\n", x.name, ms, N / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
    }
    // 5. reduced bit range: keys known to be < 2^20
    {
        CUDA_CHECK(cudaMemcpy(d_orig, h20.data(), N * 4ull, cudaMemcpyHostToDevice));
        auto full = [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, d_a, d_b, N)); };
        auto r20 = [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, d_a, d_b, N, 0, 20)); };
        reset(); r20(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_b, N * 4ull, cudaMemcpyDeviceToHost));
        const bool ok = got == ref20;
        all_ok = all_ok && ok;
        const float m32 = time_with_reset(full, reset), m20 = time_with_reset(r20, reset);
        std::printf("\n  5. Keys < 2^20: CUB with bits [0, 32) %.3f ms, with bits [0, 20) %.3f ms (%s)\n", m32, m20, ok ? "sorted" : "NOT SORTED");
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_orig), static_cast<void*>(d_a), static_cast<void*>(d_b), static_cast<void*>(d_vorig),
                    static_cast<void*>(d_va), static_cast<void*>(d_vb), static_cast<void*>(d_flag), static_cast<void*>(d_scan),
                    static_cast<void*>(d_counts), static_cast<void*>(d_offsets), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — RADIX SORT
// ============================================================================
//
//  #  | Strategy                          | Passes | Per pass                               | Use when
//  ---+-----------------------------------+--------+----------------------------------------+-----------------------
//  1  | 1-bit split                       | 32     | flags + device scan + scatter          | teaching only
//  2  | 4-bit digits + tile sort          | 8      | tile hist + scan + local sort + scatter| hand-written baseline
//  3  | 8-bit digits + tile sort          | 4      | same, 256 bins                         | best hand-written
//  4  | CUB onesweep                      | 4      | single pass per digit (look-back)      | DEFAULT
//  5  | reduced bit range                 | ceil(bits/8) | —                                | known key range
//  6  | key-value pairs                   | 4      | moves 8 B per element                  | sort by key with payload
//  7  | DoubleBuffer                      | 4      | no extra copy, half the temp memory    | memory-tight sorts
//
//  THE LESSONS:
//    1. Radix sort = histogram + scan + scatter per digit; the digit width trades passes for bins.
//    2. Sort each tile locally by the digit before scattering: writes become contiguous runs.
//    3. Sort only the bits you need, and move small payloads (indices) instead of big ones.
// ============================================================================
