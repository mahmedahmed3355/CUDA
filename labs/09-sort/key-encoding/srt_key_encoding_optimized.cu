// ============================================================================
//  KEY ENCODING FOR RADIX SORT: FLOATS, SIGNED, DESCENDING, COMPOSITE, FP16
// ============================================================================
//  Radix sort compares raw BITS as unsigned integers. To sort other key
//  types with it, map each key to an unsigned integer whose unsigned order
//  equals the desired order (an order-preserving bijection):
//    signed int   : flip the sign bit                          x ^ 0x80000000
//    float        : negative -> flip ALL bits, positive -> flip the sign bit
//    descending   : invert all bits of the encoded key          ~enc(x)
//    composite    : concatenate encoded fields, most significant first
//                   (category asc, then score desc) -> one 64-bit key
//    fp16         : the same float trick on 16 bits -> 2 radix passes
//  The alternative is a comparison sort with a custom comparator (merge
//  sort): fully general but O(N log N). N = 32M keys.
//  (NaN is not ordered by '<'; the encoding puts +NaN after +inf.)
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo srt_key_encoding_optimized.cu -o srt_keys
//  Run:     ./srt_keys
//
//  Strategy list:
//   FLOAT KEYS (with negatives, +-0, denormals, +-inf)
//     1. Comparison sort: CUB DeviceMergeSort with operator< on float
//     2. Manual encoding: encode kernel -> uint32 radix sort -> decode kernel
//     3. CUB DeviceRadixSort directly on float (CUB applies the same bit trick internally)
//   ORDER
//     4. Descending: CUB SortKeysDescending vs encoding with ~enc(x) and an ascending sort
//   COMPOSITE KEYS (category asc, score desc, stable)
//     5a. Merge sort of structs with a lexicographic comparator
//     5b. One 64-bit encoded key (category << 32 | ~enc(score)), radix SortPairs on 36 bits
//         with the original index as value, then gather the records
//   NARROW KEYS
//     6. fp16 keys: 16-bit encoding -> 2 radix passes (vs 4 for fp32)
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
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

constexpr int N = 1 << 25;
constexpr int BLOCK = 256;

__host__ __device__ __forceinline__ unsigned enc_f32(unsigned b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
__host__ __device__ __forceinline__ unsigned dec_f32(unsigned e) { return (e & 0x80000000u) ? (e & 0x7fffffffu) : ~e; }
__host__ __device__ __forceinline__ unsigned short enc_f16(unsigned short b) { return (b & 0x8000u) ? static_cast<unsigned short>(~b) : static_cast<unsigned short>(b | 0x8000u); }

struct LessF { __host__ __device__ bool operator()(const float& a, const float& b) const { return a < b; } };
struct Item { float score; int cat; int idx; };
struct ItemOrder {
    __host__ __device__ bool operator()(const Item& a, const Item& b) const
    {
        if (a.cat != b.cat) return a.cat < b.cat;
        if (a.score != b.score) return a.score > b.score;
        return a.idx < b.idx;
    }
};


// ============================================================
// 2. ENCODE / DECODE KERNELS
// ============================================================
// Definition: reinterpret the float bits, apply the order-preserving map,
//   radix-sort as uint32, map back. DESC inverts the encoded bits.
// Idea: one extra read+write pass each way buys O(N) radix sorting for any
//   fixed-width key type.

template <bool DESC>
__global__ void __launch_bounds__(BLOCK)
k_encode(const float* __restrict__ in, unsigned* __restrict__ out)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < N) { const unsigned e = enc_f32(__float_as_uint(in[i])); out[i] = DESC ? ~e : e; }
}

template <bool DESC>
__global__ void __launch_bounds__(BLOCK)
k_decode(const unsigned* __restrict__ in, float* __restrict__ out)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < N) out[i] = __uint_as_float(dec_f32(DESC ? ~in[i] : in[i]));
}


// ============================================================
// 5b. COMPOSITE KEY
// ============================================================
// key = category (4 bits) << 32 | ~enc(score)  -> unsigned order = category
// ascending, then score DESCENDING; radix sort is stable, so equal
// (category, score) keep the input order = ascending index. Only 36 bits
// carry information: sort bits [0, 36) -> 5 passes instead of 8.

__global__ void __launch_bounds__(BLOCK)
k_composite(const Item* __restrict__ it, unsigned long long* __restrict__ key, int* __restrict__ idx, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n) return;
    key[i] = (static_cast<unsigned long long>(it[i].cat) << 32) | static_cast<unsigned>(~enc_f32(__float_as_uint(it[i].score)));
    idx[i] = i;
}

__global__ void __launch_bounds__(BLOCK)
k_gather_items(const Item* __restrict__ it, const int* __restrict__ order, Item* __restrict__ out, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) out[i] = it[order[i]];
}

__global__ void __launch_bounds__(BLOCK)
k_encode_f16(const __half* __restrict__ in, unsigned short* __restrict__ out)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < N) out[i] = enc_f16(__half_as_ushort(in[i]));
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

static bool same_values(const std::vector<float>& a, const std::vector<float>& b)
{
    for (size_t i = 0; i < a.size(); ++i) if (!(a[i] == b[i])) return false;   // -0 == +0 by value
    return true;
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s. N = %d keys. Times exclude restoring the input.\n\n", prop.name, N);

    // floats: mixed magnitudes and signs, plus special values
    std::vector<float> hf(N);
    uint32_t s = 21u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    for (auto& x : hf) {
        const double u = (rnd() >> 8) / 16777216.0;
        x = static_cast<float>((u - 0.5) * std::pow(10.0, static_cast<int>(rnd() % 12) - 6));
    }
    const float specials[] = {0.0f, -0.0f, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
                              std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest()};
    for (int k = 0; k < 8; ++k) hf[static_cast<size_t>(k) * 1000003] = specials[k];
    std::vector<float> ref(hf), refd(hf);
    std::sort(ref.begin(), ref.end());
    std::sort(refd.begin(), refd.end(), [](float a, float b) { return a > b; });

    float *d_forig, *d_fa, *d_fb;
    unsigned *d_ua, *d_ub;
    CUDA_CHECK(cudaMalloc(&d_forig, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_fa, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_fb, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_ua, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_ub, N * 4ull));
    CUDA_CHECK(cudaMemcpy(d_forig, hf.data(), N * 4ull, cudaMemcpyHostToDevice));
    size_t b1 = 0, b2 = 0, b3 = 0, b4 = 0;
    CUDA_CHECK(cub::DeviceMergeSort::SortKeys(nullptr, b1, d_fa, N, LessF()));
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, b2, d_ua, d_ub, N));
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, b3, d_fa, d_fb, N));
    CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(nullptr, b4, d_fa, d_fb, N));
    const size_t tmp_bytes = std::max({b1, b2, b3, b4});
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
    auto reset = [&]() { CUDA_CHECK(cudaMemcpyAsync(d_fa, d_forig, N * 4ull, cudaMemcpyDeviceToDevice)); };
    const unsigned g = N / BLOCK;

    float* result = nullptr;
    struct S { const char* name; bool desc; std::function<void()> run; };
    const std::vector<S> st = {
        {"1. CUB merge sort, operator< on float", false, [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceMergeSort::SortKeys(d_tmp, b, d_fa, N, LessF())); result = d_fa; }},
        {"2. Encode -> uint32 radix -> decode", false, [&]() {
            k_encode<false><<<g, BLOCK>>>(d_fa, d_ua);
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, d_ua, d_ub, N));
            k_decode<false><<<g, BLOCK>>>(d_ub, d_fb); result = d_fb; }},
        {"3. CUB radix directly on float", false, [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, d_fa, d_fb, N)); result = d_fb; }},
        {"4a. Descending: CUB SortKeysDescending", true, [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeysDescending(d_tmp, b, d_fa, d_fb, N)); result = d_fb; }},
        {"4b. Descending: ~enc(x) + ascending radix", true, [&]() {
            k_encode<true><<<g, BLOCK>>>(d_fa, d_ua);
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_tmp, b, d_ua, d_ub, N));
            k_decode<true><<<g, BLOCK>>>(d_ub, d_fb); result = d_fb; }},
    };
    bool all_ok = true;
    std::vector<float> got(N);
    std::printf("  %-48s %10s %12s %8s\n", "Strategy (float keys)", "ms", "Mkeys/s", "sorted");
    std::printf("  %s\n", std::string(82, '-').c_str());
    for (const S& x : st) {
        reset(); x.run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), result, N * 4ull, cudaMemcpyDeviceToHost));
        const bool ok = same_values(got, x.desc ? refd : ref);
        all_ok = all_ok && ok;
        const float ms = time_with_reset(x.run, reset);
        std::printf("  %-48s %10.3f %12.0f %8s\n", x.name, ms, N / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
    }

    // ---------------- 5. composite keys ----------------
    {
        const int NI = 1 << 23;
        std::vector<Item> items(NI);
        for (int i = 0; i < NI; ++i) items[i] = {static_cast<float>(static_cast<int>(rnd() % 20000) - 10000) * 0.01f, static_cast<int>(rnd() % 16), i};
        std::vector<Item> iref(items);
        std::sort(iref.begin(), iref.end(), ItemOrder());
        Item *d_iorig, *d_ia, *d_ib;
        unsigned long long *d_k, *d_k2;
        int *d_idx, *d_idx2;
        CUDA_CHECK(cudaMalloc(&d_iorig, NI * 12ull)); CUDA_CHECK(cudaMalloc(&d_ia, NI * 12ull)); CUDA_CHECK(cudaMalloc(&d_ib, NI * 12ull));
        CUDA_CHECK(cudaMalloc(&d_k, NI * 8ull)); CUDA_CHECK(cudaMalloc(&d_k2, NI * 8ull));
        CUDA_CHECK(cudaMalloc(&d_idx, NI * 4ull)); CUDA_CHECK(cudaMalloc(&d_idx2, NI * 4ull));
        CUDA_CHECK(cudaMemcpy(d_iorig, items.data(), NI * 12ull, cudaMemcpyHostToDevice));
        size_t c1 = 0, c2 = 0;
        CUDA_CHECK(cub::DeviceMergeSort::SortKeys(nullptr, c1, d_ia, NI, ItemOrder()));
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, c2, d_k, d_k2, d_idx, d_idx2, NI, 0, 36));
        void* d_ct = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ct, std::max(c1, c2)));
        auto ireset = [&]() { CUDA_CHECK(cudaMemcpyAsync(d_ia, d_iorig, NI * 12ull, cudaMemcpyDeviceToDevice)); };
        Item* iresult = nullptr;
        const unsigned gi = (NI + BLOCK - 1) / BLOCK;
        const std::vector<std::pair<const char*, std::function<void()>>> cst = {
            {"5a. Merge sort, lexicographic comparator", [&]() { size_t b = std::max(c1, c2); CUDA_CHECK(cub::DeviceMergeSort::SortKeys(d_ct, b, d_ia, NI, ItemOrder())); iresult = d_ia; }},
            {"5b. 64-bit composite key, radix on 36 bits", [&]() {
                k_composite<<<gi, BLOCK>>>(d_ia, d_k, d_idx, NI);
                size_t b = std::max(c1, c2); CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_ct, b, d_k, d_k2, d_idx, d_idx2, NI, 0, 36));
                k_gather_items<<<gi, BLOCK>>>(d_ia, d_idx2, d_ib, NI); iresult = d_ib; }},
        };
        std::printf("\n  %-48s %10s %12s %8s\n", "Composite: category asc, score desc (8M items)", "ms", "Mitems/s", "sorted");
        std::vector<Item> ig(NI);
        for (const auto& [name, run] : cst) {
            ireset(); run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(ig.data(), iresult, NI * 12ull, cudaMemcpyDeviceToHost));
            const bool ok = std::memcmp(ig.data(), iref.data(), NI * 12ull) == 0;
            all_ok = all_ok && ok;
            const float ms = time_with_reset(run, ireset);
            std::printf("  %-48s %10.3f %12.0f %8s\n", name, ms, NI / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
        }
        for (void* p : {static_cast<void*>(d_iorig), static_cast<void*>(d_ia), static_cast<void*>(d_ib), static_cast<void*>(d_k),
                        static_cast<void*>(d_k2), static_cast<void*>(d_idx), static_cast<void*>(d_idx2), d_ct})
            CUDA_CHECK(cudaFree(p));
    }

    // ---------------- 6. fp16 keys ----------------
    {
        std::vector<__half> hh(N);
        for (int i = 0; i < N; ++i) hh[i] = __float2half(hf[i] > 60000.f ? 60000.f : (hf[i] < -60000.f ? -60000.f : hf[i]));
        std::vector<float> href(N);
        for (int i = 0; i < N; ++i) href[i] = __half2float(hh[i]);
        std::sort(href.begin(), href.end());
        __half* d_h;
        unsigned short *d_sa, *d_sb;
        CUDA_CHECK(cudaMalloc(&d_h, N * 2ull)); CUDA_CHECK(cudaMalloc(&d_sa, N * 2ull)); CUDA_CHECK(cudaMalloc(&d_sb, N * 2ull));
        CUDA_CHECK(cudaMemcpy(d_h, hh.data(), N * 2ull, cudaMemcpyHostToDevice));
        size_t hb = 0;
        CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, hb, d_sa, d_sb, N));
        void* d_ht = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ht, hb));
        auto run16 = [&]() { k_encode_f16<<<g, BLOCK>>>(d_h, d_sa); size_t b = hb; CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_ht, b, d_sa, d_sb, N)); };
        auto nothing = [&]() {};
        run16(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<unsigned short> e(N);
        CUDA_CHECK(cudaMemcpy(e.data(), d_sb, N * 2ull, cudaMemcpyDeviceToHost));
        bool ok = true;
        for (int i = 0; i < N && ok; ++i) {
            const unsigned short b = (e[i] & 0x8000u) ? static_cast<unsigned short>(e[i] & 0x7fffu) : static_cast<unsigned short>(~e[i]);
            __half x; std::memcpy(&x, &b, 2);
            ok = __half2float(x) == href[i];
        }
        all_ok = all_ok && ok;
        const float ms = time_with_reset(run16, nothing);
        std::printf("\n  6. fp16 keys: encode + 16-bit radix (2 passes): %.3f ms, %.0f Mkeys/s (%s)\n", ms, N / (ms * 1e-3) / 1e6, ok ? "sorted" : "NOT SORTED");
        CUDA_CHECK(cudaFree(d_h)); CUDA_CHECK(cudaFree(d_sa)); CUDA_CHECK(cudaFree(d_sb)); CUDA_CHECK(cudaFree(d_ht));
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_forig), static_cast<void*>(d_fa), static_cast<void*>(d_fb), static_cast<void*>(d_ua), static_cast<void*>(d_ub), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — KEY ENCODING
// ============================================================================
//
//  #   | Strategy                            | Algorithm       | Extra passes     | Use when
//  ----+-------------------------------------+-----------------+------------------+------------------------------
//  1   | merge sort, operator<               | O(N log N)      | —                | any comparator
//  2   | manual float encoding + radix       | O(N) x 4 passes | encode + decode  | custom key types
//  3   | CUB radix on float                  | O(N) x 4 passes | none (internal)  | DEFAULT for floats/ints
//  4a  | CUB descending                      | same            | none             | descending order
//  4b  | ~enc(x) + ascending                 | same            | encode + decode  | mixed asc/desc fields
//  5a  | merge sort, lexicographic           | O(N log N)      | —                | complex orders
//  5b  | 64-bit composite key, 36 bits       | 5 passes        | encode + gather  | DEFAULT multi-field sort
//  6   | fp16 encoding                       | 2 passes        | encode           | narrow keys (logits, scores)
//
//  THE LESSONS:
//    1. Any fixed-width order can be mapped to unsigned bits: then radix sort applies.
//    2. Multi-field orders = concatenated encoded fields; sort only the bits that are used.
//    3. Narrower keys = fewer radix passes.
// ============================================================================
