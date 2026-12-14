// ============================================================================
//  BASIC GATHER  out[i] = src[idx[i]] — OPTIMIZATION STRATEGIES
// ============================================================================
//  GATHER: every output element READS from a data-dependent location.
//      out[i] = src[idx[i]]          (reads irregular, writes contiguous)
//  It is the core of embedding lookups, table lookups (LUTs), sparse matrix
//  products (x[col[j]]), permutations, index_select / torch.take, texture
//  sampling, and every "pull"-style graph algorithm.
//
//  Why it is hard: DRAM and L2 move data in 32-byte SECTORS (and 128-byte
//  lines). A coalesced warp load uses all 32 bytes of each sector; a random
//  4-byte gather uses 4 of 32 -> at best 1/8 of the bandwidth. The speed of a
//  gather is decided by the LOCALITY of the indices, not by the kernel code.
//  The optimizations therefore attack (a) latency (more loads in flight),
//  (b) locality (reorder the work), (c) caching (keep the source on chip).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo gs_gather_basic_optimized.cu -o gs_gather
//  Run:     ./gs_gather
//
//  Strategy list:
//   BASIC
//     1. Contiguous copy out[i] = src[i] (the roofline: what a perfect gather would cost)
//     2. Naive gather, one element per thread
//     3. Read-only data path (__ldg) for the irregular reads
//   ADVANCED
//     4. ILP: 4 elements per thread, int4 index load, 4 independent gathers in flight
//     5. Sorted gather: sort (idx, position) once, gather in index order, scatter back
//        (the sort is paid once and reused when the same index set is gathered repeatedly)
//     6. L2 persisting access-policy window on a small source table (Ampere+)
//   COMBINED
//     7. Locality sweep: sequential / strided / window-random (4 KB windows) / fully random indices
//     8. Element-size sweep: 4 B / 8 B / 16 B elements (sector efficiency)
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

constexpr int BLOCK = 256;


// ============================================================
// 1. CONTIGUOUS COPY (roofline reference)
// ============================================================
// Not a gather: out[i] = src[i]. Reads 4 B + writes 4 B per element with
// perfect coalescing. A gather moves at least the same bytes plus the index
// (4 B), so (copy bytes + index bytes) / copy-bandwidth is its lower bound.

__global__ void __launch_bounds__(BLOCK)
g_copy(const float* __restrict__ src, float* __restrict__ out, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) out[i] = src[i];
}


// ============================================================
// 2. NAIVE GATHER
// ============================================================
// Definition: thread i loads idx[i] (coalesced), then src[idx[i]] (irregular),
//   and stores out[i] (coalesced).
// Idea: the obvious mapping: parallel over OUTPUTS, so writes are contiguous
//   and no two threads write the same place (no races, no atomics).
// Advantages: simple, race-free. Disadvantages: one dependent irregular load
//   per thread; the load waits for the index load (two round trips).

__global__ void __launch_bounds__(BLOCK)
g_naive(const float* src, const int* idx, float* out, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) out[i] = src[idx[i]];
}


// ============================================================
// 3. READ-ONLY DATA PATH (__ldg)
// ============================================================
// Definition: the irregular load goes through the non-coherent read-only
//   path (LDG.E.CONSTANT) with const __restrict__ + __ldg.
// Idea: the compiler may then cache the line in L1/texture cache and does
//   not have to assume `out` aliases `src`.
// Advantages: free; helps when nearby threads hit the same lines.
// Disadvantages: little gain for fully random indices (no reuse to cache).

__global__ void __launch_bounds__(BLOCK)
g_ldg(const float* __restrict__ src, const int* __restrict__ idx, float* __restrict__ out, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) out[i] = __ldg(&src[__ldg(&idx[i])]);
}


// ============================================================
// 4. ILP: 4 ELEMENTS PER THREAD
// ============================================================
// Definition: each thread loads 4 indices with one int4 load, issues 4
//   independent gathers, then stores a float4.
// Idea: a gather is LATENCY-bound (each load is a separate DRAM sector);
//   independent loads in flight per thread hide the latency (Little's law:
//   bytes in flight = bandwidth x latency).
// Advantages: fewer instructions, more memory-level parallelism.
// Disadvantages: n must be a multiple of 4 (tail handled separately);
//   more registers.

__global__ void __launch_bounds__(BLOCK)
g_ilp4(const float* __restrict__ src, const int4* __restrict__ idx4, float4* __restrict__ out4, int n4)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n4) return;
    const int4 k = idx4[i];
    float4 v;
    v.x = __ldg(&src[k.x]); v.y = __ldg(&src[k.y]); v.z = __ldg(&src[k.z]); v.w = __ldg(&src[k.w]);
    out4[i] = v;
}


// ============================================================
// 5. SORTED GATHER (reorder the work for locality)
// ============================================================
// Definition: once: sort the pairs (idx[i], i) by idx. Then every gather
//   reads src in INCREASING address order (sorted_idx is monotone, so a
//   warp reads nearby addresses -> few sectors), and writes the value to
//   its original position out[pos[j]] (an irregular WRITE instead).
// Idea: trade an irregular read for an irregular write; writes are
//   "fire and forget" (no latency stall), reads stall the warp.
// Advantages: big win when the same index set is reused (sparse matrix
//   with fixed structure, fixed permutation, repeated lookups).
// Disadvantages: the sort costs more than one gather; output scattered.

__global__ void __launch_bounds__(BLOCK)
g_sorted(const float* __restrict__ src, const int* __restrict__ sidx, const int* __restrict__ pos, float* __restrict__ out, int n)
{
    const int j = blockIdx.x * BLOCK + threadIdx.x;
    if (j < n) out[pos[j]] = __ldg(&src[sidx[j]]);
}


// ============================================================
// 8. ELEMENT-SIZE SWEEP (generic element type)
// ============================================================
// Gathering wider elements uses more of each 32-byte sector: 4 B uses 1/8,
// 16 B uses 1/2. This is why embedding rows, AoS records and float4 data
// gather far better than scalars.

template <typename T>
__global__ void __launch_bounds__(BLOCK)
g_typed(const T* __restrict__ src, const int* __restrict__ idx, T* __restrict__ out, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) out[i] = src[__ldg(&idx[i])];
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
    const int iterations = one_ms > 100.0f ? 2 : (one_ms > 5.0f ? 10 : 50);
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

enum Pattern { SEQUENTIAL, STRIDED, WINDOW, RANDOM };
static const char* pattern_name(Pattern p)
{
    return p == SEQUENTIAL ? "sequential" : p == STRIDED ? "strided (x33)" : p == WINDOW ? "window-random 4KB" : "fully random";
}

static void make_indices(std::vector<int>& idx, int src_n, Pattern p, uint32_t seed)
{
    uint32_t s = seed;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s >> 1; };
    const int n = static_cast<int>(idx.size());
    for (int i = 0; i < n; ++i) {
        switch (p) {
        case SEQUENTIAL: idx[i] = i % src_n; break;
        case STRIDED:    idx[i] = static_cast<int>((static_cast<long long>(i) * 33) % src_n); break;
        case WINDOW:     idx[i] = static_cast<int>(((i / 1024) * 1024 + rnd() % 1024) % src_n); break;   // random inside 1024 floats
        default:         idx[i] = static_cast<int>(rnd() % static_cast<unsigned>(src_n)); break;
        }
    }
}

int main()
{
    const int N = 1 << 25;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s, L2 = %d MB. N = %d gathers of float from a %d-element source.\n", prop.name, prop.l2CacheSize >> 20, N, N);
    std::printf("Effective GB/s counts idx (4 B) + useful src bytes (4 B) + out (4 B) per element.\n\n");

    std::vector<float> hsrc(N);
    for (int i = 0; i < N; ++i) hsrc[i] = static_cast<float>(i % 1000003) * 0.5f;
    float *d_src, *d_out;
    int *d_idx, *d_sidx, *d_pos, *d_iota;
    CUDA_CHECK(cudaMalloc(&d_src, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_out, N * 16ull));
    CUDA_CHECK(cudaMalloc(&d_idx, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_sidx, N * 4ull));
    CUDA_CHECK(cudaMalloc(&d_pos, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_iota, N * 4ull));
    CUDA_CHECK(cudaMemcpy(d_src, hsrc.data(), N * 4ull, cudaMemcpyHostToDevice));
    std::vector<int> iota(N);
    std::iota(iota.begin(), iota.end(), 0);
    CUDA_CHECK(cudaMemcpy(d_iota, iota.data(), N * 4ull, cudaMemcpyHostToDevice));
    size_t sort_bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_idx, d_sidx, d_iota, d_pos, N));
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, sort_bytes));

    const unsigned g = (N + BLOCK - 1) / BLOCK, g4 = (N / 4 + BLOCK - 1) / BLOCK;
    const double bytes = 12.0 * N;
    bool all_ok = true;
    std::vector<float> got(N), ref(N);
    std::vector<int> hidx(N);

    for (Pattern p : {SEQUENTIAL, STRIDED, WINDOW, RANDOM}) {
        make_indices(hidx, N, p, 99u + p);
        for (int i = 0; i < N; ++i) ref[i] = hsrc[hidx[i]];
        CUDA_CHECK(cudaMemcpy(d_idx, hidx.data(), N * 4ull, cudaMemcpyHostToDevice));
        auto do_sort = [&]() {
            size_t b = sort_bytes;
            CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_tmp, b, d_idx, d_sidx, d_iota, d_pos, N));
        };
        const std::vector<std::pair<const char*, std::function<void()>>> st = {
            {"2. Naive gather",                     [&]() { g_naive<<<g, BLOCK>>>(d_src, d_idx, d_out, N); }},
            {"3. Read-only path (__ldg)",           [&]() { g_ldg<<<g, BLOCK>>>(d_src, d_idx, d_out, N); }},
            {"4. ILP x4 (int4 indices, float4 out)", [&]() { g_ilp4<<<g4, BLOCK>>>(d_src, reinterpret_cast<const int4*>(d_idx), reinterpret_cast<float4*>(d_out), N / 4); }},
            {"5a. Sorted gather incl. sort",        [&]() { do_sort(); g_sorted<<<g, BLOCK>>>(d_src, d_sidx, d_pos, d_out, N); }},
            {"5b. Sorted gather, sort reused",      [&]() { g_sorted<<<g, BLOCK>>>(d_src, d_sidx, d_pos, d_out, N); }},
        };
        std::printf("Indices: %s\n", pattern_name(p));
        std::printf("  %-40s %10s %12s %8s\n", "Strategy", "ms", "eff. GB/s", "exact");
        std::printf("  %s\n", std::string(74, '-').c_str());
        if (p == SEQUENTIAL) {
            const float ms = benchmark([&]() { g_copy<<<g, BLOCK>>>(d_src, d_out, N); });
            std::printf("  %-40s %10.3f %12.1f %8s\n", "1. Contiguous copy (roofline, 8 B/elem)", ms, 8.0 * N / (ms * 1e-3) / 1e9, "-");
        }
        do_sort();                                                // 5b needs a valid sort result
        for (const auto& [name, run] : st) {
            CUDA_CHECK(cudaMemset(d_out, 0, N * 4ull));
            run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, N * 4ull, cudaMemcpyDeviceToHost));
            const bool ok = got == ref;
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-40s %10.3f %12.1f %8s\n", name, ms, bytes / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
        }
        std::printf("\n");
    }

    // ---------------- 6. L2 persistence on a small, hot source table ----------------
    {
        const int SMALL = std::max(1 << 16, std::min(prop.persistingL2CacheMaxSize, prop.l2CacheSize / 2) / 4);
        std::vector<int> sidx(N);
        make_indices(sidx, SMALL, RANDOM, 7u);
        for (int i = 0; i < N; ++i) ref[i] = hsrc[sidx[i]];
        CUDA_CHECK(cudaMemcpy(d_idx, sidx.data(), N * 4ull, cudaMemcpyHostToDevice));
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));
        auto run = [&]() { g_ldg<<<g, BLOCK, 0, stream>>>(d_src, d_idx, d_out, N); };
        const float ms_plain = benchmark(run);
        float ms_persist = -1.0f;
        if (prop.persistingL2CacheMaxSize > 0) {
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(SMALL) * 4));
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr = d_src;
            attr.accessPolicyWindow.num_bytes = static_cast<size_t>(SMALL) * 4;
            attr.accessPolicyWindow.hitRatio = 1.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
            ms_persist = benchmark(run);
            attr.accessPolicyWindow.num_bytes = 0;                // remove the window
            CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
            CUDA_CHECK(cudaCtxResetPersistingL2Cache());
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, N * 4ull, cudaMemcpyDeviceToHost));
        const bool ok = got == ref;
        all_ok = all_ok && ok;
        std::printf("6. Random gather from a %d KB table: no window %.3f ms", SMALL * 4 / 1024, ms_plain);
        if (ms_persist >= 0) std::printf(", L2 persisting window %.3f ms", ms_persist);
        else std::printf(", L2 persistence not supported on this GPU");
        std::printf(" (%s)\n\n", ok ? "exact" : "MISMATCH");
        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    // ---------------- 8. element-size sweep (random indices) ----------------
    {
        make_indices(hidx, N / 4, RANDOM, 5u);                    // source of N/4 elements of up to 16 B = same 128 MB
        CUDA_CHECK(cudaMemcpy(d_idx, hidx.data(), N * 4ull, cudaMemcpyHostToDevice));
        std::printf("8. Element-size sweep, fully random indices (useful bytes / time)\n");
        const float m4 = benchmark([&]() { g_typed<float><<<g, BLOCK>>>(d_src, d_idx, d_out, N); });
        const float m8 = benchmark([&]() { g_typed<float2><<<g, BLOCK>>>(reinterpret_cast<const float2*>(d_src), d_idx, reinterpret_cast<float2*>(d_out), N); });
        const float m16 = benchmark([&]() { g_typed<float4><<<g, BLOCK>>>(reinterpret_cast<const float4*>(d_src), d_idx, reinterpret_cast<float4*>(d_out), N); });
        std::printf("   %-10s %10.3f ms %10.1f GB/s of gathered data\n", "4 B", m4, 4.0 * N / (m4 * 1e-3) / 1e9);
        std::printf("   %-10s %10.3f ms %10.1f GB/s of gathered data\n", "8 B", m8, 8.0 * N / (m8 * 1e-3) / 1e9);
        std::printf("   %-10s %10.3f ms %10.1f GB/s of gathered data\n", "16 B", m16, 16.0 * N / (m16 * 1e-3) / 1e9);
        std::vector<float4> g16(N);
        CUDA_CHECK(cudaMemcpy(g16.data(), d_out, N * 16ull, cudaMemcpyDeviceToHost));
        bool ok = true;
        for (int i = 0; i < N && ok; i += 997) {
            const int k = hidx[i] * 4;
            ok = g16[i].x == hsrc[k] && g16[i].y == hsrc[k + 1] && g16[i].z == hsrc[k + 2] && g16[i].w == hsrc[k + 3];
        }
        all_ok = all_ok && ok;
        std::printf("   16 B result spot-check: %s\n", ok ? "exact" : "MISMATCH");
    }

    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_src), static_cast<void*>(d_out), static_cast<void*>(d_idx), static_cast<void*>(d_sidx),
                    static_cast<void*>(d_pos), static_cast<void*>(d_iota), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — BASIC GATHER
// ============================================================================
//
//  #  | Strategy                 | Irregular access | Loads in flight / thread | Use when
//  ---+--------------------------+------------------+--------------------------+-------------------------------
//  1  | contiguous copy          | none             | 1                        | roofline reference
//  2  | naive gather             | read             | 1                        | baseline
//  3  | __ldg read-only path     | read (cached)    | 1                        | always (free)
//  4  | ILP x4                   | read             | 4                        | DEFAULT for scalar gathers
//  5  | sorted gather            | write            | 1                        | index set reused many times
//  6  | L2 persisting window     | read, L2-resident| 1                        | small hot table + big stream
//  7  | locality sweep           | —                | —                        | random is ~8x below sequential
//  8  | element-size sweep       | —                | —                        | gather wide elements (rows, float4)
//
//  THE LESSONS:
//    1. Gather speed = index locality; sectors are 32 B, a scalar uses 4.
//    2. Hide latency with independent loads (ILP) — the kernel is latency-bound.
//    3. Reorder (sort) when the indices are reused; keep hot tables in L2.
//    4. Gather the widest element you can.
// ============================================================================
