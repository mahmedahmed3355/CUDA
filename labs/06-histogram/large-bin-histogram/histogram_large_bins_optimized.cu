// ============================================================================
//  LARGE-BIN HISTOGRAM (64K .. 16M BINS) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Problem: count N = 32M keys into B bins where B is far too large for one
//  block's shared memory: 64K bins (256 KB), 1M bins (4 MB), 16M bins (64 MB).
//  Used for: hash-table sizing, k-mer counting (genomics), feature hashing,
//  database GROUP BY counts, the counting pass of radix sort with wide digits.
//
//  What is NEW (vs 256 bins):
//    1. Privatization no longer fits. With many bins, collisions are RARE for
//       uniform keys -> global atomics are almost contention-free and simply
//       limited by random 4-byte accesses in L2/DRAM. With SKEWED keys the
//       hot bins are again the bottleneck.
//    2. Hopper (sm_90) THREAD BLOCK CLUSTERS: up to 8 (portable) blocks on
//       neighbouring SMs can read/write each other's shared memory
//       (DISTRIBUTED SHARED MEMORY). A cluster of 8 x 128 KB = 1 MB private
//       histogram -> 8x more bins privatized than a single block.
//    3. The output itself is big: clearing 64 MB costs as much as reading
//       the input. Sort-based counting does not need a dense output at all.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_large_bins_optimized.cu -o hist_large
//           (the cluster strategy is compiled for sm_90+ and skipped on older GPUs)
//  Run:     ./hist_large
//
//  Strategy list:
//   BASIC
//     1. Global atomics, thread per key
//     2. Warp aggregation (__match_any_sync) + global atomics
//   ADVANCED
//     3. Multi-pass shared privatization with opt-in shared memory (skipped if > 64 passes)
//     4. Hot-range privatization (first chunk of bins in shared, rest global)
//     5. Sort + run-length encode + scatter (CUB; no atomics)
//     6. Cluster distributed shared memory (Hopper+, cluster of 8, multi-pass; skipped if > 64 passes)
//     7. CUB DeviceHistogram::HistogramEven
//   COMBINED
//     8. Sweep: B in {64K, 1M, 16M} x {uniform, Zipf-like} keys
// ============================================================================

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace cg = cooperative_groups;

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
constexpr int CLUSTER = 8;                      // portable maximum cluster size
constexpr int MAX_PASSES = 64;
constexpr unsigned FULL_MASK = 0xffffffffu;


// ============================================================
// 1. GLOBAL ATOMICS
// ============================================================
// Definition: atomicAdd(&hist[key], 1) per key.
// Idea: with 1M+ bins and uniform keys, two keys of the same warp almost
//   never collide; the cost is one random L2 atomic per key.
// Advantages: simplest, no limit on B. Disadvantages: random accesses;
//   skewed data serializes on the hot bins.

__global__ void __launch_bounds__(BLOCK)
lb_global(const unsigned* __restrict__ keys, unsigned* __restrict__ hist, size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i < n) atomicAdd(&hist[keys[i]], 1u);
}


// ============================================================
// 2. WARP AGGREGATION + GLOBAL ATOMICS
// ============================================================
// Definition: lanes with equal keys found by __match_any_sync; the leader
//   adds the group size. Helps only when keys repeat inside a warp (skew).
// Disadvantages: the match instruction is wasted work for uniform keys.

__global__ void __launch_bounds__(BLOCK)
lb_warp_agg(const unsigned* __restrict__ keys, unsigned* __restrict__ hist, size_t n)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (size_t i0 = static_cast<size_t>(blockIdx.x) * BLOCK + warp * 32; i0 < n; i0 += static_cast<size_t>(gridDim.x) * BLOCK) {
        const size_t i = i0 + lane;
        const unsigned key = (i < n) ? keys[i] : 0xffffffffu;
        const unsigned peers = __match_any_sync(FULL_MASK, key);
        if (i < n && lane == __ffs(static_cast<int>(peers)) - 1) atomicAdd(&hist[key], static_cast<unsigned>(__popc(peers)));
    }
}


// ============================================================
// 3. MULTI-PASS SHARED PRIVATIZATION (opt-in shared memory)
// ============================================================
// Definition: the bins are covered in ranges of `chunk` bins, the largest
//   that fits the opt-in dynamic shared memory (up to 227 KB = 56K bins on
//   H100). One launch per range; each block counts the keys of that range
//   in shared memory and merges.
// Advantages: shared-memory speed for skewed data.
// Disadvantages: the input is re-read once per pass: fine for 64K bins
//   (2 passes), costly for 1M (~19 passes), impossible for 16M (skipped).

__global__ void __launch_bounds__(BLOCK)
lb_multipass(const unsigned* __restrict__ keys, unsigned* __restrict__ hist, size_t n, unsigned base, unsigned chunk, unsigned B)
{
    extern __shared__ unsigned s[];
    for (unsigned q = threadIdx.x; q < chunk; q += BLOCK) s[q] = 0;
    __syncthreads();
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK) {
        const unsigned off = keys[i] - base;
        if (off < chunk) atomicAdd(&s[off], 1u);
    }
    __syncthreads();
    for (unsigned q = threadIdx.x; q < chunk && base + q < B; q += BLOCK) if (s[q]) atomicAdd(&hist[base + q], s[q]);
}


// ============================================================
// 4. HOT-RANGE PRIVATIZATION
// ============================================================
// Definition: keys below `chunk` -> shared memory; the rest -> global atomics.
// Idea: when the hot keys are known (here: low ids, as in Zipf-ranked data)
//   privatize only them; the cold tail rarely collides anyway.
// Advantages: one pass; most of the multi-pass benefit on skewed data.
// Disadvantages: needs the hot set (or a remap table of the top-K keys).

__global__ void __launch_bounds__(BLOCK)
lb_hot_range(const unsigned* __restrict__ keys, unsigned* __restrict__ hist, size_t n, unsigned chunk)
{
    extern __shared__ unsigned s[];
    for (unsigned q = threadIdx.x; q < chunk; q += BLOCK) s[q] = 0;
    __syncthreads();
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK) {
        const unsigned k = keys[i];
        if (k < chunk) atomicAdd(&s[k], 1u); else atomicAdd(&hist[k], 1u);
    }
    __syncthreads();
    for (unsigned q = threadIdx.x; q < chunk; q += BLOCK) if (s[q]) atomicAdd(&hist[q], s[q]);
}


// ============================================================
// 5. SORT + RUN-LENGTH ENCODE + SCATTER
// ============================================================
// Definition: CUB radix sort on log2(B) bits, RunLengthEncode, scatter the
//   run lengths into the dense output.
// Advantages: no atomics, insensitive to skew, deterministic; with a sparse
//   consumer the scatter (and the dense clear) can be dropped.
// Disadvantages: radix sort is several passes of the data (16-24 bits =
//   2-3 digit passes) plus temporary storage of N keys.

__global__ void lb_scatter(const unsigned* __restrict__ uniq, const int* __restrict__ cnt, const int* __restrict__ num,
                           unsigned* __restrict__ hist)
{
    const int u = *num;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < u; i += gridDim.x * BLOCK) hist[uniq[i]] = static_cast<unsigned>(cnt[i]);
}


// ============================================================
// 6. CLUSTER DISTRIBUTED SHARED MEMORY (Hopper+)
// ============================================================
// Definition: a cluster of 8 blocks shares one private histogram of
//   8 x `span` bins: block r of the cluster owns bins [r*span, (r+1)*span)
//   in its shared memory. A thread maps the owner's shared memory with
//   cluster.map_shared_rank() and does the atomicAdd there (remote shared
//   atomics travel over the SM-to-SM network). After cluster.sync(), each
//   block merges its own slice into global memory.
// Idea: 8x more bins privatized per pass than one block -> 8x fewer passes;
//   also 8x fewer global merge atomics than 8 independent block copies.
// Advantages: privatization for up to ~460K bins (8 x 227 KB) in one pass.
// Disadvantages: Hopper+ only; remote DSMEM atomics are slower than local
//   ones; grid must be a multiple of the cluster size; launch via
//   cudaLaunchKernelEx with a cluster attribute.

__global__ void __launch_bounds__(BLOCK)
lb_cluster(const unsigned* __restrict__ keys, unsigned* __restrict__ hist, size_t n, unsigned base, unsigned span, unsigned B)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ unsigned s[];
    cg::cluster_group cluster = cg::this_cluster();
    const unsigned rank = cluster.block_rank();
    for (unsigned q = threadIdx.x; q < span; q += BLOCK) s[q] = 0;
    cluster.sync();                                               // every slice cleared before remote atomics
    const unsigned cover = span * CLUSTER;
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK) {
        const unsigned off = keys[i] - base;
        if (off < cover) {
            unsigned* owner = cluster.map_shared_rank(s, static_cast<int>(off / span));
            atomicAdd(owner + off % span, 1u);
        }
    }
    cluster.sync();                                               // all remote atomics done before the merge
    for (unsigned q = threadIdx.x; q < span; q += BLOCK) {
        const unsigned b = base + rank * span + q;
        if (b < B && s[q]) atomicAdd(&hist[b], s[q]);
    }
#endif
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

int main()
{
    const size_t N = size_t(1) << 25;
    int dev = 0, numSMs = 0, optin = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    const bool has_cluster = prop.major >= 9;
    // chunk of bins per block: largest multiple of 1024 that fits (leave 1 KB headroom)
    const unsigned chunk = static_cast<unsigned>(((optin - 1024) / 4) / 1024 * 1024);
    const size_t smem = chunk * 4ull;
    CUDA_CHECK(cudaFuncSetAttribute(lb_multipass, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    CUDA_CHECK(cudaFuncSetAttribute(lb_hot_range, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    if (has_cluster) {
        CUDA_CHECK(cudaFuncSetAttribute(lb_cluster, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
        CUDA_CHECK(cudaFuncSetAttribute(lb_cluster, cudaFuncAttributeNonPortableClusterSizeAllowed, 0));
    }
    std::printf("GPU: %s (sm_%d%d). N = %zu keys. Private chunk = %u bins (%zu KB opt-in shared). Cluster strategy: %s\n\n",
                prop.name, prop.major, prop.minor, N, chunk, smem / 1024, has_cluster ? "available" : "needs sm_90+, skipped");

    const unsigned MAXB = 1u << 24;
    unsigned *d_keys, *d_sorted, *d_uniq, *d_hist;
    int *d_cnt, *d_num;
    CUDA_CHECK(cudaMalloc(&d_keys, N * 4)); CUDA_CHECK(cudaMalloc(&d_sorted, N * 4)); CUDA_CHECK(cudaMalloc(&d_uniq, N * 4));
    CUDA_CHECK(cudaMalloc(&d_cnt, N * 4)); CUDA_CHECK(cudaMalloc(&d_num, 4)); CUDA_CHECK(cudaMalloc(&d_hist, MAXB * 4ull));
    size_t b1 = 0, b2 = 0, b3 = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, b1, d_keys, d_sorted, static_cast<int>(N), 0, 24));
    CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(nullptr, b2, d_sorted, d_uniq, d_cnt, d_num, static_cast<int>(N)));
    CUDA_CHECK(cub::DeviceHistogram::HistogramEven(nullptr, b3, d_keys, d_hist, static_cast<int>(MAXB) + 1, 0u, MAXB, static_cast<int>(N)));
    const size_t cub_bytes = std::max(b1, std::max(b2, b3)) * 2;
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    int perM = 0, perH = 0, perC = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perM, lb_multipass, BLOCK, smem));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perH, lb_hot_range, BLOCK, smem));
    if (has_cluster) CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perC, lb_cluster, BLOCK, smem));
    const int gM = std::max(1, perM * numSMs), gH = std::max(1, perH * numSMs);
    const int gC = std::max(CLUSTER, (std::max(1, perC) * numSMs) / CLUSTER * CLUSTER);
    const int gW = numSMs * 8;
    const unsigned g1 = static_cast<unsigned>((N + BLOCK - 1) / BLOCK);

    bool all_ok = true;
    std::vector<unsigned> h(N), got(MAXB);
    for (unsigned B : {1u << 16, 1u << 20, 1u << 24}) {
        int bits = 0;
        while ((1u << bits) < B) ++bits;
        const unsigned passes = (B + chunk - 1) / chunk;
        const unsigned cpasses = (B + chunk * CLUSTER - 1) / (chunk * CLUSTER);
        auto zero = [&]() { CUDA_CHECK(cudaMemsetAsync(d_hist, 0, B * 4ull)); };
        struct S { std::string name; bool enabled; std::function<void()> run; };
        const std::vector<S> st = {
            {"1. Global atomics", true, [&]() { zero(); lb_global<<<g1, BLOCK>>>(d_keys, d_hist, N); }},
            {"2. Warp aggregation + global", true, [&]() { zero(); lb_warp_agg<<<gW, BLOCK>>>(d_keys, d_hist, N); }},
            {"3. Multi-pass shared (" + std::to_string(passes) + " passes)", passes <= MAX_PASSES, [&]() {
                zero(); for (unsigned base = 0; base < B; base += chunk) lb_multipass<<<gM, BLOCK, smem>>>(d_keys, d_hist, N, base, chunk, B); }},
            {"4. Hot-range privatization", true, [&]() { zero(); lb_hot_range<<<gH, BLOCK, smem>>>(d_keys, d_hist, N, std::min(chunk, B)); }},
            {"5. Sort + RLE + scatter", true, [&]() {
                size_t b = cub_bytes;
                CUDA_CHECK(cub::DeviceRadixSort::SortKeys(d_cub, b, d_keys, d_sorted, static_cast<int>(N), 0, bits));
                b = cub_bytes;
                CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(d_cub, b, d_sorted, d_uniq, d_cnt, d_num, static_cast<int>(N)));
                zero();
                lb_scatter<<<numSMs * 4, BLOCK>>>(d_uniq, d_cnt, d_num, d_hist); }},
            {"6. Cluster DSMEM x8 (" + std::to_string(cpasses) + " passes)", has_cluster && cpasses <= MAX_PASSES, [&]() {
                zero();
                for (unsigned base = 0; base < B; base += chunk * CLUSTER) {
                    cudaLaunchConfig_t cfg{};
                    cfg.gridDim = dim3(gC); cfg.blockDim = dim3(BLOCK); cfg.dynamicSmemBytes = smem;
                    cudaLaunchAttribute attr[1];
                    attr[0].id = cudaLaunchAttributeClusterDimension;
                    attr[0].val.clusterDim.x = CLUSTER; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
                    cfg.attrs = attr; cfg.numAttrs = 1;
                    CUDA_CHECK(cudaLaunchKernelEx(&cfg, lb_cluster, static_cast<const unsigned*>(d_keys), d_hist, N, base, chunk, B));
                } }},
            {"7. CUB HistogramEven", true, [&]() {
                zero(); size_t b = cub_bytes;
                CUDA_CHECK(cub::DeviceHistogram::HistogramEven(d_cub, b, d_keys, d_hist, static_cast<int>(B) + 1, 0u, B, static_cast<int>(N))); }},
        };

        std::printf("B = %u bins (%u MB output)\n", B, B * 4 / (1u << 20) ? B * 4 / (1u << 20) : 0);
        std::printf("  %-36s | %-26s | %-26s\n", "Strategy", "uniform keys", "Zipf-like keys");
        std::printf("  %s\n", std::string(94, '-').c_str());
        std::vector<std::vector<unsigned>> refs(2, std::vector<unsigned>(B, 0));
        std::vector<std::vector<unsigned>> data(2, std::vector<unsigned>(N));
        for (int k = 0; k < 2; ++k) {
            uint32_t s = 31u + k * 1000u + B;
            for (size_t i = 0; i < N; ++i) {
                s = s * 1664525u + 1013904223u;
                const double u = ((s >> 8) + 0.5) / 16777216.0;
                s = s * 1664525u + 1013904223u;
                const unsigned uni = static_cast<unsigned>(((static_cast<uint64_t>(s) << 8) ^ (s >> 8)) & (B - 1));
                data[k][i] = k == 0 ? uni : std::min(B - 1, static_cast<unsigned>(B * u * u * u * u * u * u));
                refs[k][data[k][i]]++;
            }
        }
        for (const S& x : st) {
            std::printf("  %-36s", x.name.c_str());
            for (int k = 0; k < 2; ++k) {
                if (!x.enabled) { std::printf(" | %-26s", "skipped"); continue; }
                CUDA_CHECK(cudaMemcpy(d_keys, data[k].data(), N * 4, cudaMemcpyHostToDevice));
                x.run();
                CUDA_KERNEL_CHECK();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(got.data(), d_hist, B * 4ull, cudaMemcpyDeviceToHost));
                const bool ok = std::equal(refs[k].begin(), refs[k].end(), got.begin());
                all_ok = all_ok && ok;
                const float ms = benchmark(x.run);
                std::printf(" | %8.3f ms %7.0f Mkey/s %s", ms, N / (ms * 1e-3) / 1e6, ok ? "OK" : "!!");
            }
            std::printf("\n");
        }
        std::printf("\n");
    }
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_keys), static_cast<void*>(d_sorted), static_cast<void*>(d_uniq), static_cast<void*>(d_cnt),
                    static_cast<void*>(d_num), static_cast<void*>(d_hist), d_cub})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — LARGE-BIN HISTOGRAM
// ============================================================================
//
//  #  | Strategy                  | Input reads      | Private bins / pass      | Skew         | Use when
//  ---+---------------------------+------------------+--------------------------+--------------+-----------------------------
//  1  | global atomics            | 1                | none                     | bad          | DEFAULT for uniform keys, any B
//  2  | warp aggregation          | 1                | none                     | better       | skewed keys, one pass
//  3  | multi-pass shared         | B / chunk        | ~56K (H100)              | good         | B <= ~128K
//  4  | hot-range privatization   | 1                | hot set only             | good         | Zipf data with known hot keys
//  5  | sort + RLE (+ scatter)    | ~2-4 (radix)     | —                        | immune       | deterministic / sparse output
//  6  | cluster DSMEM (Hopper)    | B / (8 x chunk)  | ~460K (8 x 227 KB)       | good         | B up to ~0.5M on sm_90+
//  7  | CUB HistogramEven         | library          | library                  | library      | baseline
//
//  THE LESSONS:
//    1. Many bins = few collisions: for uniform keys plain global atomics are
//       already near the random-access limit; privatization only pays for skew.
//    2. Clusters multiply the shared memory a privatized histogram can use.
//    3. When the output is huge, its clear and write are a large part of the cost.
// ============================================================================
