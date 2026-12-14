// ============================================================================
//  STREAM COMPACTION (FILTER)  out = [x for x in in if x > t] — OPTIMIZATION STRATEGIES
// ============================================================================
//  Compaction keeps the elements that satisfy a predicate and packs them
//  densely. The OUTPUT POSITION of an element depends on how many elements
//  before it were kept: a data-dependent write position, computed with a
//  COUNTER (atomics, unordered) or a PREFIX SUM (scan, ordered/stable).
//  Used in: filtering, culling, sparse outputs, work queues, deleting
//  elements, nonzero(), boolean-mask indexing x[mask], stream processing.
//
//  N = 64M floats uniform in [0, 1), keep x > 1 - s for selectivity s.
//
//  The questions: how many atomics per kept element, whether the output
//  must keep the input ORDER (stable), how many passes over the input, and
//  whether the output writes are coalesced.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_basic_optimized.cu -o cmp_basic
//  Run:     ./cmp_basic
//
//  Strategy list:
//   BASIC
//     1. One thread, sequential (reference; ordered)
//     2. One global atomicAdd per kept element (unordered)
//     3. Warp-aggregated atomics: __ballot_sync + __popc, one atomic per warp (unordered across warps)
//   ADVANCED
//     4. Vectorized warp aggregation: float4 per thread, 4 ballots, one atomic per warp per float4 step
//     5. Block-aggregated: block scan of per-thread counts, ONE atomic per 2,048-element tile,
//        kept elements staged in shared memory and written out coalesced (unordered across tiles)
//     6. Ordered three-phase: tile counts -> exclusive scan of counts -> tile scatter (stable, 2 reads)
//     7. Ordered single pass: CUB DeviceSelect::If (decoupled look-back scan)
//   COMBINED
//     8. Selectivity sweep 1% / 50% / 99% (contention and write volume change)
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

constexpr int BLOCK = 256;
constexpr int ITEMS = 8;                        // per thread in tile strategies (2 x float4)
constexpr int TILE = BLOCK * ITEMS;             // 2,048
constexpr unsigned FULL_MASK = 0xffffffffu;

struct Above {
    float t;
    __host__ __device__ bool operator()(const float& x) const { return x > t; }
};

__device__ __forceinline__ unsigned lanemask_lt(int lane) { return (1u << lane) - 1u; }


// ============================================================
// 1. SEQUENTIAL
// ============================================================

__global__ void c_sequential(const float* __restrict__ in, float* __restrict__ out, int* __restrict__ count, int n, float t)
{
    int k = 0;
    for (int i = 0; i < n; ++i) if (in[i] > t) out[k++] = in[i];
    *count = k;
}


// ============================================================
// 2. ONE ATOMIC PER KEPT ELEMENT
// ============================================================
// Definition: if keep: out[atomicAdd(&count, 1)] = x.
// Idea: the counter hands out output slots.
// Advantages: one pass, trivial. Disadvantages: every kept element hits the
//   SAME address -> fully serialized atomics at high selectivity; output
//   order is arbitrary; scattered writes.

__global__ void __launch_bounds__(BLOCK)
c_atomic(const float* __restrict__ in, float* __restrict__ out, int* __restrict__ count, int n, float t)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) { const float x = in[i]; if (x > t) out[atomicAdd(count, 1)] = x; }
}


// ============================================================
// 3. WARP-AGGREGATED ATOMICS
// ============================================================
// Definition: m = __ballot_sync(keep); the leader does base = atomicAdd(
//   &count, popc(m)); base is broadcast with __shfl_sync; each kept lane
//   writes out[base + popc(m & lanemask_lt)].
// Idea: one atomic per warp instead of per element; within a warp the
//   order is kept and the 32 writes are contiguous.
// Advantages: up to 32x fewer atomics. Disadvantages: unordered across
//   warps; still one atomic per 32 elements on one address.

__global__ void __launch_bounds__(BLOCK)
c_warp_agg(const float* __restrict__ in, float* __restrict__ out, int* __restrict__ count, int n, float t)
{
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i - lane < n; i += gridDim.x * BLOCK) {
        const float x = i < n ? in[i] : 0.0f;
        const bool keep = i < n && x > t;
        const unsigned m = __ballot_sync(FULL_MASK, keep);
        int base = 0;
        if (lane == 0 && m) base = atomicAdd(count, __popc(m));
        base = __shfl_sync(FULL_MASK, base, 0);
        if (keep) out[base + __popc(m & lanemask_lt(lane))] = x;
    }
}


// ============================================================
// 4. VECTORIZED WARP AGGREGATION
// ============================================================
// Definition: each lane loads a float4 (a warp covers 128 consecutive
//   floats); 4 ballots (one per component) give 4 masks; one atomic for the
//   total of all 4; components are written in the order x, y, z, w per lane.
// Idea: 16-byte loads + 4x fewer atomics than strategy 3.
// Disadvantages: unordered (component-major inside a warp); n % 4 == 0.

__global__ void __launch_bounds__(BLOCK)
c_warp_agg_vec(const float4* __restrict__ in4, float* __restrict__ out, int* __restrict__ count, int n4, float t)
{
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i - lane < n4; i += gridDim.x * BLOCK) {
        const bool valid = i < n4;
        const float4 v = valid ? in4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        const float c[4] = {v.x, v.y, v.z, v.w};
        unsigned m[4];
        int total = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) { m[k] = __ballot_sync(FULL_MASK, valid && c[k] > t); total += __popc(m[k]); }
        int base = 0;
        if (lane == 0 && total) base = atomicAdd(count, total);
        base = __shfl_sync(FULL_MASK, base, 0);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (valid && c[k] > t) out[base + __popc(m[k] & lanemask_lt(lane))] = c[k];
            base += __popc(m[k]);
        }
    }
}


// ============================================================
// 5 / 6. TILE KERNELS (block scan + shared-memory staging)
// ============================================================
// Tile = 2,048 consecutive elements; thread t owns elements 8t .. 8t+7 of
// the tile (two float4 loads, BLOCKED arrangement so thread order = element
// order). cub::BlockScan gives each thread the number of kept elements
// before it in the tile; kept elements go to stage[rank] in shared memory;
// then the block copies stage[0 .. total) to the output with consecutive
// threads writing consecutive addresses (coalesced).
// 5 (block-aggregated): the tile's output base comes from ONE atomicAdd
//   per tile -> one pass, but tiles land in arbitrary order.
// 6 (ordered): pass 1 writes the tile counts, a device scan turns them into
//   tile offsets, pass 2 recomputes the flags and writes at its offset ->
//   STABLE output, at the price of reading the input twice.

using BlockScanI = cub::BlockScan<int, BLOCK>;

__device__ __forceinline__ int load_tile(const float* __restrict__ in, int n, size_t base, float t, float (&v)[ITEMS], bool (&keep)[ITEMS])
{
    const size_t first = base + static_cast<size_t>(threadIdx.x) * ITEMS;
    int cnt = 0;
    if (first + ITEMS <= static_cast<size_t>(n)) {
        const float4 a = reinterpret_cast<const float4*>(in + first)[0], b = reinterpret_cast<const float4*>(in + first)[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) { keep[k] = v[k] > t; cnt += keep[k]; }
    } else {
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) {
            const bool ok = first + k < static_cast<size_t>(n);
            v[k] = ok ? in[first + k] : 0.0f;
            keep[k] = ok && v[k] > t;
            cnt += keep[k];
        }
    }
    return cnt;
}

template <bool ORDERED>
__global__ void __launch_bounds__(BLOCK)
c_tile_scatter(const float* __restrict__ in, float* __restrict__ out, int* __restrict__ count,
               const int* __restrict__ tile_offset, int n, float t)
{
    __shared__ typename BlockScanI::TempStorage scan;
    __shared__ float stage[TILE];
    __shared__ int out_base;
    float v[ITEMS];
    bool keep[ITEMS];
    const size_t base = static_cast<size_t>(blockIdx.x) * TILE;
    const int cnt = load_tile(in, n, base, t, v, keep);
    int rank = 0, total = 0;
    BlockScanI(scan).ExclusiveSum(cnt, rank, total);
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) if (keep[k]) stage[rank++] = v[k];
    if (threadIdx.x == 0) out_base = ORDERED ? tile_offset[blockIdx.x] : (total ? atomicAdd(count, total) : 0);
    __syncthreads();
    for (int k = threadIdx.x; k < total; k += BLOCK) out[out_base + k] = stage[k];
}

__global__ void __launch_bounds__(BLOCK)
c_tile_count(const float* __restrict__ in, int* __restrict__ tile_count, int n, float t)
{
    __shared__ typename cub::BlockReduce<int, BLOCK>::TempStorage red;
    float v[ITEMS];
    bool keep[ITEMS];
    const int cnt = load_tile(in, n, static_cast<size_t>(blockIdx.x) * TILE, t, v, keep);
    const int total = cub::BlockReduce<int, BLOCK>(red).Sum(cnt);
    if (threadIdx.x == 0) tile_count[blockIdx.x] = total;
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

// order-independent multiset fingerprint (for unordered outputs)
static uint64_t mix64(uint64_t z)
{
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static uint64_t fingerprint(const float* p, size_t n)
{
    uint64_t h = 0;
    for (size_t i = 0; i < n; ++i) { uint32_t b; std::memcpy(&b, &p[i], 4); h += mix64(b); }
    return h;
}

int main()
{
    const int N = 1 << 26;
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s. N = %d floats. GB/s = (input bytes + kept bytes written) / time.\n\n", prop.name, N);

    std::vector<float> h(N);
    uint32_t s = 2024u;
    for (auto& x : h) { s = s * 1664525u + 1013904223u; x = static_cast<float>((s >> 8) / 16777216.0); }
    float *d_in, *d_out;
    int *d_count, *d_tcount, *d_toff;
    const int tiles = (N + TILE - 1) / TILE;
    CUDA_CHECK(cudaMalloc(&d_in, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_out, N * 4ull)); CUDA_CHECK(cudaMalloc(&d_count, 4));
    CUDA_CHECK(cudaMalloc(&d_tcount, tiles * 4ull)); CUDA_CHECK(cudaMalloc(&d_toff, tiles * 4ull));
    CUDA_CHECK(cudaMemcpy(d_in, h.data(), N * 4ull, cudaMemcpyHostToDevice));
    size_t b1 = 0, b2 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b1, d_tcount, d_toff, tiles));
    CUDA_CHECK(cub::DeviceSelect::If(nullptr, b2, d_in, d_out, d_count, N, Above{0.5f}));
    const size_t tmp_bytes = std::max(b1, b2);
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    const unsigned g1 = (N + BLOCK - 1) / BLOCK;
    const unsigned gW = numSMs * 8;
    bool all_ok = true;
    std::vector<float> got(N), ref;
    ref.reserve(N);
    for (double sel : {0.01, 0.5, 0.99}) {
        const float t = static_cast<float>(1.0 - sel);
        ref.clear();
        for (float x : h) if (x > t) ref.push_back(x);
        const uint64_t ref_fp = fingerprint(ref.data(), ref.size());
        auto zero = [&]() { CUDA_CHECK(cudaMemsetAsync(d_count, 0, 4)); };
        struct S { const char* name; bool ordered; std::function<void()> run; };
        const std::vector<S> st = {
            {"1. One thread, sequential",            true,  [&]() { c_sequential<<<1, 1>>>(d_in, d_out, d_count, N, t); }},
            {"2. One atomic per kept element",       false, [&]() { zero(); c_atomic<<<g1, BLOCK>>>(d_in, d_out, d_count, N, t); }},
            {"3. Warp-aggregated atomics",           false, [&]() { zero(); c_warp_agg<<<gW, BLOCK>>>(d_in, d_out, d_count, N, t); }},
            {"4. Warp-aggregated, float4 loads",     false, [&]() { zero(); c_warp_agg_vec<<<gW, BLOCK>>>(reinterpret_cast<const float4*>(d_in), d_out, d_count, N / 4, t); }},
            {"5. Block-aggregated + smem staging",   false, [&]() { zero(); c_tile_scatter<false><<<tiles, BLOCK>>>(d_in, d_out, d_count, d_toff, N, t); }},
            {"6. Ordered 3-phase (count/scan/scatter)", true, [&]() {
                c_tile_count<<<tiles, BLOCK>>>(d_in, d_tcount, N, t);
                size_t b = tmp_bytes;
                CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_tcount, d_toff, tiles));
                c_tile_scatter<true><<<tiles, BLOCK>>>(d_in, d_out, d_count, d_toff, N, t); }},
            {"7. CUB DeviceSelect::If (ordered)",    true,  [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::If(d_tmp, b, d_in, d_out, d_count, N, Above{t})); }},
        };
        std::printf("Selectivity %.0f%% (%zu kept)\n", sel * 100, ref.size());
        std::printf("  %-44s %10s %10s %8s %8s\n", "Strategy", "ms", "GB/s", "ordered", "valid");
        std::printf("  %s\n", std::string(86, '-').c_str());
        for (const S& x : st) {
            if (x.name[0] == '1' && sel > 0.5) { std::printf("  %-44s %10s\n", x.name, "skipped (slow)"); continue; }
            CUDA_CHECK(cudaMemset(d_out, 0, N * 4ull));
            x.run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            int cnt = 0;
            CUDA_CHECK(cudaMemcpy(&cnt, d_count, 4, cudaMemcpyDeviceToHost));
            bool ok = cnt == static_cast<int>(ref.size());
            if (ok) {
                CUDA_CHECK(cudaMemcpy(got.data(), d_out, cnt * 4ull, cudaMemcpyDeviceToHost));
                ok = x.ordered ? std::memcmp(got.data(), ref.data(), cnt * 4ull) == 0 : fingerprint(got.data(), cnt) == ref_fp;
            }
            all_ok = all_ok && ok;
            const float ms = benchmark(x.run);
            std::printf("  %-44s %10.3f %10.1f %8s %8s\n", x.name, ms, (4.0 * N + 4.0 * ref.size()) / (ms * 1e-3) / 1e9,
                        x.ordered ? "yes" : "no", ok ? "yes" : "NO");
        }
        std::printf("\n");
    }
    std::printf("8. Selectivity sweep = the three tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_in), static_cast<void*>(d_out), static_cast<void*>(d_count), static_cast<void*>(d_tcount),
                    static_cast<void*>(d_toff), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — STREAM COMPACTION
// ============================================================================
//
//  #  | Strategy                       | Atomics             | Input reads | Ordered | Coalesced writes | Use when
//  ---+--------------------------------+---------------------+-------------+---------+------------------+------------------
//  1  | sequential                     | —                   | 1           | yes     | —                | reference
//  2  | atomic per element             | per kept element    | 1           | no      | no               | very low selectivity
//  3  | warp-aggregated                | per warp            | 1           | no      | per warp         | order irrelevant
//  4  | warp-aggregated, float4        | per warp / 128 elem | 1           | no      | per warp         | order irrelevant, fast
//  5  | block-aggregated + staging     | per 2,048 elements  | 1           | no      | yes              | DEFAULT unordered
//  6  | ordered 3-phase                | none                | 2           | yes     | yes              | ordered, simple code
//  7  | CUB DeviceSelect::If           | none (look-back)    | 1           | yes     | yes              | DEFAULT ordered
//
//  THE LESSONS:
//    1. The output position is a counter (atomics, unordered) or a prefix sum (ordered).
//    2. Aggregate before the atomic: lane -> warp -> block cuts contention by 32-2,048x.
//    3. Stage kept elements in shared memory so the writes are coalesced.
//    4. Single-pass decoupled look-back gives order without a second read.
// ============================================================================
