// ============================================================================
//  SUM REDUCTION — COMBINED ADVANCED STRATEGIES
// ============================================================================
//  out = in[0] + in[1] + ... + in[N-1]
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo sum_combined_advanced_strategies.cu -o sum_adv
//  Run:     ./sum_adv
//
//  This file continues sum_reduction_optimized.cu (strategies 1-13). Those
//  strategies already reach the bandwidth limit on most GPUs; the three here
//  answer the questions that remain once you are "fast enough":
//
//    14. How many loads must each thread have IN FLIGHT to saturate DRAM?
//        (ILP / memory-level parallelism, Little's law)  — the full combined kernel
//    15. How is the same reduction written with the modern API?
//        (Cooperative Groups: cg::reduce instead of hand-written shuffles)
//    16. Does the block size matter?  (128 / 256 / 512 / 1024, measured)
//
//  LITTLE'S LAW (the idea behind 14):
//      bytes in flight needed = bandwidth x latency
//      e.g. 320 GB/s x ~500 ns = ~160 KB must be "on the way" from DRAM at
//      every moment, spread over all SMs. One float4 load per thread per loop
//      iteration may not be enough; U independent float4 loads issued
//      back-to-back multiply the bytes in flight by U without more threads.
//
//  Strategy list:
//     0. Bandwidth reference (cudaMemcpy D2D)
//     R. Reference: float4 + grid-stride, 2 kernels (strategy 9 of the first file)
//    14. Full combined: float4 + ILP unroll (U loads in flight) + U accumulators
//        + warp shuffle + 1 atomic per block       (U = 1, 2, 4, 8 measured)
//    14d. Same, deterministic: partials + second kernel instead of the atomic
//    15. Cooperative Groups: cg::tiled_partition + cg::reduce
//    16. Block size sweep of strategy 14 (U = 4): 128, 256, 512, 1024 threads
// ============================================================================

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace cg = cooperative_groups;

// ============================================================
// CUDA ERROR CHECKING
// ============================================================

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

constexpr unsigned FULL_MASK = 0xffffffffu;

// NOTE on indices: int indices, valid for N well below 2^31.


// ============================================================
// SHARED HELPERS (templated on the block size BS)
// ============================================================

__device__ __forceinline__ float sum4(float4 v) { return (v.x + v.y) + (v.z + v.w); }

__device__ __forceinline__ float warp_reduce_sum(float v)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(FULL_MASK, v, offset);
    return v;                                                   // valid in lane 0
}

// BS threads -> thread 0. One __syncthreads. BS / 32 <= 32 for BS <= 1024.
template <int BS>
__device__ __forceinline__ float block_reduce_sum(float v)
{
    static_assert(BS % 32 == 0 && BS <= 1024, "block size must be a multiple of 32, <= 1024");
    __shared__ float warp_sums[BS / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    v = (threadIdx.x < BS / 32) ? warp_sums[lane] : 0.0f;
    if (warp == 0) v = warp_reduce_sum(v);
    return v;
}

// Second pass: one block sums the partials (fixed order -> deterministic).
template <int BS>
__global__ void __launch_bounds__(BS)
sum_partials(const float* __restrict__ partial, float* __restrict__ out, int g)
{
    float s = 0.0f;
    for (int i = threadIdx.x; i < g; i += BS) s += partial[i];
    s = block_reduce_sum<BS>(s);
    if (threadIdx.x == 0) out[0] = s;
}


// ============================================================
// 0. BANDWIDTH REFERENCE
// ============================================================
// A sum reads 4N bytes. Compare GB/s with the copy.


// ============================================================
// R. REFERENCE: float4 + GRID-STRIDE, 2 KERNELS (strategy 9 of the first file)
// ============================================================
// How it works: occupancy-sized grid; each thread adds float4 loads in a
//   grid-stride loop (two accumulators); block_reduce_sum -> partials;
//   a second one-block kernel finishes.
// Why it is here: the number to beat. Everything in this file is compared
//   against it.

template <int BS>
__global__ void __launch_bounds__(BS)
sum_float4_ref(const float* __restrict__ in, float* __restrict__ partial, int n)
{
    const float4* in4    = reinterpret_cast<const float4*>(in);
    const int     n4     = n / 4;
    const int     tid    = blockIdx.x * BS + threadIdx.x;
    const int     stride = BS * gridDim.x;

    float s0 = 0.0f, s1 = 0.0f;
    for (int v = tid; v < n4; v += stride) {
        const float4 x = in4[v];
        s0 += x.x + x.y;
        s1 += x.z + x.w;
    }
    const int t = n4 * 4 + tid;
    if (t < n) s0 += in[t];

    const float s = block_reduce_sum<BS>(s0 + s1);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}


// ============================================================
// 14. FULL COMBINED: float4 + ILP UNROLL + U ACCUMULATORS + SHUFFLE + 1 ATOMIC
// ============================================================
// How it works:
//   main loop: each iteration ISSUES U float4 loads first (x[0..U-1], all
//              independent, all in flight together), THEN adds them into U
//              separate accumulators (acc[k] += sum4(x[k])).
//   remainder: leftover float4s one at a time, then the scalar tail (0..3).
//   finish   : acc[0] + ... + acc[U-1] -> block_reduce_sum (warp shuffles,
//              one barrier) -> ONE atomicAdd per block. One kernel.
//   The template parameter U (1, 2, 4, 8) is the experiment: same code, more
//   loads in flight per thread.
// Memory optimization:
//   - coalescing: lane k of a warp reads float4 number base + k -> 512
//     contiguous bytes per warp load;
//   - vectorization: 16-byte loads (4x fewer load instructions);
//   - ILP / MLP: U x 16 bytes in flight per thread instead of 16;
//   - U independent add chains: no add waits for the previous one;
//   - G atomics only (one per block).
// Advantages:
//   - The fastest hand-written one-kernel sum; shows Little's law directly:
//     U = 1 -> 2 -> 4 usually helps on big GPUs, then it flattens (DRAM is
//     saturated) or drops (more registers -> lower occupancy).
// Disadvantages:
//   - NOT deterministic (float atomics in random block order) -> see 14d.
//   - More registers per thread as U grows (U float4 = 4U registers).
//   - Needs 16-byte alignment (checked on the host) and *out = 0 first.
// Note: on small GPUs (T4) strategy R may already be at the limit, so the
//   gain can be ~0 there. The point is to MEASURE where the curve flattens.

template <int BS, int U>
__global__ void __launch_bounds__(BS)
sum_ilp_atomic(const float* __restrict__ in, float* __restrict__ out, int n)
{
    const float4* in4    = reinterpret_cast<const float4*>(in);
    const int     n4     = n / 4;
    const int     tid    = blockIdx.x * BS + threadIdx.x;
    const int     stride = BS * gridDim.x;

    float acc[U];
    #pragma unroll
    for (int k = 0; k < U; ++k) acc[k] = 0.0f;

    int v = tid;
    for (; v + (U - 1) * stride < n4; v += U * stride) {        // main loop: U loads in flight
        float4 x[U];
        #pragma unroll
        for (int k = 0; k < U; ++k) x[k] = in4[v + k * stride];  // 1) all loads first
        #pragma unroll
        for (int k = 0; k < U; ++k) acc[k] += sum4(x[k]);         // 2) then the adds
    }
    for (; v < n4; v += stride) acc[0] += sum4(in4[v]);           // remaining float4s

    const int t = n4 * 4 + tid;                                   // scalar tail (0..3)
    if (t < n) acc[0] += in[t];

    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < U; ++k) s += acc[k];

    s = block_reduce_sum<BS>(s);
    if (threadIdx.x == 0) atomicAdd(out, s);
}


// ============================================================
// 14d. SAME, DETERMINISTIC: PARTIALS + SECOND KERNEL
// ============================================================
// How it works: identical to 14, but thread 0 writes partial[blockIdx.x];
//   sum_partials adds the G partials in fixed order.
// Advantages:
//   - Same speed as 14 (the extra launch reads only G floats) and the SAME
//     BITS on every run — what you want in a library or a training loop.
// Disadvantages:
//   - Two launches and a G-float buffer.

template <int BS, int U>
__global__ void __launch_bounds__(BS)
sum_ilp_partials(const float* __restrict__ in, float* __restrict__ partial, int n)
{
    const float4* in4    = reinterpret_cast<const float4*>(in);
    const int     n4     = n / 4;
    const int     tid    = blockIdx.x * BS + threadIdx.x;
    const int     stride = BS * gridDim.x;

    float acc[U];
    #pragma unroll
    for (int k = 0; k < U; ++k) acc[k] = 0.0f;

    int v = tid;
    for (; v + (U - 1) * stride < n4; v += U * stride) {
        float4 x[U];
        #pragma unroll
        for (int k = 0; k < U; ++k) x[k] = in4[v + k * stride];
        #pragma unroll
        for (int k = 0; k < U; ++k) acc[k] += sum4(x[k]);
    }
    for (; v < n4; v += stride) acc[0] += sum4(in4[v]);
    const int t = n4 * 4 + tid;
    if (t < n) acc[0] += in[t];

    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < U; ++k) s += acc[k];

    s = block_reduce_sum<BS>(s);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}


// ============================================================
// 15. COOPERATIVE GROUPS: cg::tiled_partition + cg::reduce
// ============================================================
// How it works: the same algorithm as 14 (U = 4), but the warp and block
//   steps use the Cooperative Groups API (CUDA 11+):
//     cg::thread_block            block = cg::this_thread_block();
//     cg::thread_block_tile<32>   warp  = cg::tiled_partition<32>(block);
//     s = cg::reduce(warp, s, cg::plus<float>());   // replaces the shuffle loop
//     warp.thread_rank()        -> lane     warp.meta_group_rank() -> warp id
//     block.sync()              -> __syncthreads()
//   cg::reduce returns the result to EVERY lane of the tile (an all-reduce),
//   and uses hardware reduce instructions where they exist (sm_80+ for ints).
// Advantages:
//   - No hand-written masks or offsets: the group KNOWS its members, so the
//     classic mask bugs (wrong mask, lanes that exited early) disappear.
//   - Readable; the same code works for tiles of 4, 8, 16, 32 threads
//     (sub-warp reductions for short rows: tiled_partition<8>).
//   - Same speed as hand-written shuffles (it compiles to the same SHFL).
// Disadvantages:
//   - Needs CUDA 11+; one more API to learn; slightly more verbose headers.

template <int BS, int U>
__global__ void __launch_bounds__(BS)
sum_cg(const float* __restrict__ in, float* __restrict__ out, int n)
{
    cg::thread_block          block = cg::this_thread_block();
    cg::thread_block_tile<32> warp  = cg::tiled_partition<32>(block);

    const float4* in4    = reinterpret_cast<const float4*>(in);
    const int     n4     = n / 4;
    const int     tid    = blockIdx.x * BS + threadIdx.x;
    const int     stride = BS * gridDim.x;

    float acc[U];
    #pragma unroll
    for (int k = 0; k < U; ++k) acc[k] = 0.0f;

    int v = tid;
    for (; v + (U - 1) * stride < n4; v += U * stride) {
        float4 x[U];
        #pragma unroll
        for (int k = 0; k < U; ++k) x[k] = in4[v + k * stride];
        #pragma unroll
        for (int k = 0; k < U; ++k) acc[k] += sum4(x[k]);
    }
    for (; v < n4; v += stride) acc[0] += sum4(in4[v]);
    const int t = n4 * 4 + tid;
    if (t < n) acc[0] += in[t];

    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < U; ++k) s += acc[k];

    s = cg::reduce(warp, s, cg::plus<float>());                 // warp level

    __shared__ float warp_sums[BS / 32];
    if (warp.thread_rank() == 0) warp_sums[warp.meta_group_rank()] = s;
    block.sync();

    if (warp.meta_group_rank() == 0) {                          // block level
        s = (warp.thread_rank() < BS / 32) ? warp_sums[warp.thread_rank()] : 0.0f;
        s = cg::reduce(warp, s, cg::plus<float>());
        if (warp.thread_rank() == 0) atomicAdd(out, s);
    }
}


// ============================================================
// 16. BLOCK SIZE SWEEP (strategy 14 with U = 4)
// ============================================================
// How it works: the same kernel instantiated for BS = 128, 256, 512, 1024;
//   the grid is always sized by the occupancy API for that BS
//   (blocks = SMs x blocks-per-SM), so every version fills the GPU.
// What to look for:
//   - Usually a FLAT curve: once the GPU is full and loads are in flight, the
//     block size barely matters for a memory-bound kernel. That flatness is
//     the lesson: block size is a tuning knob, not a magic number.
//   - 1024 can lose: fewer, bigger blocks; a block's 32 warps wait at the
//     barrier for the slowest one; at most 1-2 resident blocks per SM.
//   - 128 can lose on some GPUs: more blocks -> more atomics and block
//     scheduling overhead; and the per-SM block limit can cap occupancy.
// Advantages:
//   - Replaces guessing with a measurement; the method generalizes to every
//     kernel (template the block size, sweep, keep the best per GPU).
// Disadvantages:
//   - One template instance per size (longer compile).


// ============================================================
// HOST HELPERS
// ============================================================

static void initialize_data(std::vector<float>& x)
{
    uint32_t state = 12345u;
    for (float& v : x) {
        state = state * 1664525u + 1013904223u;
        v = (state >> 8) * (1.0f / 16777216.0f);                // [0, 1)
    }
}

static double cpu_sum_double(const std::vector<float>& x)
{
    double s = 0.0;
    for (float v : x) s += v;
    return s;
}

static uint32_t float_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

template <typename Launcher>
static float benchmark(Launcher launch, int iterations = 100)
{
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < 5; ++i) launch();                       // warm-up
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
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

template <typename Kernel>
static int occupancy_grid(Kernel kernel, int threads, int numSMs)
{
    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, kernel, threads, 0));
    return std::max(1, numSMs * perSM);
}

struct Result {
    std::string name;
    float       ms;
    int         blocks;          // grid size used
    double      rel_err;
    bool        deterministic;
    bool        ok;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int    N         = (1 << 26) + 3;          // 64M floats = 256 MB: big enough to measure bandwidth
    const double TOLERANCE = 1e-5;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d floats (%.0f MB), N %% 4 = %d\n\n", N, N * 4.0 / 1e6, N % 4);

    // ---------------- Data ----------------
    std::vector<float> h_in(N);
    initialize_data(h_in);
    const double ref = cpu_sum_double(h_in);

    float *d_in = nullptr, *d_copy = nullptr, *d_part = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in,   (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_copy, (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part, 65536 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out,  sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
    if ((reinterpret_cast<uintptr_t>(d_in) & 15u) != 0) { std::fprintf(stderr, "input not 16-byte aligned\n"); return EXIT_FAILURE; }

    std::vector<Result> results;

    // Runs a variant once (poisoned output), checks accuracy, repeats 5x for
    // determinism, then times it.
    auto add = [&](const std::string& name, int blocks, const std::function<void()>& run) {
        CUDA_CHECK(cudaMemset(d_out, 0xFF, sizeof(float)));
        CUDA_CHECK(cudaMemset(d_part, 0xFF, 65536 * sizeof(float)));
        run();
        CUDA_KERNEL_CHECK();
        float first = 0.0f;
        CUDA_CHECK(cudaMemcpy(&first, d_out, sizeof(float), cudaMemcpyDeviceToHost));
        bool same = true;
        for (int r = 0; r < 5; ++r) {
            run();
            float again = 0.0f;
            CUDA_CHECK(cudaMemcpy(&again, d_out, sizeof(float), cudaMemcpyDeviceToHost));
            same = same && float_bits(again) == float_bits(first);
        }
        const double err = std::fabs((double)first - ref) / ref;
        results.push_back({name, benchmark(run), blocks, err, same, std::isfinite(first) && err < TOLERANCE});
    };

    // ---------------- 0. Bandwidth reference ----------------
    results.push_back({"0. Bandwidth reference (memcpy D2D)",
                       benchmark([&]() { CUDA_CHECK(cudaMemcpyAsync(d_copy, d_in, (size_t)N * sizeof(float),
                                                                    cudaMemcpyDeviceToDevice)); }),
                       0, 0.0, true, true});

    // ---------------- R. Reference ----------------
    {
        const int G = occupancy_grid(sum_float4_ref<256>, 256, numSMs);
        add("R. Reference: float4 + grid-stride", G, [&]() {
            sum_float4_ref<256><<<G, 256>>>(d_in, d_part, N);
            sum_partials<256><<<1, 256>>>(d_part, d_out, G); });
    }

    // ---------------- 14. ILP sweep (U = 1, 2, 4, 8), BS = 256 ----------------
    auto ilp_atomic = [&](auto kernel, const char* name) {
        const int G = occupancy_grid(kernel, 256, numSMs);
        add(name, G, [&, kernel, G]() {
            CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(float)));
            kernel<<<G, 256>>>(d_in, d_out, N); });
    };
    ilp_atomic(sum_ilp_atomic<256, 1>, "14. Full combined, U = 1 (atomic)");
    ilp_atomic(sum_ilp_atomic<256, 2>, "14. Full combined, U = 2 (atomic)");
    ilp_atomic(sum_ilp_atomic<256, 4>, "14. Full combined, U = 4 (atomic)");
    ilp_atomic(sum_ilp_atomic<256, 8>, "14. Full combined, U = 8 (atomic)");

    // ---------------- 14d. Deterministic version (U = 4) ----------------
    {
        const int G = occupancy_grid(sum_ilp_partials<256, 4>, 256, numSMs);
        add("14d. Full combined, U = 4 (deterministic)", G, [&]() {
            sum_ilp_partials<256, 4><<<G, 256>>>(d_in, d_part, N);
            sum_partials<256><<<1, 256>>>(d_part, d_out, G); });
    }

    // ---------------- 15. Cooperative Groups (U = 4) ----------------
    {
        const int G = occupancy_grid(sum_cg<256, 4>, 256, numSMs);
        add("15. Cooperative Groups cg::reduce", G, [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(float)));
            sum_cg<256, 4><<<G, 256>>>(d_in, d_out, N); });
    }

    // ---------------- 16. Block size sweep (U = 4, atomic) ----------------
    auto sweep = [&](auto kernel, int bs, const char* name) {
        const int G = occupancy_grid(kernel, bs, numSMs);
        add(name, G, [&, kernel, bs, G]() {
            CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(float)));
            kernel<<<G, bs>>>(d_in, d_out, N); });
    };
    sweep(sum_ilp_atomic<128,  4>, 128,  "16. Block size 128  (U = 4)");
    sweep(sum_ilp_atomic<256,  4>, 256,  "16. Block size 256  (U = 4)");
    sweep(sum_ilp_atomic<512,  4>, 512,  "16. Block size 512  (U = 4)");
    sweep(sum_ilp_atomic<1024, 4>, 1024, "16. Block size 1024 (U = 4)");

    // ---------------- Results table ----------------
    float ref_ms = 0.0f;
    for (const Result& r : results) if (r.name.rfind("R.", 0) == 0) ref_ms = r.ms;

    std::printf("%-44s %9s %8s %7s %8s %7s %9s %5s  %s\n",
                "Strategy", "ms", "GB/s", "%peak", "vs ref", "blocks", "rel err", "same", "check");
    std::printf("%s\n", std::string(112, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const bool is_copy = r.name[0] == '0';
        const double bytes = is_copy ? 8.0 * N : 4.0 * N;          // copy reads + writes
        const double gbs   = bytes / (r.ms * 1e-3) / 1e9;
        const double pct   = peakGBs > 0.0 ? 100.0 * gbs / peakGBs : 0.0;
        std::printf("%-44s %9.4f %8.1f %6.1f%% %7.2fx %7d %9.1e %5s  %s\n",
                    r.name.c_str(), r.ms, gbs, pct, ref_ms > 0.0f ? ref_ms / r.ms : 0.0,
                    r.blocks, r.rel_err, r.deterministic ? "yes" : "NO", r.ok ? "OK" : "FAIL");
        all_ok = all_ok && r.ok;
    }
    std::printf("\nCPU double reference sum = %.3f\n", ref);
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_copy));
    CUDA_CHECK(cudaFree(d_part)); CUDA_CHECK(cudaFree(d_out));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — COMBINED ADVANCED STRATEGIES
// ============================================================================
//
//  #   | Strategy                 | What is new                                   | Bytes | Launches | Determ. | Use when
//  ----+--------------------------+-----------------------------------------------+-------+----------+---------+-------------------------------
//  R   | float4 + grid-stride     | (reference, strategy 9 of the first file)     | 4N    | 2        | yes     | the baseline to beat
//  14  | full combined, U = 1..8  | U independent float4 loads in flight + U      | 4N    | 1        | NO      | big GPUs not yet at the limit
//      |                          | accumulators (ILP / Little's law)             |       |          |         |
//  14d | full combined, partials  | same, fixed-order finish                      | 4N    | 2        | yes     | libraries, training loops
//  15  | Cooperative Groups       | cg::reduce, no hand-written masks             | 4N    | 1        | NO      | modern, readable code; sub-warp tiles
//  16  | block size sweep         | measure 128 / 256 / 512 / 1024                | 4N    | 1        | NO      | tuning any kernel per GPU
//
//  WHAT TO EXPECT (predict before you run):
//    - U = 1 -> 2 -> 4: faster until DRAM is saturated, then flat; U = 8 may
//      lose (registers -> lower occupancy). The bigger the GPU (more bandwidth
//      to fill), the more U helps. On a T4 the curve may be almost flat.
//    - 14 vs 14d: the same speed; only 14d gives the same bits every run.
//    - 15 = 14 with U = 4: Cooperative Groups costs nothing.
//    - 16: a nearly flat curve; 1024 sometimes a bit slower.
//    - Everything here lands within a few percent of the memcpy line: that is
//      the ceiling. Past this point, a faster sum needs FEWER BYTES
//      (FP16/BF16 input), not a better kernel.
//
//  THE LESSONS:
//    1. Once the read is coalesced and vectorized, the remaining knob is
//       bytes IN FLIGHT: issue several independent loads before using them.
//    2. Independent accumulators remove the add dependency chain (and reduce
//       rounding error a little).
//    3. Cooperative Groups = the same hardware shuffles with safer, clearer code.
//    4. Block size: measure it; for memory-bound kernels it rarely matters
//       once the GPU is full.
//    5. At the bandwidth ceiling, only reducing bytes makes it faster.
// ============================================================================
