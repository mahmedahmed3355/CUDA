// ============================================================================
//  ACTIVE-SET (WAVEFRONT) COMPACTION FOR ITERATIVE WORK — OPTIMIZATION STRATEGIES
// ============================================================================
//  Many GPU algorithms iterate per element until a condition holds: ray
//  bounces in path tracing (wavefront path tracers), particles dying in a
//  Monte Carlo transport code, convergence of per-pixel solvers, escape-time
//  fractals, iterative refinement. Elements finish at very different times.
//  In SIMT execution a warp runs until its SLOWEST lane finishes: finished
//  lanes idle (divergence). Removing finished elements = compacting the
//  ACTIVE SET between rounds, so warps are refilled with live work.
//
//  Workload: escape-time iteration z <- z^2 + c over a 2048 x 2048 grid,
//  max 1,024 iterations (a heavy-tailed mix of 1-iteration and
//  1,024-iteration elements, spatially clustered). Exact iteration counts
//  are validated against the CPU (rounded operations without FMA).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_active_set_optimized.cu -o cmp_active_set
//  Run:     ./cmp_active_set
//
//  Strategy list:
//   BASIC
//     1. One kernel, every thread iterates to completion (warps wait for their slowest lane)
//     2. Rounds of 32 iterations over ALL elements (finished threads exit early, but every
//        round still launches and schedules all N threads)
//   ADVANCED
//     3. Rounds over an ACTIVE LIST, warp-aggregated (unordered) compaction after every round
//     4. Same with ordered compaction (CUB DeviceSelect::Flagged): keeps spatial coherence
//     5. Compaction only every 4 rounds (amortize the compaction cost)
//   COMBINED
//     6. Persistent threads with per-thread DYNAMIC FETCHING (atomic work counter): no
//        compaction at all, a lane that finishes grabs a new element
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

constexpr int W = 2048, H = 2048, N = W * H;
constexpr int MAX_IT = 1024, ROUND = 32;
constexpr int BLOCK = 256;
constexpr unsigned FULL_MASK = 0xffffffffu;

#ifdef __CUDA_ARCH__
#define MUL(a, b) __fmul_rn((a), (b))
#define ADD(a, b) __fadd_rn((a), (b))
#define SUB(a, b) __fsub_rn((a), (b))
#else
#define MUL(a, b) ((a) * (b))
#define ADD(a, b) ((a) + (b))
#define SUB(a, b) ((a) - (b))
#endif

__host__ __device__ __forceinline__ void pixel_c(int p, float& cx, float& cy)
{
    cx = ADD(-2.0f, MUL(static_cast<float>(p % W), 3.0f / W));
    cy = ADD(-1.5f, MUL(static_cast<float>(p / W), 3.0f / H));
}

// advance one element by up to `steps` iterations; returns true when finished
__host__ __device__ __forceinline__ bool advance(float cx, float cy, float& x, float& y, int& it, int steps)
{
    for (int k = 0; k < steps; ++k) {
        if (it >= MAX_IT) return true;
        const float xx = MUL(x, x), yy = MUL(y, y);
        if (ADD(xx, yy) > 4.0f) return true;
        const float xy = MUL(x, y);
        x = ADD(SUB(xx, yy), cx);
        y = ADD(ADD(xy, xy), cy);
        ++it;
    }
    return it >= MAX_IT || ADD(MUL(x, x), MUL(y, y)) > 4.0f;
}


// ============================================================
// 1. ITERATE TO COMPLETION
// ============================================================
// Definition: thread per element runs all its iterations in one kernel.
// Disadvantages: a warp containing one 1,024-iteration lane and 31
//   1-iteration lanes costs 1,024 iterations x 32 lanes of issue slots.

__global__ void __launch_bounds__(BLOCK)
a_full(int* __restrict__ out)
{
    const int p = blockIdx.x * BLOCK + threadIdx.x;
    if (p >= N) return;
    float cx, cy, x = 0.f, y = 0.f;
    int it = 0;
    pixel_c(p, cx, cy);
    advance(cx, cy, x, y, it, MAX_IT + 1);
    out[p] = it;
}


// ============================================================
// 2. ROUNDS OVER ALL ELEMENTS
// ============================================================
// Definition: state (x, y, it, done) in memory; each round launches N
//   threads; finished threads return at once; others advance 32 steps.
//   The host stops when a round reports no active element.
// Disadvantages: idle lanes remain inside warps; finished threads still
//   cost a launch slot and a state load every round.

__global__ void __launch_bounds__(BLOCK)
a_round_all(float2* __restrict__ z, int* __restrict__ it, uint8_t* __restrict__ done, int* __restrict__ active)
{
    const int p = blockIdx.x * BLOCK + threadIdx.x;
    if (p >= N || done[p]) return;
    float cx, cy;
    pixel_c(p, cx, cy);
    float2 v = z[p];
    int i = it[p];
    const bool fin = advance(cx, cy, v.x, v.y, i, ROUND);
    z[p] = v; it[p] = i;
    if (fin) done[p] = 1; else atomicAdd(active, 1);
}


// ============================================================
// 3 / 4 / 5. ROUNDS OVER AN ACTIVE LIST
// ============================================================
// Definition: list = indices of live elements. Each round: thread per list
//   entry advances its element ROUND steps.
// 3: survivors are appended to the next list with warp-aggregated atomics
//    (order changes every round).
// 4: survivors are flagged; CUB DeviceSelect::Flagged builds the next list
//    keeping the original (spatial) order -> neighbouring elements, which
//    usually behave alike, stay in the same warp.
// 5: like 3 but the list is compacted only every 4th round; in between the
//    same list is re-launched (finished entries exit immediately).
// Advantages: launched work shrinks with the active set; warps are refilled.
// Disadvantages: compaction cost per round; state accessed through indices.

__global__ void __launch_bounds__(BLOCK)
a_round_list(const int* __restrict__ list, int n, float2* __restrict__ z, int* __restrict__ it, uint8_t* __restrict__ done,
             int* __restrict__ next, int* __restrict__ ncount, uint8_t* __restrict__ flag, int mode)
{
    const int k = blockIdx.x * BLOCK + threadIdx.x, lane = threadIdx.x & 31;
    bool alive = false;
    int p = 0;
    if (k < n) {
        p = list[k];
        if (!done[p]) {
            float cx, cy;
            pixel_c(p, cx, cy);
            float2 v = z[p];
            int i = it[p];
            const bool fin = advance(cx, cy, v.x, v.y, i, ROUND);
            z[p] = v; it[p] = i;
            if (fin) done[p] = 1;
            alive = !fin;
        }
    }
    if (mode == 0) {                                              // warp-aggregated append (strategy 3/5)
        const unsigned m = __ballot_sync(FULL_MASK, alive);
        int base = 0;
        if (lane == 0 && m) base = atomicAdd(ncount, __popc(m));
        base = __shfl_sync(FULL_MASK, base, 0);
        if (alive) next[base + __popc(m & ((1u << lane) - 1u))] = p;
    } else if (mode == 1) {                                       // flags for ordered compaction (strategy 4)
        if (k < n) flag[k] = alive;
    }                                                             // mode 2: no compaction this round
}


// ============================================================
// 6. PERSISTENT THREADS + DYNAMIC FETCHING
// ============================================================
// Definition: launch only enough threads to fill the GPU; each thread loops:
//   p = atomicAdd(&counter, 1); if p >= N stop; run element p to completion.
// Idea: instead of compacting the work, let every lane pull new work the
//   moment it finishes (independent thread scheduling lets lanes of a warp
//   progress on different elements). The tail is spread over all lanes.
// Advantages: no lists, no rounds, no host syncs.
// Disadvantages: lanes of a warp still execute in lockstep where they
//   diverge; one atomic per element (cheap here relative to the work).

__global__ void __launch_bounds__(BLOCK)
a_persistent(int* __restrict__ out, int* __restrict__ counter)
{
    for (;;) {
        const int p = atomicAdd(counter, 1);
        if (p >= N) return;
        float cx, cy, x = 0.f, y = 0.f;
        int it = 0;
        pixel_c(p, cx, cy);
        advance(cx, cy, x, y, it, MAX_IT + 1);
        out[p] = it;
    }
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
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));

    // ---- CPU reference ----
    std::vector<int> ref(N);
    long long total_it = 0;
    for (int p = 0; p < N; ++p) {
        float cx, cy, x = 0.f, y = 0.f;
        int it = 0;
        pixel_c(p, cx, cy);
        advance(cx, cy, x, y, it, MAX_IT + 1);
        ref[p] = it;
        total_it += it;
    }
    const long long maxed = std::count(ref.begin(), ref.end(), MAX_IT);
    std::printf("GPU: %s. %d elements, %lld total iterations (mean %.1f), %.1f%% run the full %d.\n\n",
                prop.name, N, total_it, double(total_it) / N, 100.0 * maxed / N, MAX_IT);

    int *d_out, *d_it, *d_l0, *d_l1, *d_cnt, *d_counter, *d_iota;
    float2* d_z;
    uint8_t *d_done, *d_flag;
    CUDA_CHECK(cudaMalloc(&d_out, N * 4)); CUDA_CHECK(cudaMalloc(&d_it, N * 4)); CUDA_CHECK(cudaMalloc(&d_z, N * 8ull));
    CUDA_CHECK(cudaMalloc(&d_l0, N * 4)); CUDA_CHECK(cudaMalloc(&d_l1, N * 4)); CUDA_CHECK(cudaMalloc(&d_iota, N * 4));
    CUDA_CHECK(cudaMalloc(&d_cnt, 4)); CUDA_CHECK(cudaMalloc(&d_counter, 4));
    CUDA_CHECK(cudaMalloc(&d_done, N)); CUDA_CHECK(cudaMalloc(&d_flag, N));
    std::vector<int> iota(N);
    std::iota(iota.begin(), iota.end(), 0);
    CUDA_CHECK(cudaMemcpy(d_iota, iota.data(), N * 4, cudaMemcpyHostToDevice));
    size_t tmp_bytes = 0;
    CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, tmp_bytes, d_l0, d_flag, d_l1, d_cnt, N));
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    auto reset_state = [&]() {
        CUDA_CHECK(cudaMemsetAsync(d_z, 0, N * 8ull));
        CUDA_CHECK(cudaMemsetAsync(d_it, 0, N * 4));
        CUDA_CHECK(cudaMemsetAsync(d_done, 0, N));
    };
    auto run_rounds_all = [&]() {
        reset_state();
        for (;;) {
            CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, 4));
            a_round_all<<<N / BLOCK, BLOCK>>>(d_z, d_it, d_done, d_cnt);
            int act = 0;
            CUDA_CHECK(cudaMemcpy(&act, d_cnt, 4, cudaMemcpyDeviceToHost));
            if (!act) break;
        }
    };
    // mode: 0 = warp-aggregated every round, 1 = ordered every round, 2 = warp-aggregated every 4th round
    auto run_list = [&](int mode) {
        reset_state();
        CUDA_CHECK(cudaMemcpyAsync(d_l0, d_iota, N * 4, cudaMemcpyDeviceToDevice));
        int* la = d_l0; int* lb = d_l1;
        int n = N;
        for (int round = 0; n > 0; ++round) {
            const bool compact_now = mode != 2 || round % 4 == 3;
            const int m = mode == 1 ? 1 : (compact_now ? 0 : 2);
            CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, 4));
            a_round_list<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(la, n, d_z, d_it, d_done, lb, d_cnt, d_flag, m);
            if (m == 1) { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::Flagged(d_tmp, b, la, d_flag, lb, d_cnt, n)); }
            if (m == 2) {                                         // keep the same list; stop once a compaction found nothing
                if (round * ROUND > MAX_IT + 4 * ROUND) n = 0;     // safety bound (never reached: compaction rounds end it)
                continue;
            }
            CUDA_CHECK(cudaMemcpy(&n, d_cnt, 4, cudaMemcpyDeviceToHost));
            std::swap(la, lb);
        }
        // copy iteration counts to the output array
        CUDA_CHECK(cudaMemcpyAsync(d_out, d_it, N * 4, cudaMemcpyDeviceToDevice));
    };

    int per = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, a_persistent, BLOCK, 0));
    const std::vector<std::pair<const char*, std::function<void()>>> st = {
        {"1. Iterate to completion (one kernel)", [&]() { a_full<<<N / BLOCK, BLOCK>>>(d_out); }},
        {"2. Rounds of 32 over all elements", [&]() { run_rounds_all(); CUDA_CHECK(cudaMemcpyAsync(d_out, d_it, N * 4, cudaMemcpyDeviceToDevice)); }},
        {"3. Active list, warp-aggregated compaction each round", [&]() { run_list(0); }},
        {"4. Active list, ordered CUB compaction each round", [&]() { run_list(1); }},
        {"5. Active list, compaction every 4 rounds", [&]() { run_list(2); }},
        {"6. Persistent threads + dynamic fetching", [&]() { CUDA_CHECK(cudaMemsetAsync(d_counter, 0, 4)); a_persistent<<<per * numSMs, BLOCK>>>(d_out, d_counter); }},
    };
    bool all_ok = true;
    std::vector<int> got(N);
    std::printf("  %-54s %10s %14s %8s\n", "Strategy", "ms", "G iter/s", "exact");
    std::printf("  %s\n", std::string(90, '-').c_str());
    for (const auto& [name, run] : st) {
        CUDA_CHECK(cudaMemset(d_out, 0xff, N * 4));
        run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, N * 4, cudaMemcpyDeviceToHost));
        const bool ok = got == ref;
        all_ok = all_ok && ok;
        const float ms = benchmark(run);
        std::printf("  %-54s %10.3f %14.2f %8s\n", name, ms, total_it / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
    }
    std::printf("\n  G iter/s = useful iterations per second (higher = fewer idle lanes and less overhead).\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_out), static_cast<void*>(d_it), static_cast<void*>(d_z), static_cast<void*>(d_l0),
                    static_cast<void*>(d_l1), static_cast<void*>(d_iota), static_cast<void*>(d_cnt), static_cast<void*>(d_counter),
                    static_cast<void*>(d_done), static_cast<void*>(d_flag), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — ACTIVE-SET COMPACTION
// ============================================================================
//
//  #  | Strategy                          | Idle lanes        | Overhead                 | Use when
//  ---+-----------------------------------+-------------------+--------------------------+-----------------------------
//  1  | iterate to completion             | many (tail)       | none                     | uniform work per element
//  2  | rounds over all elements          | many              | N threads per round      | never
//  3  | active list, warp-agg each round  | few               | append per warp, sync    | heavy-tailed work
//  4  | active list, ordered each round   | few + coherent    | CUB select per round     | coherent / memory-bound state
//  5  | compaction every 4 rounds         | some              | 1/4 of the compactions   | cheap rounds, costly compaction
//  6  | persistent + dynamic fetching     | few (per-lane)    | 1 atomic per element     | DEFAULT when state fits in registers
//
//  THE LESSONS:
//    1. SIMT cost = slowest lane per warp: remove finished lanes (compaction) or refill them (fetching).
//    2. Compact often enough to keep warps full, rarely enough to amortize the compaction.
//    3. Ordered compaction keeps similar elements together (coherence); unordered is cheaper.
// ============================================================================
