// ============================================================================
//  2D JACOBI / HEAT EQUATION — OPTIMIZATION STRATEGIES
// ============================================================================
//  Explicit heat diffusion on an N x N grid, T time steps:
//      u'[y][x] = u + a * (u[y-1][x] + u[y+1][x] + u[y][x-1] + u[y][x+1] - 4u),  a = 0.2
//  Dirichlet boundary: the outer ring of cells never changes.
//  Every step reads the WHOLE grid and writes the whole grid (out-of-place,
//  "ping-pong" buffers): Jacobi iteration = a 5-point stencil applied T times.
//
//  What is NEW compared to one-shot stencils:
//    1. MANY ITERATIONS: per-step launch overhead and per-step DRAM traffic
//       (8 B/cell/step) dominate. One step has only 5 FLOPs per 8 bytes.
//    2. TEMPORAL BLOCKING: do K steps on a tile in shared memory before
//       writing back -> DRAM traffic / K. The price: the tile must carry a
//       halo of width K, and the halo cells are computed redundantly
//       (a shrinking "trapezoid" per step).
//    3. PERSISTENT KERNEL: one launch for all T steps with grid.sync().
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo jacobi2d_heat_optimized.cu -o jacobi2d
//  Run:     ./jacobi2d
//
//  Strategy list:
//   BASIC
//     1. CPU reference (T steps)
//     2. Naive: thread per cell, one launch per step, ping-pong buffers
//     3. Shared-memory tile (32x8 + 1-cell frame), one launch per step
//   ADVANCED
//     4. Registers + warp shuffles: each thread walks 16 rows keeping up/center/down
//        in registers; left/right neighbors from adjacent lanes (no shared memory)
//     5. Temporal blocking: K steps per launch inside shared memory (trapezoid)
//     6. Persistent cooperative kernel: all T steps in ONE launch, grid.sync() per step
//     7. FP16 storage (strategy 4 with half buffers, FP32 math)
//   COMBINED
//     8. Temporal-blocking depth sweep K = 2, 4, 8 (traffic / K vs redundant halo work)
//     9. Roofline: cell updates per second vs the bandwidth limit (8 B per cell per step)
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>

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

constexpr float ALPHA = 0.2f;                   // stable for a <= 0.25
constexpr int BX = 32, BY = 8;
constexpr int RY = 16;                          // strategy 4: rows per thread
constexpr unsigned FULL_MASK = 0xffffffffu;

__host__ __device__ __forceinline__ float upd(float c, float n, float s, float w, float e)
{
    return c + ALPHA * ((n + s + w + e) - 4.0f * c);
}

__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__half v) { return __half2float(v); }
__device__ __forceinline__ void st(float* p, float v) { *p = v; }
__device__ __forceinline__ void st(__half* p, float v) { *p = __float2half(v); }

template <typename T>
__device__ __forceinline__ float ld0(const T* __restrict__ u, int y, int x, int N)
{
    return (x >= 0 && x < N && y >= 0 && y < N) ? to_f(u[static_cast<size_t>(y) * N + x]) : 0.0f;
}
__device__ __forceinline__ bool interior(int y, int x, int N) { return x > 0 && x < N - 1 && y > 0 && y < N - 1; }


// ============================================================
// 2. NAIVE: ONE LAUNCH PER STEP
// ============================================================
// Definition: thread (x, y) reads its 4 neighbors from global memory and
//   writes the new value to the OTHER buffer; boundary cells copy themselves.
// Idea: out-of-place update = no race between reading old and writing new values.
// What it does: T launches, pointers swapped on the host after each.
// Advantages: simplest correct Jacobi. Disadvantages: 5 loads per cell
//   (L1/L2 catch most), 8 B/cell/step of DRAM traffic, T launch overheads.

__global__ void jacobi_naive(const float* __restrict__ in, float* __restrict__ out, int N)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= N || y >= N) return;
    const size_t i = static_cast<size_t>(y) * N + x;
    out[i] = interior(y, x, N) ? upd(in[i], in[i - N], in[i + N], in[i - 1], in[i + 1]) : in[i];
}


// ============================================================
// 3. SHARED-MEMORY TILE PER STEP
// ============================================================
// Definition: a 32x8 output tile + 1-cell frame (10 x 34) in shared memory.
// Idea: each cell is read from DRAM ~(10*34)/(8*32) = 1.33 times per step.
// What it does: strided frame load, sync, 5-point update from shared.
// Advantages: explicit reuse. Disadvantages: the thin tile's frame costs 33%;
//   a barrier per step per block; still one launch per step.

__device__ __forceinline__ void tile_step(const float* __restrict__ in, float* __restrict__ out, int N,
                                          int ox, int oy, float (*s)[BX + 2])
{
    const int tid = threadIdx.y * BX + threadIdx.x;
    for (int l = tid; l < (BY + 2) * (BX + 2); l += BX * BY) {
        const int r = l / (BX + 2), c = l % (BX + 2);
        s[r][c] = ld0(in, oy - 1 + r, ox - 1 + c, N);
    }
    __syncthreads();
    const int x = ox + threadIdx.x, y = oy + threadIdx.y;
    const int r = threadIdx.y + 1, c = threadIdx.x + 1;
    if (x < N && y < N)
        out[static_cast<size_t>(y) * N + x] = interior(y, x, N) ? upd(s[r][c], s[r - 1][c], s[r + 1][c], s[r][c - 1], s[r][c + 1]) : s[r][c];
    __syncthreads();                                              // s reused by the next tile (strategy 6)
}

__global__ void __launch_bounds__(BX * BY)
jacobi_smem(const float* __restrict__ in, float* __restrict__ out, int N)
{
    __shared__ float s[BY + 2][BX + 2];
    tile_step(in, out, N, blockIdx.x * BX, blockIdx.y * BY, s);
}


// ============================================================
// 4 / 7. REGISTERS + WARP SHUFFLES (float or half storage)
// ============================================================
// Definition: a warp owns 32 columns x 16 rows. Each lane walks DOWN its
//   column keeping (up, center, down) in registers: moving one row loads
//   only the new "down" value. Left/right neighbors are the adjacent lanes'
//   "center" -> __shfl_up_sync / __shfl_down_sync. Lanes 0 and 31 load the
//   one value outside the warp from global memory.
// Idea: register sliding window in y + register exchange in x:
//   ~1.07 global loads per cell, no shared memory, no __syncthreads.
// What it does: 32 x 128 cells per block (8 warps x 16 rows).
// Advantages: the fewest instructions and loads per cell of all 1-step kernels.
// Disadvantages: N % 32 == 0 and N % 128 == 0 (or extra masking); still a launch per step.
// T = __half (strategy 7): 4 B/cell/step instead of 8 -> ~2x for this
//   memory-bound kernel; error grows with the number of steps (rounding to
//   11-bit mantissa every step).

template <typename T>
__global__ void __launch_bounds__(BX * BY)
jacobi_regs(const T* __restrict__ in, T* __restrict__ out, int N)
{
    const int lane = threadIdx.x;                                 // blockDim.x == 32: a warp is one row of lanes
    const int x = blockIdx.x * BX + lane;
    const int y0 = (blockIdx.y * BY + threadIdx.y) * RY;
    float up = ld0(in, y0 - 1, x, N);
    float c  = ld0(in, y0, x, N);
    #pragma unroll 4
    for (int r = 0; r < RY; ++r) {
        const int y = y0 + r;
        const float dn = ld0(in, y + 1, x, N);
        float left  = __shfl_up_sync(FULL_MASK, c, 1);
        float right = __shfl_down_sync(FULL_MASK, c, 1);
        if (lane == 0)  left  = ld0(in, y, x - 1, N);
        if (lane == 31) right = ld0(in, y, x + 1, N);
        if (y < N) st(&out[static_cast<size_t>(y) * N + x], interior(y, x, N) ? upd(c, up, dn, left, right) : c);
        up = c;
        c = dn;
    }
}


// ============================================================
// 5. TEMPORAL BLOCKING (K steps per launch, shared memory)
// ============================================================
// Definition: a block loads a (32+2K) x (32+2K) region (its 32x32 output
//   tile + a K-wide halo) and performs K time steps IN SHARED MEMORY
//   (two buffers), then writes only the 32x32 center.
// Idea: after step s, only cells at distance >= s from the region edge are
//   still correct (their dependence cone fits inside the region): the valid
//   region shrinks by 1 cell per step (a trapezoid in space-time). After K
//   steps exactly the center 32x32 is valid.
// What it does: T/K launches; per launch: 1 read + 1 write of each cell
//   (+ halo) for K steps of work -> DRAM traffic per step / ~K.
// Advantages: breaks the 8 B/cell/step bandwidth wall.
// Disadvantages: redundant work on the halo ((32+2K)^2 vs 32^2 cells in the
//   first step); more shared memory; K must divide T; barrier per step.

template <int K>
__global__ void __launch_bounds__(BX * BY)
jacobi_temporal(const float* __restrict__ in, float* __restrict__ out, int N)
{
    constexpr int TS = 32 + 2 * K;
    __shared__ float sa[TS][TS + 1];
    __shared__ float sb[TS][TS + 1];
    const int tid = threadIdx.y * BX + threadIdx.x;
    const int ox = blockIdx.x * 32, oy = blockIdx.y * 32;
    for (int l = tid; l < TS * TS; l += BX * BY) {
        const int r = l / TS, c = l % TS;
        sa[r][c] = ld0(in, oy - K + r, ox - K + c, N);
    }
    __syncthreads();
    float (*src)[TS + 1] = sa;
    float (*dst)[TS + 1] = sb;
    #pragma unroll 1
    for (int s = 1; s <= K; ++s) {
        const int lo = s, hi = TS - s;                            // cells still valid after this step
        const int w = hi - lo;
        for (int l = tid; l < w * w; l += BX * BY) {
            const int r = lo + l / w, c = lo + l % w;
            const int gy = oy - K + r, gx = ox - K + c;
            dst[r][c] = interior(gy, gx, N) ? upd(src[r][c], src[r - 1][c], src[r + 1][c], src[r][c - 1], src[r][c + 1])
                                            : src[r][c];          // boundary / outside: fixed
        }
        __syncthreads();
        float (*t)[TS + 1] = src; src = dst; dst = t;
    }
    for (int l = tid; l < 32 * 32; l += BX * BY) {
        const int r = l / 32, c = l % 32;
        const int gy = oy + r, gx = ox + c;
        if (gy < N && gx < N) out[static_cast<size_t>(gy) * N + gx] = src[K + r][K + c];
    }
}


// ============================================================
// 6. PERSISTENT COOPERATIVE KERNEL (one launch for T steps)
// ============================================================
// Definition: launch only as many blocks as can be resident; each block
//   loops over many tiles (grid-stride), and grid.sync() separates steps.
// Idea: replace T kernel launches (each a few microseconds + a drain of
//   the GPU) by T grid-wide barriers; buffers swap inside the kernel.
// What it does: for t in 0..T-1: all tiles of step t (strategy 3's tile
//   code), grid.sync().
// Advantages: no launch overhead; the clearest structure for iterative solvers.
// Disadvantages: requires cudaLaunchCooperativeKernel; grid.sync() itself
//   costs ~ a few microseconds; fewer blocks than tiles (grid-stride).

__global__ void __launch_bounds__(BX * BY)
jacobi_persistent(float* a, float* b, int N, int T)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ float s[BY + 2][BX + 2];
    const int tx = N / BX, ty = N / BY, tiles = tx * ty;
    for (int t = 0; t < T; ++t) {
        const float* in = (t & 1) ? b : a;
        float* out = (t & 1) ? a : b;
        for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x)
            tile_step(in, out, N, (tile % tx) * BX, (tile / tx) * BY, s);
        grid.sync();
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
    const int iterations = one_ms > 200.0f ? 2 : (one_ms > 20.0f ? 5 : 20);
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
    const int N = 4096;                                           // N % 128 == 0
    const int T = 64;                                             // divisible by 2, 4, 8 (temporal blocking)
    const size_t n = static_cast<size_t>(N) * N;

    int dev = 0, memClockKHz = 0, busBits = 0, numSMs = 0, coop = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;
    std::printf("GPU: %s, ~%.0f GB/s -> one-step-per-pass limit ~ %.1f Gcell-updates/s (8 B/cell/step)\n",
                prop.name, peakGBs, peakGBs / 8.0);
    std::printf("Grid %d x %d, T = %d steps\n\n", N, N, T);

    // ---------------- Initial state + 1. CPU reference ----------------
    std::vector<float> h0(n);
    std::vector<__half> h0h(n);
    uint32_t s = 5u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        h0h[i] = __float2half((s >> 8) * (1.0f / 16777216.0f));
        h0[i] = __half2float(h0h[i]);                             // identical start for float and half runs
    }
    std::vector<float> ra(h0), rb(n);
    for (int t = 0; t < T; ++t) {
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                const size_t i = static_cast<size_t>(y) * N + x;
                rb[i] = (x > 0 && x < N - 1 && y > 0 && y < N - 1) ? upd(ra[i], ra[i - N], ra[i + N], ra[i - 1], ra[i + 1]) : ra[i];
            }
        std::swap(ra, rb);
    }
    const std::vector<float>& ref = ra;

    float *d_a, *d_b;
    __half *d_ha, *d_hb;
    CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ha, n * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_hb, n * sizeof(__half)));

    const dim3 b2(BX, BY);
    const dim3 g_naive(N / BX, N / BY), g_regs(N / BX, N / (BY * RY)), g_tb(N / 32, N / 32);

    // Every run lambda performs T steps and leaves the result in d_a (T even).
    auto s2 = [&]() { for (int t = 0; t < T; ++t) jacobi_naive<<<g_naive, b2>>>((t & 1) ? d_b : d_a, (t & 1) ? d_a : d_b, N); };
    auto s3 = [&]() { for (int t = 0; t < T; ++t) jacobi_smem<<<g_naive, b2>>>((t & 1) ? d_b : d_a, (t & 1) ? d_a : d_b, N); };
    auto s4 = [&]() { for (int t = 0; t < T; ++t) jacobi_regs<float><<<g_regs, b2>>>((t & 1) ? d_b : d_a, (t & 1) ? d_a : d_b, N); };
    auto s5k = [&](int K) {
        const int L = T / K;
        for (int q = 0; q < L; ++q) {
            const float* in = (q & 1) ? d_b : d_a;
            float* out = (q & 1) ? d_a : d_b;
            if (K == 2) jacobi_temporal<2><<<g_tb, b2>>>(in, out, N);
            else if (K == 4) jacobi_temporal<4><<<g_tb, b2>>>(in, out, N);
            else jacobi_temporal<8><<<g_tb, b2>>>(in, out, N);
        }
    };
    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, jacobi_persistent, BX * BY, 0));
    const int g_persist = std::max(1, perSM * numSMs);
    auto s6 = [&]() {
        int n_ = N, t_ = T;
        void* args[] = {&d_a, &d_b, &n_, &t_};
        CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(jacobi_persistent), dim3(g_persist), b2, args, 0, 0));
    };
    auto s7 = [&]() { for (int t = 0; t < T; ++t) jacobi_regs<__half><<<g_regs, b2>>>((t & 1) ? d_hb : d_ha, (t & 1) ? d_ha : d_hb, N); };

    struct Strategy { const char* name; int launches; bool half; bool coop; std::function<void()> run; };
    const std::vector<Strategy> st = {
        {"2. Naive, launch per step",                T,     false, false, s2},
        {"3. Shared tile, launch per step",          T,     false, false, s3},
        {"4. Registers + shuffles",                  T,     false, false, s4},
        {"5. Temporal blocking K=4",                 T / 4, false, false, [&]() { s5k(4); }},
        {"6. Persistent cooperative, grid.sync",     1,     false, true,  s6},
        {"7. FP16 storage (strategy 4)",             T,     true,  false, s7},
    };

    std::vector<float> got(n);
    std::vector<__half> goth(n);
    bool all_ok = true;
    auto reset = [&](bool half) {
        if (half) CUDA_CHECK(cudaMemcpy(d_ha, h0h.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
        else      CUDA_CHECK(cudaMemcpy(d_a, h0.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    };
    auto error = [&](bool half) {
        double e = 0;
        if (half) {
            CUDA_CHECK(cudaMemcpy(goth.data(), d_ha, n * sizeof(__half), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i) e = std::max(e, static_cast<double>(std::fabs(__half2float(goth[i]) - ref[i])));
        } else {
            CUDA_CHECK(cudaMemcpy(got.data(), d_a, n * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i) e = std::max(e, static_cast<double>(std::fabs(got[i] - ref[i])));
        }
        return e;
    };

    std::printf("%-40s %9s %10s %12s %10s %10s\n", "Strategy", "launches", "ms", "Gupdates/s", "eff. GB/s", "max err");
    std::printf("%s\n", std::string(98, '-').c_str());
    for (const Strategy& x : st) {
        if (x.coop && !coop) { std::printf("%-40s   (cooperative launch not supported)\n", x.name); continue; }
        reset(x.half);
        x.run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        const double e = error(x.half);
        const bool ok = e < (x.half ? 2e-2 : 1e-4);
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        const double gups = static_cast<double>(n) * T / (ms * 1e-3) / 1e9;
        std::printf("%-40s %9d %10.3f %12.2f %10.1f %10.2e %s\n", x.name, x.launches, ms, gups, gups * 8.0, e, ok ? "OK" : "!!");
    }

    // ---------------- 8. Temporal-blocking depth sweep ----------------
    std::printf("\n8. Temporal blocking depth (redundant work = (32+2K)^2 / 32^2 in the first step)\n");
    for (int K : {2, 4, 8}) {
        reset(false);
        s5k(K);
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        const double e = error(false);
        all_ok = all_ok && e < 1e-4;
        const float ms = benchmark([&]() { s5k(K); });
        const double gups = static_cast<double>(n) * T / (ms * 1e-3) / 1e9;
        std::printf("   K = %d: %3d launches, %9.3f ms, %8.2f Gupdates/s, halo work x%.2f, err %.1e %s\n", K, T / K, ms, gups,
                    (32.0 + 2 * K) * (32.0 + 2 * K) / 1024.0, e, e < 1e-4 ? "OK" : "!!");
    }
    std::printf("\n9. 'eff. GB/s' = updates/s x 8 B: above the DRAM peak (%.0f GB/s) means the strategy reuses data across steps.\n", peakGBs);

    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_ha)); CUDA_CHECK(cudaFree(d_hb));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — 2D JACOBI / HEAT
// ============================================================================
//
//  #  | Strategy                    | DRAM bytes / cell / step | Launches | Use when
//  ---+-----------------------------+--------------------------+----------+------------------------------------
//  1  | CPU reference               | —                        | —        | validation
//  2  | naive                       | ~8 (caches help)         | T        | baseline
//  3  | shared tile 32x8            | ~8 (frame 1.33x loads)   | T        | explicit reuse
//  4  | registers + shuffles        | ~8, fewest instructions  | T        | best single-step kernel
//  5  | temporal blocking K         | ~8 / K (+ halo)          | T / K    | many steps, bandwidth-bound: DEFAULT
//  6  | persistent + grid.sync      | ~8                       | 1        | small grids (launch overhead dominates)
//  7  | FP16 storage                | ~4                       | T        | tolerance allows (error grows with T)
//  8  | K sweep                     | —                        | —        | sweet spot K ~ 4-8
//  9  | roofline                    | —                        | —        | > DRAM peak only with temporal reuse
//
//  THE LESSONS:
//    1. Iterative stencils are bandwidth-bound PER STEP: the only way past the
//       8 B/cell/step wall is reuse ACROSS steps (temporal blocking).
//    2. Temporal blocking trades redundant halo computation for DRAM traffic:
//       the dependence cone shrinks the valid region by r cells per step.
//    3. Register sliding windows + warp shuffles give the leanest single step.
//    4. Persistent kernels remove launch overhead — they matter when one step is short.
//    5. Lower precision halves traffic but accumulates rounding over T steps.
// ============================================================================
