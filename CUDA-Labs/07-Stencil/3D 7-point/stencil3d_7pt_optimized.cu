// ============================================================================
//  3D 7-POINT STENCIL — OPTIMIZATION STRATEGIES (PMPP Chapter 8 and beyond)
// ============================================================================
//  out[z][y][x] = c0 * u[z][y][x]
//               + c1 * (u[z][y][x-1] + u[z][y][x+1] + u[z][y-1][x] + u[z][y+1][x]
//                       + u[z-1][y][x] + u[z+1][y][x])
//  Interior points only; points on the domain boundary are copied (out = in).
//  This is the discrete 3D Laplacian (heat / Poisson / CFD solvers, PDEs).
//
//  Why 3D is different from 2D:
//    - A 3D tile with a 1-cell halo on all 6 faces is expensive: an 8^3 input
//      tile has only 6^3 = 216 interior outputs (42%). Shared memory and
//      threads per block cap the tile size.
//    - The z neighbors are a whole PLANE (N^2 elements) apart in memory.
//  The classic answer ("2.5D blocking"): tile only x and y, and MARCH
//  through z with a sliding window of 3 planes (prev, curr, next). The
//  z neighbors of a point are just the same (x, y) in the previous / next
//  plane: they can live in REGISTERS.
//
//  Minimum traffic: 8 B/point (read + write); 13 FLOPs/point -> memory-bound.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo stencil3d_7pt_optimized.cu -o st3d
//  Run:     ./st3d
//
//  Strategy list:
//   BASIC
//     1. CPU reference
//     2. Naive, 8x8x8 blocks (PMPP's first kernel)
//     3. Naive, 32x4x2 blocks: block shape chosen for coalescing along x
//     4. Shared tiling, 8^3 input tile -> 6^3 outputs (PMPP 8.3)
//   ADVANCED
//     5. Thread coarsening in z: 32x32 threads, 3 shared planes, march through z (PMPP 8.4)
//     6. + register tiling: prev / next in registers, only the current plane shared (PMPP 8.5)
//     7. 2.5D output tile: 32x8 threads, every thread computes, halo loaded by edge
//        threads only, z chunks of 32 planes per block (more blocks, no idle threads)
//     8. + coarsening in y: each thread 2 rows (32x16 outputs per plane, smaller frame overhead)
//   COMBINED
//     9. Size sweep N = 128, 256, 384
//    10. Roofline: % of DRAM peak (8 B/point)
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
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

constexpr float C0 = 0.4f, C1 = 0.1f;

__host__ __device__ __forceinline__ size_t idx3(int z, int y, int x, int N)
{
    return (static_cast<size_t>(z) * N + y) * N + x;
}
__device__ __forceinline__ float ld0(const float* __restrict__ u, int z, int y, int x, int N)
{
    return (x >= 0 && x < N && y >= 0 && y < N && z >= 0 && z < N) ? __ldg(&u[idx3(z, y, x, N)]) : 0.0f;
}
__host__ __device__ __forceinline__ bool inner(int z, int y, int x, int N)
{
    return x > 0 && x < N - 1 && y > 0 && y < N - 1 && z > 0 && z < N - 1;
}
__host__ __device__ __forceinline__ float st7(float c, float xm, float xp, float ym, float yp, float zm, float zp)
{
    return C0 * c + C1 * (xm + xp + ym + yp + zm + zp);
}


// ============================================================
// 2 / 3. NAIVE (block shape is a template parameter)
// ============================================================
// Definition: thread per point, 7 global loads.
// Idea (2, 8x8x8): PMPP's starting point — cube-shaped blocks.
// Idea (3, 32x4x2): the SAME kernel with a block that is 32 wide in x: a warp
//   then reads 32 consecutive floats (one 128 B line) instead of 8 floats in
//   4 different rows. Block shape is a coalescing decision.
// Advantages: simple. Disadvantages: 7 loads per point (L1/L2 catch some).

template <int BXX, int BYY, int BZZ>
__global__ void __launch_bounds__(BXX * BYY * BZZ)
st3d_naive(const float* __restrict__ in, float* __restrict__ out, int N)
{
    const int x = blockIdx.x * BXX + threadIdx.x, y = blockIdx.y * BYY + threadIdx.y, z = blockIdx.z * BZZ + threadIdx.z;
    if (x >= N || y >= N || z >= N) return;
    const size_t i = idx3(z, y, x, N);
    const size_t P = static_cast<size_t>(N) * N;
    out[i] = inner(z, y, x, N) ? st7(in[i], in[i - 1], in[i + 1], in[i - N], in[i + N], in[i - P], in[i + P]) : in[i];
}


// ============================================================
// 4. SHARED TILING, 8^3 INPUT TILE (PMPP 8.3)
// ============================================================
// Definition: an 8x8x8 block loads an 8^3 input tile; the inner 6^3 threads compute.
// Idea: every neighbor read comes from shared memory.
// What it does: s[tz][ty][tx] = u(blockIdx*6 - 1 + t); sync; inner threads write.
// Advantages: textbook 3D tiling.
// Disadvantages: only 216 of 512 threads compute (42%); each input is loaded
//   (8/6)^3 = 2.4 times; 8-wide rows -> poor coalescing.

constexpr int IN3 = 8, OUT3 = IN3 - 2;

__global__ void __launch_bounds__(IN3 * IN3 * IN3)
st3d_tile3d(const float* __restrict__ in, float* __restrict__ out, int N)
{
    __shared__ float s[IN3][IN3][IN3];
    const int z = blockIdx.z * OUT3 + threadIdx.z - 1;
    const int y = blockIdx.y * OUT3 + threadIdx.y - 1;
    const int x = blockIdx.x * OUT3 + threadIdx.x - 1;
    s[threadIdx.z][threadIdx.y][threadIdx.x] = ld0(in, z, y, x, N);
    __syncthreads();
    const int tz = threadIdx.z, ty = threadIdx.y, tx = threadIdx.x;
    if (tz >= 1 && tz < IN3 - 1 && ty >= 1 && ty < IN3 - 1 && tx >= 1 && tx < IN3 - 1 && x < N && y < N && z < N) {
        out[idx3(z, y, x, N)] = inner(z, y, x, N)
            ? st7(s[tz][ty][tx], s[tz][ty][tx - 1], s[tz][ty][tx + 1], s[tz][ty - 1][tx], s[tz][ty + 1][tx], s[tz - 1][ty][tx], s[tz + 1][ty][tx])
            : s[tz][ty][tx];
    }
}


// ============================================================
// 5 / 6. THREAD COARSENING IN z (PMPP 8.4) + REGISTER TILING (PMPP 8.5)
// ============================================================
// Definition: a 32x32 block (2D) owns a 30x30 column of outputs and marches
//   through 30 consecutive z planes, keeping three planes (prev, curr, next).
// Idea: a 2D tile with a 1-cell frame is far cheaper than a 3D one:
//   (32/30)^2 = 1.14 loads per output instead of 2.4; and z-neighbors of the
//   next plane are reused as the current plane in the next iteration.
// REG = false (5): all three planes in shared memory (3 x 4 KB).
// REG = true  (6): prev and next are only needed at the thread's own (x, y)
//   -> keep them in REGISTERS; only curr (needed by x/y neighbors) is shared:
//   1/3 of the shared memory, fewer shared loads, higher occupancy.
// Disadvantages: still 2 x 30 + ... edge threads idle (30^2 / 32^2 = 88%
//   compute); two barriers per plane.

constexpr int IN2 = 32, OUT2 = IN2 - 2;

template <bool REG>
__global__ void __launch_bounds__(IN2 * IN2)
st3d_coarse_z(const float* __restrict__ in, float* __restrict__ out, int N)
{
    __shared__ float sPrev[REG ? 1 : IN2][IN2];
    __shared__ float sCurr[IN2][IN2];
    __shared__ float sNext[REG ? 1 : IN2][IN2];
    const int zStart = blockIdx.z * OUT2;
    const int y = blockIdx.y * OUT2 + threadIdx.y - 1;
    const int x = blockIdx.x * OUT2 + threadIdx.x - 1;
    const int ty = threadIdx.y, tx = threadIdx.x;
    float rPrev = ld0(in, zStart - 1, y, x, N), rCurr = ld0(in, zStart, y, x, N), rNext = 0.0f;
    if (!REG) sPrev[ty][tx] = rPrev;
    sCurr[ty][tx] = rCurr;
    for (int z = zStart; z < zStart + OUT2 && z < N; ++z) {
        rNext = ld0(in, z + 1, y, x, N);
        if (!REG) sNext[ty][tx] = rNext;
        __syncthreads();
        if (ty >= 1 && ty < IN2 - 1 && tx >= 1 && tx < IN2 - 1 && y < N && x < N) {
            const float c = sCurr[ty][tx];
            const float zm = REG ? rPrev : sPrev[ty][tx];
            const float zp = REG ? rNext : sNext[ty][tx];
            out[idx3(z, y, x, N)] = inner(z, y, x, N)
                ? st7(c, sCurr[ty][tx - 1], sCurr[ty][tx + 1], sCurr[ty - 1][tx], sCurr[ty + 1][tx], zm, zp) : c;
        }
        __syncthreads();
        if (REG) { rPrev = rCurr; rCurr = rNext; sCurr[ty][tx] = rCurr; }
        else     { sPrev[ty][tx] = sCurr[ty][tx]; sCurr[ty][tx] = sNext[ty][tx]; rPrev = rCurr; rCurr = rNext; }
    }
}


// ============================================================
// 7 / 8. 2.5D OUTPUT TILE: EVERY THREAD COMPUTES (+ COARSENING IN y)
// ============================================================
// Definition: block 32x8 threads; each thread owns RYT output rows (1 or 2)
//   of a 32 x (8*RYT) tile and marches through ZC = 32 planes. prev/next are
//   registers; the current plane + its 1-cell frame lives in shared memory.
//   The frame is loaded by the EDGE threads only (ty == 0 / last row for the
//   y-frame, tx == 0 / 31 for the x-frame): no idle threads in the compute.
// Idea: (a) output-tile mapping (like file 1 strategy 5) instead of input-tile;
//   (b) z chunks (grid.z = N / 32) give enough blocks to fill the GPU even
//   for N = 128; (c) RYT = 2 (strategy 8): a 32x16 tile has a frame of
//   (18*34)/(16*32) = 1.20 loads/output instead of 1.33, and two independent
//   rows per thread give more memory-level parallelism.
// What it does per plane: load next into registers; sync; write curr (+frame)
//   into shared; sync; compute; rotate registers.
// Advantages: the best general-purpose 3D stencil design (~80-90% of DRAM peak).
// Disadvantages: N % 32 == 0 here; halo threads diverge briefly on loads.

constexpr int TBX = 32, TBY = 8, ZC = 32;

template <int RYT>
__global__ void __launch_bounds__(TBX * TBY)
st3d_25d(const float* __restrict__ in, float* __restrict__ out, int N)
{
    constexpr int TY = TBY * RYT;
    __shared__ float s[TY + 2][TBX + 2];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x = blockIdx.x * TBX + tx;
    const int y0 = blockIdx.y * TY + ty * RYT;
    const int z0 = blockIdx.z * ZC;
    float prev[RYT], curr[RYT], next[RYT];
    #pragma unroll
    for (int k = 0; k < RYT; ++k) { prev[k] = ld0(in, z0 - 1, y0 + k, x, N); curr[k] = ld0(in, z0, y0 + k, x, N); }

    for (int z = z0; z < z0 + ZC; ++z) {
        #pragma unroll
        for (int k = 0; k < RYT; ++k) next[k] = ld0(in, z + 1, y0 + k, x, N);
        __syncthreads();                                          // previous plane fully consumed
        #pragma unroll
        for (int k = 0; k < RYT; ++k) {
            const int r = ty * RYT + k + 1;
            s[r][tx + 1] = curr[k];
            if (tx == 0)       s[r][0]       = ld0(in, z, y0 + k, x - 1, N);
            if (tx == TBX - 1) s[r][TBX + 1] = ld0(in, z, y0 + k, x + 1, N);
        }
        if (ty == 0)       s[0][tx + 1]      = ld0(in, z, y0 - 1, x, N);
        if (ty == TBY - 1) s[TY + 1][tx + 1] = ld0(in, z, y0 + RYT, x, N);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < RYT; ++k) {
            const int r = ty * RYT + k + 1, y = y0 + k;
            out[idx3(z, y, x, N)] = inner(z, y, x, N)
                ? st7(curr[k], s[r][tx], s[r][tx + 2], s[r - 1][tx + 1], s[r + 1][tx + 1], prev[k], next[k]) : curr[k];
            prev[k] = curr[k];
            curr[k] = next[k];
        }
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

struct Strategy { const char* name; std::function<void(int)> run; };

int main()
{
    const int NMAX = 384;                                         // multiple of 32 (strategies 7/8)
    const size_t nmax = static_cast<size_t>(NMAX) * NMAX * NMAX;

    int dev = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;
    std::printf("GPU: %s, ~%.0f GB/s. GB/s counts 8 bytes per point.\n\n", prop.name, peakGBs);

    std::vector<float> h_in(nmax);
    uint32_t s = 9u;
    for (auto& v : h_in) { s = s * 1664525u + 1013904223u; v = (s >> 8) * (1.0f / 16777216.0f); }
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, nmax * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, nmax * sizeof(float)));

    auto cdiv = [](int a, int b) { return (a + b - 1) / b; };
    const std::vector<Strategy> st = {
        {"2. Naive, 8x8x8 blocks",                  [&](int N) { st3d_naive<8, 8, 8><<<dim3(cdiv(N, 8), cdiv(N, 8), cdiv(N, 8)), dim3(8, 8, 8)>>>(d_in, d_out, N); }},
        {"3. Naive, 32x4x2 blocks (coalesced)",     [&](int N) { st3d_naive<32, 4, 2><<<dim3(cdiv(N, 32), cdiv(N, 4), cdiv(N, 2)), dim3(32, 4, 2)>>>(d_in, d_out, N); }},
        {"4. Shared 8^3 tile (PMPP 8.3)",           [&](int N) { st3d_tile3d<<<dim3(cdiv(N, OUT3), cdiv(N, OUT3), cdiv(N, OUT3)), dim3(IN3, IN3, IN3)>>>(d_in, d_out, N); }},
        {"5. Coarsening in z, 3 smem planes (8.4)", [&](int N) { st3d_coarse_z<false><<<dim3(cdiv(N, OUT2), cdiv(N, OUT2), cdiv(N, OUT2)), dim3(IN2, IN2)>>>(d_in, d_out, N); }},
        {"6. + register tiling (PMPP 8.5)",         [&](int N) { st3d_coarse_z<true><<<dim3(cdiv(N, OUT2), cdiv(N, OUT2), cdiv(N, OUT2)), dim3(IN2, IN2)>>>(d_in, d_out, N); }},
        {"7. 2.5D output tile, z chunks",           [&](int N) { st3d_25d<1><<<dim3(N / TBX, N / TBY, N / ZC), dim3(TBX, TBY)>>>(d_in, d_out, N); }},
        {"8. + coarsening in y (2 rows/thread)",    [&](int N) { st3d_25d<2><<<dim3(N / TBX, N / (TBY * 2), N / ZC), dim3(TBX, TBY)>>>(d_in, d_out, N); }},
    };

    bool all_ok = true;
    std::vector<std::vector<double>> sweep(st.size());
    const int sizes[3] = {128, 256, 384};
    std::vector<float> got, ref;
    for (int N : sizes) {
        const size_t n = static_cast<size_t>(N) * N * N;
        // the first n elements of h_in form an N^3 grid
        CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        ref.assign(n, 0.0f);                                       // 1. CPU reference
        for (int z = 0; z < N; ++z)
            for (int y = 0; y < N; ++y)
                for (int x = 0; x < N; ++x) {
                    const size_t i = idx3(z, y, x, N), P = static_cast<size_t>(N) * N;
                    ref[i] = inner(z, y, x, N) ? st7(h_in[i], h_in[i - 1], h_in[i + 1], h_in[i - N], h_in[i + N], h_in[i - P], h_in[i + P]) : h_in[i];
                }
        got.resize(n);
        const bool table = (N == NMAX);
        if (table) {
            std::printf("N = %d (%.1f M points)\n%-44s %9s %9s %8s %10s\n", N, n / 1e6, "Strategy", "ms", "GB/s", "% peak", "max err");
            std::printf("%s\n", std::string(86, '-').c_str());
        }
        for (size_t k = 0; k < st.size(); ++k) {
            CUDA_CHECK(cudaMemset(d_out, 0, n * sizeof(float)));
            st[k].run(N);
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
            double e = 0;
            for (size_t i = 0; i < n; ++i) e = std::max(e, static_cast<double>(std::fabs(got[i] - ref[i])));
            const bool ok = e < 1e-5;
            all_ok = all_ok && ok;
            const float ms = benchmark([&]() { st[k].run(N); });
            const double gbs = 8.0 * n / (ms * 1e-3) / 1e9;
            sweep[k].push_back(gbs);
            if (table) std::printf("%-44s %9.3f %9.1f %7.1f%% %10.2e %s\n", st[k].name, ms, gbs, 100.0 * gbs / peakGBs, e, ok ? "OK" : "!!");
            else if (!ok) std::printf("   N=%d %s FAILED (err %.2e)\n", N, st[k].name, e);
        }
    }

    std::printf("\n9. Size sweep (GB/s)\n%-44s %9s %9s %9s\n", "Strategy", "128^3", "256^3", "384^3");
    for (size_t k = 0; k < st.size(); ++k)
        std::printf("%-44s %9.1f %9.1f %9.1f\n", st[k].name, sweep[k][0], sweep[k][1], sweep[k][2]);
    std::printf("\n10. Roofline: 13 FLOP / 8 B = 1.6 FLOP/byte -> memory-bound; the target is ~80-90%% of %.0f GB/s.\n", peakGBs);

    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — 3D 7-POINT STENCIL
// ============================================================================
//
//  #  | Strategy                    | Tile            | Loads / output   | Computing threads | Use when
//  ---+-----------------------------+-----------------+------------------+-------------------+------------------------------
//  1  | CPU reference               | —               | —                | —                 | validation
//  2  | naive 8x8x8                 | —               | 7 (caches)       | 100%              | never (poor coalescing)
//  3  | naive 32x4x2                | —               | 7 (caches)       | 100%              | quick baseline
//  4  | 3D tile 8^3                 | 8x8x8 in smem   | 2.4              | 42%               | teaching only
//  5  | coarsening in z (3 planes)  | 32x32 x 3 planes| 1.14 + z reuse   | 88%               | PMPP reference design
//  6  | + register tiling           | 32x32 x 1 plane | 1.14             | 88%               | less smem, more occupancy
//  7  | 2.5D output tile, z chunks  | 32x8 + frame    | 1.33             | 100%              | general purpose
//  8  | + 2 rows per thread         | 32x16 + frame   | 1.20             | 100%              | DEFAULT
//  9  | size sweep                  | —               | —                | —                 | small N: need z chunks
//  10 | roofline                    | —               | —                | —                 | memory-bound: judge by GB/s
//
//  THE LESSONS:
//    1. Don't tile 3D in 3D: tile 2D (x, y) and MARCH through z (2.5D blocking).
//    2. The z neighbors of a point are the same thread's previous / next
//       values -> registers (register tiling); only the current plane is shared.
//    3. Block shape decides coalescing: 32 threads along x.
//    4. Output-tile mapping + edge threads loading the frame keeps every thread busy.
//    5. Chunk the z march so that small grids still produce enough blocks.
// ============================================================================
