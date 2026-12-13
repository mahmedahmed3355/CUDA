// ============================================================================
//  HIGH-ORDER 3D STENCIL (25-POINT, 8th-ORDER LAPLACIAN) — OPTIMIZATION STRATEGIES
// ============================================================================
//  The finite-difference Laplacian of order 2R along each axis ("star" stencil):
//      out = 3*c0*u + sum_{r=1..R} c_r * ( u[x-r] + u[x+r] + u[y-r] + u[y+r] + u[z-r] + u[z+r] )
//  R = 1:  7 points (2nd order)      c = {-2, 1}
//  R = 2: 13 points (4th order)      c = {-5/2, 4/3, -1/12}
//  R = 4: 25 points (8th order)      c = {-205/72, 8/5, -1/5, 8/315, -1/560}
//  Points closer than R to the domain boundary are copied (out = in).
//
//  Where it is used: seismic imaging (Reverse Time Migration, the biggest
//  GPU stencil workload in industry), acoustic / elastic wave propagation,
//  high-accuracy CFD. High order = fewer grid points for the same accuracy.
//
//  What is NEW vs the 7-point file:
//    1. A WIDE HALO (R = 4): a 32x8 tile with a 4-cell frame loads
//       (40*16)/(32*8) = 2.5 values per output -> tile size matters much more.
//    2. 2R z-neighbors per point: the z sliding window becomes a REGISTER
//       QUEUE of 2R+1 values per thread (Micikevicius, "3D Finite Difference
//       Computation on GPUs using CUDA", 2009).
//    3. More FLOPs per byte (~2(6R+1)/8): R = 4 -> ~6 FLOP/B, still mostly
//       memory-bound, but instruction count starts to matter.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo stencil3d_high_order_optimized.cu -o st3dho
//  Run:     ./st3dho
//
//  Strategy list:
//   BASIC
//     1. CPU reference
//     2. Naive (32x4x2 blocks, 6R+1 global loads, coefficients in constant memory)
//     3. Plane tiling: x/y neighbors from a shared 2D tile per z plane, z neighbors from L1/L2
//   ADVANCED
//     4. 2.5D register queue: march through z with a (2R+1)-deep queue in registers,
//        the current plane + R-wide frame in shared memory (Micikevicius)
//     5. + compile-time coefficients (immediates)
//     6. + 2 rows per thread: 32x16 tile -> frame overhead 2.5x -> 1.9x for R = 4
//   COMBINED
//     7. Radius sweep R = 1, 2, 4 (7 / 13 / 25 points): GB/s and GFLOPS
//     8. Halo-overhead table: loads per output for each tile shape and R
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

constexpr int RMAX = 4;
constexpr int TBX = 32, TBY = 8, ZC = 32;       // 2.5D tiles; TBY >= 2R

__host__ __device__ constexpr float coef(int R, int r)
{
    if (R == 1) return r == 0 ? -2.0f : 1.0f;
    if (R == 2) return r == 0 ? -2.5f : (r == 1 ? 4.0f / 3.0f : -1.0f / 12.0f);
    // R == 4
    return r == 0 ? -205.0f / 72.0f : r == 1 ? 8.0f / 5.0f : r == 2 ? -1.0f / 5.0f : r == 3 ? 8.0f / 315.0f : -1.0f / 560.0f;
}

__constant__ float c_coef[RMAX + 1];

__host__ __device__ __forceinline__ size_t idx3(int z, int y, int x, int N) { return (static_cast<size_t>(z) * N + y) * N + x; }
__device__ __forceinline__ float ld0(const float* __restrict__ u, int z, int y, int x, int N)
{
    return (x >= 0 && x < N && y >= 0 && y < N && z >= 0 && z < N) ? __ldg(&u[idx3(z, y, x, N)]) : 0.0f;
}
template <int R>
__host__ __device__ __forceinline__ bool inner(int z, int y, int x, int N)
{
    return x >= R && x < N - R && y >= R && y < N - R && z >= R && z < N - R;
}
template <int R, bool CE>
__device__ __forceinline__ float cf(int r) { return CE ? coef(R, r) : c_coef[r]; }


// ============================================================
// 2. NAIVE
// ============================================================
// Definition: thread per point, 6R+1 global loads, coefficients from constant memory.
// Idea: block 32 wide in x for coalescing; caches catch x/y reuse.
// What it does: z neighbors are planes apart -> each one is a separate cache line.
// Advantages: simple. Disadvantages: 25 load instructions per point at R = 4.

template <int R>
__global__ void __launch_bounds__(256)
ho_naive(const float* __restrict__ in, float* __restrict__ out, int N)
{
    const int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 4 + threadIdx.y, z = blockIdx.z * 2 + threadIdx.z;
    if (x >= N || y >= N || z >= N) return;
    const size_t i = idx3(z, y, x, N);
    if (!inner<R>(z, y, x, N)) { out[i] = in[i]; return; }
    const size_t P = static_cast<size_t>(N) * N;
    float acc = 3.0f * c_coef[0] * in[i];
    #pragma unroll
    for (int r = 1; r <= R; ++r)
        acc += c_coef[r] * (in[i - r] + in[i + r] + in[i - static_cast<size_t>(r) * N] + in[i + static_cast<size_t>(r) * N]
                            + in[i - r * P] + in[i + r * P]);
    out[i] = acc;
}


// ============================================================
// 3. PLANE TILING (2D shared tile per z, z neighbors from L1/L2)
// ============================================================
// Definition: one block = one 32x8 tile of one z plane, loaded with its
//   R-wide frame into shared memory; x/y neighbors from shared, the 2R z
//   neighbors straight from global (__ldg).
// Idea: tile the dimensions where neighbors are close in memory, leave the
//   far dimension (z) to the caches.
// What it does: strided frame load ((8+2R)(32+2R) values), sync, compute.
// Advantages: x/y reuse explicit. Disadvantages: z neighbors still 2R global
//   loads per point, each plane re-read 2R+1 times from L2/DRAM; big frame.

template <int R>
__global__ void __launch_bounds__(TBX * TBY)
ho_plane(const float* __restrict__ in, float* __restrict__ out, int N)
{
    constexpr int TW = TBX + 2 * R, TH = TBY + 2 * R;
    __shared__ float s[TH][TW];
    const int ox = blockIdx.x * TBX, oy = blockIdx.y * TBY, z = blockIdx.z;
    const int tid = threadIdx.y * TBX + threadIdx.x;
    for (int l = tid; l < TH * TW; l += TBX * TBY) { const int r = l / TW, c = l % TW; s[r][c] = ld0(in, z, oy - R + r, ox - R + c, N); }
    __syncthreads();
    const int x = ox + threadIdx.x, y = oy + threadIdx.y;
    const int sr = threadIdx.y + R, sc = threadIdx.x + R;
    const float c = s[sr][sc];
    if (!inner<R>(z, y, x, N)) { out[idx3(z, y, x, N)] = c; return; }
    float acc = 3.0f * c_coef[0] * c;
    #pragma unroll
    for (int r = 1; r <= R; ++r)
        acc += c_coef[r] * (s[sr][sc - r] + s[sr][sc + r] + s[sr - r][sc] + s[sr + r][sc]
                            + __ldg(&in[idx3(z - r, y, x, N)]) + __ldg(&in[idx3(z + r, y, x, N)]));
    out[idx3(z, y, x, N)] = acc;
}


// ============================================================
// 4 / 5 / 6. 2.5D REGISTER QUEUE (Micikevicius)
// ============================================================
// Definition: block 32x8 threads, each thread owns RYT rows (1 or 2) of a
//   32 x (8*RYT) tile and marches through ZC = 32 planes. For each of its
//   rows it keeps a REGISTER QUEUE q[0..2R] = u at z-R .. z+R (same x, y).
// Idea: moving to the next plane = shift the queue by one and load ONE new
//   value (z+R+1): all 2R z-neighbors come from registers, each input
//   value is loaded from DRAM once per tile column. Only the current plane
//   (needed by x/y neighbors of other threads) goes to shared memory, with
//   an R-wide frame loaded by the edge threads (tx < R, tx >= 32-R, ty < R,
//   ty >= 8-R).
// CE = true (5, 6): coefficients are compile-time immediates.
// RYT = 2 (6): 32x16 tile: frame (40*24)/(32*16) = 1.9 loads/output instead
//   of 2.5 for R = 4, and twice the independent work per thread.
// Advantages: the standard high-performance design for RTM-class stencils.
// Disadvantages: 2R+1 (x RYT) queue registers per thread; N % 32 == 0 here.

template <int R, int RYT, bool CE>
__global__ void __launch_bounds__(TBX * TBY)
ho_queue(const float* __restrict__ in, float* __restrict__ out, int N)
{
    static_assert(TBY >= 2 * R && TBX >= 2 * R, "edge threads must cover the frame");
    constexpr int TY = TBY * RYT;
    __shared__ float s[TY + 2 * R][TBX + 2 * R];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x = blockIdx.x * TBX + tx;
    const int ybase = blockIdx.y * TY;
    const int y0 = ybase + ty * RYT;
    const int z0 = blockIdx.z * ZC;

    float q[RYT][2 * R + 1];
    #pragma unroll
    for (int j = 0; j < RYT; ++j)
        #pragma unroll
        for (int k = 1; k <= 2 * R; ++k) q[j][k] = ld0(in, z0 - R + k - 1, y0 + j, x, N);

    for (int z = z0; z < z0 + ZC; ++z) {
        #pragma unroll
        for (int j = 0; j < RYT; ++j) {
            #pragma unroll
            for (int k = 0; k < 2 * R; ++k) q[j][k] = q[j][k + 1];            // shift: registers only
            q[j][2 * R] = ld0(in, z + R, y0 + j, x, N);                         // the ONE new load
        }
        __syncthreads();                                                        // previous plane consumed
        #pragma unroll
        for (int j = 0; j < RYT; ++j) {
            const int r = ty * RYT + j + R;
            s[r][tx + R] = q[j][R];
            if (tx < R)        s[r][tx]          = ld0(in, z, y0 + j, x - R, N);
            if (tx >= TBX - R) s[r][tx + 2 * R]  = ld0(in, z, y0 + j, x + R, N);
        }
        if (ty < R)        s[ty][tx + R]                   = ld0(in, z, ybase - R + ty, x, N);
        if (ty >= TBY - R) s[TY + R + ty - (TBY - R)][tx + R] = ld0(in, z, ybase + TY + ty - (TBY - R), x, N);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < RYT; ++j) {
            const int y = y0 + j, sr = ty * RYT + j + R, sc = tx + R;
            float v = q[j][R];
            if (inner<R>(z, y, x, N)) {
                float acc = 3.0f * cf<R, CE>(0) * q[j][R];
                #pragma unroll
                for (int rr = 1; rr <= R; ++rr)
                    acc += cf<R, CE>(rr) * (s[sr][sc - rr] + s[sr][sc + rr] + s[sr - rr][sc] + s[sr + rr][sc] + q[j][R - rr] + q[j][R + rr]);
                v = acc;
            }
            out[idx3(z, y, x, N)] = v;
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

struct Strategy { const char* name; std::function<void()> run; };
struct Res { double gbs, gflops; };

template <int R>
static bool run_radius(int N, const float* d_in, float* d_out, const std::vector<float>& h_in, double peakGBs,
                       bool table, std::vector<Res>& res)
{
    const size_t n = static_cast<size_t>(N) * N * N;
    float c[RMAX + 1] = {0};
    for (int r = 0; r <= R; ++r) c[r] = coef(R, r);
    CUDA_CHECK(cudaMemcpyToSymbol(c_coef, c, sizeof(c)));

    std::vector<float> ref(n);                                    // 1. CPU reference
    const size_t P = static_cast<size_t>(N) * N;
    for (int z = 0; z < N; ++z)
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                const size_t i = idx3(z, y, x, N);
                if (!inner<R>(z, y, x, N)) { ref[i] = h_in[i]; continue; }
                float acc = 3.0f * c[0] * h_in[i];
                for (int r = 1; r <= R; ++r)
                    acc += c[r] * (h_in[i - r] + h_in[i + r] + h_in[i - static_cast<size_t>(r) * N] + h_in[i + static_cast<size_t>(r) * N]
                                   + h_in[i - r * P] + h_in[i + r * P]);
                ref[i] = acc;
            }

    const std::vector<Strategy> st = {
        {"2. Naive (constant coefficients)",       [&]() { ho_naive<R><<<dim3(N / 32, N / 4, N / 2), dim3(32, 4, 2)>>>(d_in, d_out, N); }},
        {"3. Plane tiling, z from L1/L2",          [&]() { ho_plane<R><<<dim3(N / TBX, N / TBY, N), dim3(TBX, TBY)>>>(d_in, d_out, N); }},
        {"4. 2.5D register queue",                 [&]() { ho_queue<R, 1, false><<<dim3(N / TBX, N / TBY, N / ZC), dim3(TBX, TBY)>>>(d_in, d_out, N); }},
        {"5. + compile-time coefficients",         [&]() { ho_queue<R, 1, true><<<dim3(N / TBX, N / TBY, N / ZC), dim3(TBX, TBY)>>>(d_in, d_out, N); }},
        {"6. + 2 rows per thread (32x16 tile)",    [&]() { ho_queue<R, 2, true><<<dim3(N / TBX, N / (TBY * 2), N / ZC), dim3(TBX, TBY)>>>(d_in, d_out, N); }},
    };

    std::vector<float> got(n);
    bool all_ok = true;
    const double flops_pt = 2.0 * (6 * R + 1);
    if (table) {
        std::printf("R = %d (%d-point star), N = %d\n%-42s %9s %9s %8s %9s %10s\n", R, 6 * R + 1, N, "Strategy", "ms", "GB/s", "% peak", "GFLOPS", "max err");
        std::printf("%s\n", std::string(94, '-').c_str());
    }
    res.clear();
    for (const Strategy& x : st) {
        CUDA_CHECK(cudaMemset(d_out, 0, n * sizeof(float)));
        x.run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
        double e = 0;
        for (size_t i = 0; i < n; ++i) e = std::max(e, static_cast<double>(std::fabs(got[i] - ref[i])));
        const bool ok = e < 1e-4;
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        const Res r{8.0 * n / (ms * 1e-3) / 1e9, flops_pt * n / (ms * 1e-3) / 1e9};
        res.push_back(r);
        if (table) std::printf("%-42s %9.3f %9.1f %7.1f%% %9.0f %10.2e %s\n", x.name, ms, r.gbs, 100.0 * r.gbs / peakGBs, r.gflops, e, ok ? "OK" : "!!");
        else if (!ok) std::printf("   R=%d %s FAILED (err %.2e)\n", R, x.name, e);
    }
    return all_ok;
}

int main()
{
    const int N = 384;
    const size_t n = static_cast<size_t>(N) * N * N;

    int dev = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;
    std::printf("GPU: %s, ~%.0f GB/s. GB/s counts 8 bytes per point.\n\n", prop.name, peakGBs);

    std::vector<float> h_in(n);
    uint32_t s = 21u;
    for (auto& v : h_in) { s = s * 1664525u + 1013904223u; v = (s >> 8) * (1.0f / 16777216.0f); }
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    bool ok = true;
    std::vector<Res> r1, r2, r4;
    ok &= run_radius<4>(N, d_in, d_out, h_in, peakGBs, true, r4);
    ok &= run_radius<1>(N, d_in, d_out, h_in, peakGBs, false, r1);
    ok &= run_radius<2>(N, d_in, d_out, h_in, peakGBs, false, r2);

    const char* names[] = {"2. naive", "3. plane tiling", "4. register queue", "5. + constexpr coef", "6. + 2 rows/thread"};
    std::printf("\n7. Radius sweep: GB/s (GFLOPS)\n%-22s %18s %18s %18s\n", "Strategy", "R=1 (7-pt)", "R=2 (13-pt)", "R=4 (25-pt)");
    for (size_t i = 0; i < r4.size(); ++i)
        std::printf("%-22s %9.0f (%6.0f) %9.0f (%6.0f) %9.0f (%6.0f)\n", names[i], r1[i].gbs, r1[i].gflops, r2[i].gbs, r2[i].gflops, r4[i].gbs, r4[i].gflops);

    std::printf("\n8. Halo overhead: shared loads per output = (tile_x + 2R)(tile_y + 2R) / (tile_x * tile_y)\n");
    std::printf("   %-10s %8s %8s %8s\n", "tile", "R=1", "R=2", "R=4");
    const int shapes[3][2] = {{32, 8}, {32, 16}, {32, 32}};
    for (auto& sh : shapes) {
        std::printf("   %2dx%-7d", sh[0], sh[1]);
        for (int R : {1, 2, 4}) std::printf(" %8.2f", (sh[0] + 2.0 * R) * (sh[1] + 2.0 * R) / (sh[0] * sh[1]));
        std::printf("\n");
    }

    std::printf("\n%s\n", ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out));
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — HIGH-ORDER 3D STENCIL
// ============================================================================
//
//  #  | Strategy                  | x/y neighbors   | z neighbors          | Coefficients | Use when
//  ---+---------------------------+-----------------+----------------------+--------------+-----------------------------
//  1  | CPU reference             | —               | —                    | —            | validation
//  2  | naive                     | L1/L2           | L1/L2 (2R planes)    | constant     | baseline
//  3  | plane tiling              | shared (frame R)| L1/L2 (2R planes)    | constant     | low order only
//  4  | 2.5D register queue       | shared (frame R)| REGISTER QUEUE       | constant     | high order
//  5  | + constexpr coefficients  | shared          | register queue       | immediates   | fixed schemes
//  6  | + 2 rows per thread       | shared, 32x16   | 2 register queues    | immediates   | DEFAULT for R = 4
//  7  | radius sweep              | —               | —                    | —            | cost of order
//  8  | halo-overhead table       | —               | —                    | —            | choose the tile shape
//
//  THE LESSONS:
//    1. Wide halos punish small tiles: loads/output = (Tx+2R)(Ty+2R)/(TxTy);
//       grow the tile (coarsening) as the order grows.
//    2. The z direction costs nothing with a register queue: shift + 1 load per plane.
//    3. More FLOPs per byte at high order -> instruction count (immediates,
//       unrolling) starts to show in the results.
// ============================================================================
