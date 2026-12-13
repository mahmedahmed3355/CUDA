// ============================================================================
//  RED-BLACK GAUSS-SEIDEL (POISSON SOLVER) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Solve  -Laplace(u) = f  on an N x N grid, u = 0 on the border, f = 1:
//      u[y][x] <- (u[y-1][x] + u[y+1][x] + u[y][x-1] + u[y][x+1] + h^2 f) / 4
//
//  Jacobi applies this OUT-OF-PLACE (every point uses old neighbors).
//  Gauss-Seidel applies it IN-PLACE in order, so each update already uses the
//  new values of earlier points: ~2x faster convergence, but a sequential
//  dependency chain — impossible to parallelize as written.
//
//  RED-BLACK ORDERING: color the grid like a chessboard. A red point's 4
//  neighbors are all black and vice versa. So: update ALL red points in
//  parallel (they read only black values), then ALL black points (reading the
//  new red values). Same convergence rate as Gauss-Seidel, fully parallel,
//  and deterministic (no race: within a color nobody reads what others write).
//  SOR (over-relaxation): u <- (1-w) u + w * GS-update, with the optimal
//  w = 2 / (1 + sin(pi h)), converges ~N times faster than Jacobi.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo red_black_gauss_seidel_optimized.cu -o rbgs
//  Run:     ./rbgs
//
//  Strategy list:
//   BASIC
//     1. CPU references (Jacobi, red-black GS, red-black SOR)
//     2. Jacobi on the GPU (out-of-place, ping-pong) — the baseline method
//     3. Red-black GS, naive: one kernel per color over ALL cells (half the threads exit)
//   ADVANCED
//     4. Red-black GS, compact: one thread per cell OF THE COLOR (index remapping)
//     5. Red-black GS, SPLIT LAYOUT: red and black cells in two separate arrays
//        (contiguous, coalesced, every loaded byte is useful)
//     6. Red-black SOR (optimal w) on the split layout: same cost per iteration, far fewer iterations
//     7. Persistent cooperative kernel: both colors x all iterations in one launch (grid.sync)
//   COMBINED
//     8. Convergence table: residual after K iterations (Jacobi vs GS vs SOR)
//     9. Time per iteration and Gupdates/s
// ============================================================================

#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include <algorithm>
#include <cmath>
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

constexpr int BX = 32, BY = 8;

__host__ __device__ __forceinline__ float relax(float u, float n, float s, float w, float e, float h2f, float omega)
{
    const float gs = 0.25f * (n + s + w + e + h2f);
    return u + omega * (gs - u);                                  // = (1-omega) u + omega gs
}
__host__ __device__ __forceinline__ bool interior(int y, int x, int N) { return x > 0 && x < N - 1 && y > 0 && y < N - 1; }


// ============================================================
// 2. JACOBI (out-of-place)
// ============================================================
// Definition: u_new = average of the OLD neighbors (+ h^2 f / 4); ping-pong buffers.
// Idea: no dependencies within an iteration -> trivially parallel.
// What it does: one launch per iteration.
// Advantages: simplest parallel solver. Disadvantages: slowest convergence
//   (information travels one cell per iteration); 2x memory.

__global__ void jacobi(const float* __restrict__ in, float* __restrict__ out, int N, float h2f)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= N || y >= N) return;
    const size_t i = static_cast<size_t>(y) * N + x;
    out[i] = interior(y, x, N) ? relax(in[i], in[i - N], in[i + N], in[i - 1], in[i + 1], h2f, 1.0f) : in[i];
}


// ============================================================
// 3. RED-BLACK GS, NAIVE (thread per cell, half exit)
// ============================================================
// Definition: launch over the whole grid for each color; threads of the
//   other color return immediately.
// Idea: the color rule ((x + y) & 1 == color) makes in-place updates race-free.
// What it does: 2 launches per iteration, in place.
// Advantages: Gauss-Seidel convergence with a one-line change from Jacobi.
// Disadvantages: half the threads do nothing; every warp loads full rows
//   but uses every other element (50% of the bandwidth wasted on the write
//   side, divergence in every warp).

__global__ void rb_naive(float* __restrict__ u, int N, int color, float h2f, float omega)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= N || y >= N || ((x + y) & 1) != color || !interior(y, x, N)) return;
    const size_t i = static_cast<size_t>(y) * N + x;
    u[i] = relax(u[i], u[i - N], u[i + N], u[i - 1], u[i + 1], h2f, omega);
}


// ============================================================
// 4. RED-BLACK GS, COMPACT INDEXING
// ============================================================
// Definition: launch N x N/2 threads per color; thread (xx, y) updates
//   x = 2*xx + ((y + color) & 1) — always a cell of the right color.
// Idea: no idle threads, no divergence.
// What it does: same math, half the threads of strategy 3.
// Advantages: all threads busy. Disadvantages: memory accesses are still
//   stride-2 (a warp touches 64 consecutive floats to update 32): the
//   bandwidth waste of the interleaved layout remains.

__global__ void rb_compact(float* __restrict__ u, int N, int color, float h2f, float omega)
{
    const int xx = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    const int x = 2 * xx + ((y + color) & 1);
    if (x >= N || y >= N || !interior(y, x, N)) return;
    const size_t i = static_cast<size_t>(y) * N + x;
    u[i] = relax(u[i], u[i - N], u[i + N], u[i - 1], u[i + 1], h2f, omega);
}


// ============================================================
// 5 / 6. SPLIT LAYOUT (red and black in separate arrays)
// ============================================================
// Definition: R[y][k] = u[y][2k + (y & 1)] (red), B[y][k] = u[y][2k + 1 - (y & 1)]
//   (black); each array is N x N/2 and CONTIGUOUS.
// Idea: a color update reads and writes ONLY its own array plus the other
//   color's array, both densely: every loaded byte is used, accesses are
//   unit-stride. For the cell (y, k) of color c with x = 2k + sh (sh = x & 1):
//       north / south = other[y -/+ 1][k]
//       west / east   = other[y][k - 1 + sh] / other[y][k + sh]
// What it does: thread per own-color cell, coalesced.
// OMEGA (6): SOR with the optimal factor — the cost per iteration is
//   unchanged, the number of iterations drops dramatically.
// Advantages: the fastest per-iteration kernel; the layout trick is used in
//   production multigrid smoothers.
// Disadvantages: the rest of the code must use (or convert to) the split layout.

__global__ void rb_split(float* __restrict__ own, const float* __restrict__ other, int N, int color, float h2f, float omega)
{
    const int H = N / 2;
    const int k = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= H || y >= N) return;
    const int sh = color == 0 ? (y & 1) : 1 - (y & 1);
    const int x = 2 * k + sh;
    if (!interior(y, x, N)) return;
    const size_t i = static_cast<size_t>(y) * H + k;
    own[i] = relax(own[i], other[i - H], other[i + H], other[i - 1 + sh], other[i + sh], h2f, omega);
}


// ============================================================
// 7. PERSISTENT COOPERATIVE KERNEL (split layout, SOR)
// ============================================================
// Definition: one launch; each block loops (grid-stride) over its share of
//   cells; grid.sync() between the red and the black half-sweeps.
// Idea: 2K launches -> 1 launch + 2K grid barriers; the per-iteration work
//   is tiny for small grids, so launch overhead is a large fraction.
// Advantages: no launch gaps. Disadvantages: cooperative launch required;
//   grid.sync() costs microseconds (comparable to a small sweep).

__global__ void rb_persistent(float* R, float* B, int N, int iters, float h2f, float omega)
{
    cg::grid_group grid = cg::this_grid();
    const int H = N / 2;
    const size_t total = static_cast<size_t>(N) * H;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (int it = 0; it < iters; ++it) {
        #pragma unroll 1
        for (int color = 0; color < 2; ++color) {
            float* own = color == 0 ? R : B;
            const float* other = color == 0 ? B : R;
            for (size_t q = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; q < total; q += stride) {
                const int y = static_cast<int>(q / H), k = static_cast<int>(q % H);
                const int sh = color == 0 ? (y & 1) : 1 - (y & 1);
                const int x = 2 * k + sh;
                if (!interior(y, x, N)) continue;
                own[q] = relax(own[q], other[q - H], other[q + H], other[q - 1 + sh], other[q + sh], h2f, omega);
            }
            grid.sync();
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

static void cpu_rb(std::vector<float>& u, int N, int K, float h2f, float omega)
{
    for (int it = 0; it < K; ++it)
        for (int color = 0; color < 2; ++color)
            for (int y = 1; y < N - 1; ++y)
                for (int x = 1 + ((y + 1 + color) & 1); x < N - 1; x += 2) {   // (x + y) & 1 == color
                    const size_t i = static_cast<size_t>(y) * N + x;
                    u[i] = relax(u[i], u[i - N], u[i + N], u[i - 1], u[i + 1], h2f, omega);
                }
}

static double residual(const std::vector<float>& u, int N, float h2f)
{
    // || h^2 f + (n + s + w + e - 4u) ||_2   (scaled discrete residual)
    double s = 0;
    for (int y = 1; y < N - 1; ++y)
        for (int x = 1; x < N - 1; ++x) {
            const size_t i = static_cast<size_t>(y) * N + x;
            const double r = h2f + (u[i - N] + u[i + N] + u[i - 1] + u[i + 1] - 4.0 * u[i]);
            s += r * r;
        }
    return std::sqrt(s);
}

int main()
{
    const int N = 1024;                                           // even, N/2 % 32 == 0
    const int K = 200;                                            // iterations (each = red + black sweep)
    const size_t n = static_cast<size_t>(N) * N;
    const float h = 1.0f / (N - 1), h2f = h * h * 1.0f;           // f = 1
    const float w_opt = 2.0f / (1.0f + std::sin(3.14159265f * h));

    int dev = 0, numSMs = 0, coop = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
    std::printf("GPU: %s. Grid %d x %d, K = %d iterations, optimal SOR w = %.4f\n\n", prop.name, N, N, K, w_opt);

    // ---------------- 1. CPU references ----------------
    std::vector<float> refJ(n, 0.0f), tmp(n, 0.0f), refGS(n, 0.0f), refSOR(n, 0.0f);
    for (int it = 0; it < K; ++it) {
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                const size_t i = static_cast<size_t>(y) * N + x;
                tmp[i] = interior(y, x, N) ? relax(refJ[i], refJ[i - N], refJ[i + N], refJ[i - 1], refJ[i + 1], h2f, 1.0f) : refJ[i];
            }
        std::swap(refJ, tmp);
    }
    cpu_rb(refGS, N, K, h2f, 1.0f);
    cpu_rb(refSOR, N, K, h2f, w_opt);

    float *d_u, *d_v, *d_R, *d_B;
    CUDA_CHECK(cudaMalloc(&d_u, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_R, n / 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, n / 2 * sizeof(float)));

    auto merge = [&](const std::vector<float>& R, const std::vector<float>& B) {
        std::vector<float> u(n);
        const int H = N / 2;
        for (int y = 0; y < N; ++y)
            for (int k = 0; k < H; ++k) {
                u[static_cast<size_t>(y) * N + 2 * k + (y & 1)] = R[static_cast<size_t>(y) * H + k];
                u[static_cast<size_t>(y) * N + 2 * k + 1 - (y & 1)] = B[static_cast<size_t>(y) * H + k];
            }
        return u;
    };

    const dim3 b2(BX, BY), gFull(N / BX, N / BY), gHalf(N / 2 / BX, N / BY);
    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, rb_persistent, 256, 0));
    const int gP = std::max(1, perSM * numSMs);

    enum Layout { FULL, PINGPONG, SPLIT };
    struct Strategy { const char* name; Layout layout; const std::vector<float>* ref; int launches; bool coop; std::function<void()> run; };
    const std::vector<Strategy> st = {
        {"2. Jacobi (ping-pong)",                  PINGPONG, &refJ,   K,     false, [&]() { for (int it = 0; it < K; ++it) jacobi<<<gFull, b2>>>((it & 1) ? d_v : d_u, (it & 1) ? d_u : d_v, N, h2f); }},
        {"3. Red-black GS, naive (half idle)",     FULL,     &refGS,  2 * K, false, [&]() { for (int it = 0; it < K; ++it) for (int c = 0; c < 2; ++c) rb_naive<<<gFull, b2>>>(d_u, N, c, h2f, 1.0f); }},
        {"4. Red-black GS, compact indexing",      FULL,     &refGS,  2 * K, false, [&]() { for (int it = 0; it < K; ++it) for (int c = 0; c < 2; ++c) rb_compact<<<gHalf, b2>>>(d_u, N, c, h2f, 1.0f); }},
        {"5. Red-black GS, split layout",          SPLIT,    &refGS,  2 * K, false, [&]() { for (int it = 0; it < K; ++it) { rb_split<<<gHalf, b2>>>(d_R, d_B, N, 0, h2f, 1.0f); rb_split<<<gHalf, b2>>>(d_B, d_R, N, 1, h2f, 1.0f); } }},
        {"6. Red-black SOR, split layout",         SPLIT,    &refSOR, 2 * K, false, [&]() { for (int it = 0; it < K; ++it) { rb_split<<<gHalf, b2>>>(d_R, d_B, N, 0, h2f, w_opt); rb_split<<<gHalf, b2>>>(d_B, d_R, N, 1, h2f, w_opt); } }},
        {"7. SOR, persistent (grid.sync)",         SPLIT,    &refSOR, 1,     true,  [&]() {
            int n_ = N, k_ = K; float h_ = h2f, w_ = w_opt;
            void* args[] = {&d_R, &d_B, &n_, &k_, &h_, &w_};
            CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(rb_persistent), dim3(gP), dim3(256), args, 0, 0)); }},
    };

    bool all_ok = true;
    std::vector<float> got(n), gR(n / 2), gB(n / 2);
    const double res0 = residual(std::vector<float>(n, 0.0f), N, h2f);
    std::printf("%-40s %9s %10s %12s %12s %12s %10s\n", "Strategy", "launches", "ms total", "us / iter", "Gupdates/s", "residual", "max err");
    std::printf("%s\n", std::string(112, '-').c_str());
    for (const Strategy& x : st) {
        if (x.coop && !coop) { std::printf("%-40s   (cooperative launch not supported)\n", x.name); continue; }
        auto reset = [&]() {
            if (x.layout == SPLIT) { CUDA_CHECK(cudaMemset(d_R, 0, n / 2 * sizeof(float))); CUDA_CHECK(cudaMemset(d_B, 0, n / 2 * sizeof(float))); }
            else { CUDA_CHECK(cudaMemset(d_u, 0, n * sizeof(float))); CUDA_CHECK(cudaMemset(d_v, 0, n * sizeof(float))); }
        };
        reset();
        x.run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        if (x.layout == SPLIT) {
            CUDA_CHECK(cudaMemcpy(gR.data(), d_R, n / 2 * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(gB.data(), d_B, n / 2 * sizeof(float), cudaMemcpyDeviceToHost));
            got = merge(gR, gB);
        } else {
            CUDA_CHECK(cudaMemcpy(got.data(), d_u, n * sizeof(float), cudaMemcpyDeviceToHost));   // K even: Jacobi ends in d_u
        }
        double e = 0, mx = 0;
        for (size_t i = 0; i < n; ++i) { e = std::max(e, static_cast<double>(std::fabs(got[i] - (*x.ref)[i]))); mx = std::max(mx, static_cast<double>(std::fabs((*x.ref)[i]))); }
        const bool ok = e <= 1e-4 * std::max(mx, 1e-12);
        all_ok = all_ok && ok;
        const double res = residual(got, N, h2f);
        const float ms = benchmark([&]() { reset(); x.run(); });
        std::printf("%-40s %9d %10.3f %12.2f %12.2f %12.3e %10.2e %s\n", x.name, x.launches, ms, ms * 1e3 / K,
                    static_cast<double>(n) * K / (ms * 1e-3) / 1e9, res / res0, e, ok ? "OK" : "!!");
    }
    std::printf("\n8. 'residual' = ||r_K|| / ||r_0||: Jacobi >> Gauss-Seidel (~ Jacobi^2) >> SOR for the same K.\n"
                "9. Per-iteration cost: split layout < compact < naive; the persistent kernel removes 2K launches.\n");

    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUDA_CHECK(cudaFree(d_u)); CUDA_CHECK(cudaFree(d_v)); CUDA_CHECK(cudaFree(d_R)); CUDA_CHECK(cudaFree(d_B));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — RED-BLACK GAUSS-SEIDEL
// ============================================================================
//
//  #  | Strategy                  | Method  | Threads busy | Memory access          | Launches / iter | Use when
//  ---+---------------------------+---------+--------------+------------------------+-----------------+----------------------------
//  1  | CPU references            | all     | —            | —                      | —               | validation
//  2  | Jacobi                    | Jacobi  | 100%         | dense, 2 buffers       | 1               | baseline (slow convergence)
//  3  | RB-GS naive               | GS      | 50%          | interleaved, divergent | 2               | quick port
//  4  | RB-GS compact             | GS      | 100%         | stride-2               | 2               | no layout change allowed
//  5  | RB-GS split layout        | GS      | 100%         | dense, unit stride     | 2               | best per-iteration cost
//  6  | RB-SOR split layout       | SOR     | 100%         | dense, unit stride     | 2               | DEFAULT smoother / solver
//  7  | SOR persistent            | SOR     | 100%         | dense                  | 1 / K           | small grids, many iterations
//  8  | convergence table         | —       | —            | —                      | —               | the algorithm matters most
//  9  | time per iteration        | —       | —            | —                      | —               | the implementation second
//
//  THE LESSONS:
//    1. An in-place update with dependencies becomes parallel by COLORING:
//       no point of a color depends on another point of the same color.
//    2. Map threads to the work (compact indexing), then map the DATA to the
//       work (split layout): dense, coalesced, no wasted bytes.
//    3. The best optimization here is mathematical (SOR): same cost per
//       iteration, orders of magnitude fewer iterations. (Next level:
//       multigrid, with red-black GS as the smoother.)
// ============================================================================
