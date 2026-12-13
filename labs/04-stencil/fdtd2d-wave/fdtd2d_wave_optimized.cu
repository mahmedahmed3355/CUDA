// ============================================================================
//  WAVE PROPAGATION: 2D FDTD (YEE SCHEME, TMz) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Maxwell's equations on a staggered (Yee) grid, three coupled fields:
//      Hx[y][x] -= ch * (Ez[y+1][x] - Ez[y][x])                 (y < N-1)
//      Hy[y][x] += ch * (Ez[y][x+1] - Ez[y][x])                 (x < N-1)
//      Ez[y][x] += ce * ((Hy[y][x] - Hy[y][x-1]) - (Hx[y][x] - Hx[y-1][x]))   (interior)
//      Ez[src]  += sin(w t)                                     (point source)
//  Ez = 0 on the border (perfect conductor). Each time step = H update, then
//  E update (E needs the NEW H). The same structure appears in acoustic /
//  elastic wave solvers (pressure + velocities) used in seismic imaging.
//
//  What is NEW:
//    1. SEVERAL FIELDS coupled by stencils, updated in two dependent phases.
//    2. LAYOUT: Array of Structures (one struct per cell) vs Structure of
//       Arrays (one array per field). A stencil reads ONE field at the
//       neighbors -> AoS wastes bandwidth on the fields it does not need.
//    3. KERNEL FUSION across the two phases: compute H on the tile plus a
//       1-cell halo in shared memory, then E from it, in ONE kernel:
//       36 B/cell/step (two kernels) -> 24 B/cell/step. The price: the H
//       values of the halo are computed twice (by both neighboring blocks)
//       and ping-pong buffers are needed for ALL fields (no in-place update).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo fdtd2d_wave_optimized.cu -o fdtd
//  Run:     ./fdtd
//
//  Strategy list:
//   BASIC
//     1. CPU reference (T steps)
//     2. Two kernels per step (H, then E), SoA, in place, naive global loads
//     3. Same with an AoS layout (struct {Ez, Hx, Hy, pad} per cell)
//     4. Two kernels per step, SoA, shared-memory tiles
//   ADVANCED
//     5. FUSED H+E kernel per step (halo H recomputed, ping-pong buffers)
//     6. Persistent cooperative kernel: fused step + grid.sync(), ONE launch for T steps
//   COMBINED
//     7. Traffic table: bytes / cell / step for each strategy vs measured
//     8. Mcells/s and % of the bandwidth limit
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

constexpr float CH = 0.5f, CE = 0.5f, OMEGA = 0.1f;
constexpr int BX = 32, BY = 8;

struct Cell { float ez, hx, hy, pad; };                          // AoS (16 B, aligned)

__host__ __device__ __forceinline__ float source(int t) { return sinf(OMEGA * static_cast<float>(t)); }
__device__ __forceinline__ float ld0(const float* __restrict__ p, int y, int x, int N)
{
    return (x >= 0 && x < N && y >= 0 && y < N) ? p[static_cast<size_t>(y) * N + x] : 0.0f;
}


// ============================================================
// 2. TWO KERNELS PER STEP, SoA, NAIVE (in place)
// ============================================================
// Definition: kernel H updates Hx, Hy from Ez; kernel E updates Ez from the new H.
// Idea: the dependency (E needs the new H everywhere) is enforced by the
//   kernel boundary; in-place updates are safe because each kernel reads
//   only the OTHER field's neighbors.
// What it does: H: reads Ez (3 values, caches), Hx, Hy; writes Hx, Hy.
//   E: reads Hx (2), Hy (2), Ez; writes Ez.
// Traffic: H 3 reads + 2 writes, E 3 reads + 1 write = ~36 B/cell/step (with perfect caching).
// Advantages: clear and correct. Disadvantages: 2 launches per step; Ez and H read twice per step.

__global__ void h_soa(const float* __restrict__ ez, float* __restrict__ hx, float* __restrict__ hy, int N)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= N || y >= N) return;
    const size_t i = static_cast<size_t>(y) * N + x;
    const float e = ez[i];
    if (y < N - 1) hx[i] -= CH * (ez[i + N] - e);
    if (x < N - 1) hy[i] += CH * (ez[i + 1] - e);
}

__global__ void e_soa(float* __restrict__ ez, const float* __restrict__ hx, const float* __restrict__ hy, int N, int t)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x <= 0 || x >= N - 1 || y <= 0 || y >= N - 1) return;
    const size_t i = static_cast<size_t>(y) * N + x;
    float e = ez[i] + CE * ((hy[i] - hy[i - 1]) - (hx[i] - hx[i - N]));
    if (y == N / 2 && x == N / 2) e += source(t);
    ez[i] = e;
}


// ============================================================
// 3. TWO KERNELS PER STEP, AoS
// ============================================================
// Definition: one 16-byte struct per cell: {Ez, Hx, Hy, pad}.
// Idea: "all data of a cell together" — natural for object-oriented code.
// What it does: identical math, but reading the Ez of a neighbor fetches a
//   word from a 16-byte struct: a warp's 32 neighbor reads span 512 bytes
//   instead of 128 -> 4x the memory sectors for single-field accesses.
// Advantages: one pointer, easy bookkeeping; good when a kernel uses ALL
//   fields of the SAME cell. Disadvantages: stencils read ONE field at MANY
//   cells -> wasted bandwidth.

__global__ void h_aos(Cell* __restrict__ c, int N)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= N || y >= N) return;
    const size_t i = static_cast<size_t>(y) * N + x;
    const float e = c[i].ez;
    if (y < N - 1) c[i].hx -= CH * (c[i + N].ez - e);
    if (x < N - 1) c[i].hy += CH * (c[i + 1].ez - e);
}

__global__ void e_aos(Cell* __restrict__ c, int N, int t)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x <= 0 || x >= N - 1 || y <= 0 || y >= N - 1) return;
    const size_t i = static_cast<size_t>(y) * N + x;
    float e = c[i].ez + CE * ((c[i].hy - c[i - 1].hy) - (c[i].hx - c[i - N].hx));
    if (y == N / 2 && x == N / 2) e += source(t);
    c[i].ez = e;
}


// ============================================================
// 4. TWO KERNELS PER STEP, SoA, SHARED TILES
// ============================================================
// Definition: H kernel: Ez tile (8+1) x (32+1) (needs +1 row below, +1 col right);
//   E kernel: Hx tile (8+1) x 32 (needs -1 row), Hy tile 8 x (32+1) (needs -1 col).
// Idea: the halo is ONE-SIDED (staggered grid): each field needs neighbors
//   in one direction only.
// What it does: tile loads, sync, update from shared memory.
// Advantages: explicit reuse. Disadvantages: still 2 launches and ~36 B/cell/step.

__global__ void __launch_bounds__(BX * BY)
h_tiled(const float* __restrict__ ez, float* __restrict__ hx, float* __restrict__ hy, int N)
{
    __shared__ float sE[BY + 1][BX + 1];
    const int ox = blockIdx.x * BX, oy = blockIdx.y * BY;
    const int tid = threadIdx.y * BX + threadIdx.x;
    for (int l = tid; l < (BY + 1) * (BX + 1); l += BX * BY) { const int r = l / (BX + 1), c = l % (BX + 1); sE[r][c] = ld0(ez, oy + r, ox + c, N); }
    __syncthreads();
    const int x = ox + threadIdx.x, y = oy + threadIdx.y;
    if (x >= N || y >= N) return;
    const size_t i = static_cast<size_t>(y) * N + x;
    const float e = sE[threadIdx.y][threadIdx.x];
    if (y < N - 1) hx[i] -= CH * (sE[threadIdx.y + 1][threadIdx.x] - e);
    if (x < N - 1) hy[i] += CH * (sE[threadIdx.y][threadIdx.x + 1] - e);
}

__global__ void __launch_bounds__(BX * BY)
e_tiled(float* __restrict__ ez, const float* __restrict__ hx, const float* __restrict__ hy, int N, int t)
{
    __shared__ float sHx[BY + 1][BX];                             // rows oy-1 .. oy+7
    __shared__ float sHy[BY][BX + 1];                             // cols ox-1 .. ox+31
    const int ox = blockIdx.x * BX, oy = blockIdx.y * BY;
    const int tid = threadIdx.y * BX + threadIdx.x;
    for (int l = tid; l < (BY + 1) * BX; l += BX * BY) { const int r = l / BX, c = l % BX; sHx[r][c] = ld0(hx, oy - 1 + r, ox + c, N); }
    for (int l = tid; l < BY * (BX + 1); l += BX * BY) { const int r = l / (BX + 1), c = l % (BX + 1); sHy[r][c] = ld0(hy, oy + r, ox - 1 + c, N); }
    __syncthreads();
    const int x = ox + threadIdx.x, y = oy + threadIdx.y;
    if (x <= 0 || x >= N - 1 || y <= 0 || y >= N - 1) return;
    const size_t i = static_cast<size_t>(y) * N + x;
    const int tx = threadIdx.x, ty = threadIdx.y;
    float e = ez[i] + CE * ((sHy[ty][tx + 1] - sHy[ty][tx]) - (sHx[ty + 1][tx] - sHx[ty][tx]));
    if (y == N / 2 && x == N / 2) e += source(t);
    ez[i] = e;
}


// ============================================================
// 5 / 6. FUSED H + E STEP (one kernel per step, or persistent)
// ============================================================
// Definition: one block per 32x8 tile does the WHOLE time step:
//   (1) load old Ez on the tile + 1-cell frame (rows oy-1..oy+8, cols ox-1..ox+32)
//       and old Hx, Hy on the tile + the left column and top row;
//   (2) update H in shared memory for the tile AND that halo (the halo H
//       values belong to neighbor blocks: they are recomputed here);
//   (3) update Ez for the tile from the new H in shared memory;
//   (4) write new Ez, Hx, Hy of the tile to the OTHER buffers.
// Idea: H never goes through DRAM between the phases: per step each field
//   is read once and written once: 24 B/cell/step instead of ~36.
// Why ping-pong for ALL fields: a neighbor block recomputes my H halo from
//   the OLD H and OLD Ez; if I overwrote them in place it would read new values.
// PERSISTENT (6): the same tile step inside a grid-stride loop, grid.sync()
//   between steps, one launch for all T steps.
// Advantages: 1/3 less traffic, half the launches (or one launch).
// Disadvantages: redundant H work on the halo ((9*33)/(8*32) = 1.16x);
//   2x the memory (ping-pong); more shared memory.

__device__ __forceinline__ void fused_tile(const float* __restrict__ ez0, const float* __restrict__ hx0, const float* __restrict__ hy0,
                                          float* __restrict__ ez1, float* __restrict__ hx1, float* __restrict__ hy1,
                                          int N, int t, int ox, int oy,
                                          float (*sE)[BX + 2], float (*sHx)[BX + 1], float (*sHy)[BX + 1])
{
    const int tid = threadIdx.y * BX + threadIdx.x;
    // (1) loads: sE rows r <-> y = oy-1+r, cols c <-> x = ox-1+c; sH same origin, one smaller.
    for (int l = tid; l < (BY + 2) * (BX + 2); l += BX * BY) { const int r = l / (BX + 2), c = l % (BX + 2); sE[r][c] = ld0(ez0, oy - 1 + r, ox - 1 + c, N); }
    for (int l = tid; l < (BY + 1) * (BX + 1); l += BX * BY) {
        const int r = l / (BX + 1), c = l % (BX + 1);
        sHx[r][c] = ld0(hx0, oy - 1 + r, ox - 1 + c, N);
        sHy[r][c] = ld0(hy0, oy - 1 + r, ox - 1 + c, N);
    }
    __syncthreads();
    // (2) H on tile + left column + top row
    for (int l = tid; l < (BY + 1) * (BX + 1); l += BX * BY) {
        const int r = l / (BX + 1), c = l % (BX + 1);
        const int y = oy - 1 + r, x = ox - 1 + c;
        if (y < 0 || x < 0 || y >= N || x >= N) continue;
        const float e = sE[r][c];
        if (y < N - 1) sHx[r][c] -= CH * (sE[r + 1][c] - e);
        if (x < N - 1) sHy[r][c] += CH * (sE[r][c + 1] - e);
    }
    __syncthreads();
    // (3) + (4)
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x = ox + tx, y = oy + ty;
    if (x < N && y < N) {
        const size_t i = static_cast<size_t>(y) * N + x;
        float e = sE[ty + 1][tx + 1];
        if (x > 0 && x < N - 1 && y > 0 && y < N - 1) {
            e += CE * ((sHy[ty + 1][tx + 1] - sHy[ty + 1][tx]) - (sHx[ty + 1][tx + 1] - sHx[ty][tx + 1]));
            if (y == N / 2 && x == N / 2) e += source(t);
        }
        ez1[i] = e;
        hx1[i] = sHx[ty + 1][tx + 1];
        hy1[i] = sHy[ty + 1][tx + 1];
    }
    __syncthreads();                                              // shared tiles reused by the next tile
}

__global__ void __launch_bounds__(BX * BY)
fdtd_fused(const float* __restrict__ ez0, const float* __restrict__ hx0, const float* __restrict__ hy0,
           float* __restrict__ ez1, float* __restrict__ hx1, float* __restrict__ hy1, int N, int t)
{
    __shared__ float sE[BY + 2][BX + 2];
    __shared__ float sHx[BY + 1][BX + 1];
    __shared__ float sHy[BY + 1][BX + 1];
    fused_tile(ez0, hx0, hy0, ez1, hx1, hy1, N, t, blockIdx.x * BX, blockIdx.y * BY, sE, sHx, sHy);
}

__global__ void __launch_bounds__(BX * BY)
fdtd_persistent(float* ezA, float* hxA, float* hyA, float* ezB, float* hxB, float* hyB, int N, int T)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ float sE[BY + 2][BX + 2];
    __shared__ float sHx[BY + 1][BX + 1];
    __shared__ float sHy[BY + 1][BX + 1];
    const int tilesX = N / BX, tiles = tilesX * (N / BY);
    for (int t = 0; t < T; ++t) {
        const bool odd = t & 1;
        for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x)
            fused_tile(odd ? ezB : ezA, odd ? hxB : hxA, odd ? hyB : hyA, odd ? ezA : ezB, odd ? hxA : hxB, odd ? hyA : hyB,
                       N, t, (tile % tilesX) * BX, (tile / tilesX) * BY, sE, sHx, sHy);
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
    const int N = 2048;                                           // N % 32 == 0
    const int T = 64;                                             // even (ping-pong ends in buffer A)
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
    std::printf("GPU: %s, ~%.0f GB/s. Grid %d x %d, T = %d steps.\n", prop.name, peakGBs, N, N, T);
    std::printf("Bandwidth limits: %.0f Mcell-steps/s at 36 B/cell (two kernels), %.0f at 24 B/cell (fused)\n\n",
                peakGBs * 1e3 / 36, peakGBs * 1e3 / 24);

    // ---------------- initial fields (random, Ez = 0 on the border) ----------------
    std::vector<float> ez0(n, 0.0f), hx0(n), hy0(n);
    uint32_t s = 17u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return ((s >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f; };
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x) {
            const size_t i = static_cast<size_t>(y) * N + x;
            ez0[i] = (x > 0 && x < N - 1 && y > 0 && y < N - 1) ? rnd() : 0.0f;
            hx0[i] = rnd(); hy0[i] = rnd();
        }

    // ---------------- 1. CPU reference ----------------
    std::vector<float> ez(ez0), hx(hx0), hy(hy0);
    for (int t = 0; t < T; ++t) {
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                const size_t i = static_cast<size_t>(y) * N + x;
                const float e = ez[i];
                if (y < N - 1) hx[i] -= CH * (ez[i + N] - e);
                if (x < N - 1) hy[i] += CH * (ez[i + 1] - e);
            }
        for (int y = 1; y < N - 1; ++y)
            for (int x = 1; x < N - 1; ++x) {
                const size_t i = static_cast<size_t>(y) * N + x;
                float e = ez[i] + CE * ((hy[i] - hy[i - 1]) - (hx[i] - hx[i - N]));
                if (y == N / 2 && x == N / 2) e += source(t);
                ez[i] = e;
            }
    }

    float *d_ezA, *d_hxA, *d_hyA, *d_ezB, *d_hxB, *d_hyB;
    Cell* d_cells;
    for (float** p : {&d_ezA, &d_hxA, &d_hyA, &d_ezB, &d_hxB, &d_hyB}) CUDA_CHECK(cudaMalloc(p, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cells, n * sizeof(Cell)));
    std::vector<Cell> cells(n);

    auto reset = [&](bool aos) {
        if (aos) {
            for (size_t i = 0; i < n; ++i) cells[i] = Cell{ez0[i], hx0[i], hy0[i], 0.0f};
            CUDA_CHECK(cudaMemcpy(d_cells, cells.data(), n * sizeof(Cell), cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemcpy(d_ezA, ez0.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_hxA, hx0.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_hyA, hy0.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        }
    };

    const dim3 b2(BX, BY), g2(N / BX, N / BY);
    auto s2 = [&]() { for (int t = 0; t < T; ++t) { h_soa<<<g2, b2>>>(d_ezA, d_hxA, d_hyA, N); e_soa<<<g2, b2>>>(d_ezA, d_hxA, d_hyA, N, t); } };
    auto s3 = [&]() { for (int t = 0; t < T; ++t) { h_aos<<<g2, b2>>>(d_cells, N); e_aos<<<g2, b2>>>(d_cells, N, t); } };
    auto s4 = [&]() { for (int t = 0; t < T; ++t) { h_tiled<<<g2, b2>>>(d_ezA, d_hxA, d_hyA, N); e_tiled<<<g2, b2>>>(d_ezA, d_hxA, d_hyA, N, t); } };
    auto s5 = [&]() {
        for (int t = 0; t < T; ++t) {
            if (t & 1) fdtd_fused<<<g2, b2>>>(d_ezB, d_hxB, d_hyB, d_ezA, d_hxA, d_hyA, N, t);
            else       fdtd_fused<<<g2, b2>>>(d_ezA, d_hxA, d_hyA, d_ezB, d_hxB, d_hyB, N, t);
        }
    };
    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, fdtd_persistent, BX * BY, 0));
    const int gP = std::max(1, perSM * numSMs);
    auto s6 = [&]() {
        int n_ = N, t_ = T;
        void* args[] = {&d_ezA, &d_hxA, &d_hyA, &d_ezB, &d_hxB, &d_hyB, &n_, &t_};
        CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(fdtd_persistent), dim3(gP), b2, args, 0, 0));
    };

    struct Strategy { const char* name; int bytes; int launches; bool aos; bool coop; std::function<void()> run; };
    const std::vector<Strategy> st = {
        {"2. Two kernels, SoA, naive",              36, 2 * T, false, false, s2},
        {"3. Two kernels, AoS",                     36, 2 * T, true,  false, s3},
        {"4. Two kernels, SoA, shared tiles",       36, 2 * T, false, false, s4},
        {"5. Fused H+E kernel (ping-pong)",         24, T,     false, false, s5},
        {"6. Fused + persistent (grid.sync)",       24, 1,     false, true,  s6},
    };

    std::vector<float> g_ez(n), g_hx(n), g_hy(n);
    bool all_ok = true;
    std::printf("%-40s %7s %9s %10s %11s %9s %10s\n", "Strategy", "B/cell", "launches", "ms", "Mcells/s", "% limit", "max err");
    std::printf("%s\n", std::string(104, '-').c_str());
    for (const Strategy& x : st) {
        if (x.coop && !coop) { std::printf("%-40s   (cooperative launch not supported)\n", x.name); continue; }
        reset(x.aos);
        x.run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        if (x.aos) {
            CUDA_CHECK(cudaMemcpy(cells.data(), d_cells, n * sizeof(Cell), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i) { g_ez[i] = cells[i].ez; g_hx[i] = cells[i].hx; g_hy[i] = cells[i].hy; }
        } else {
            CUDA_CHECK(cudaMemcpy(g_ez.data(), d_ezA, n * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_hx.data(), d_hxA, n * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_hy.data(), d_hyA, n * sizeof(float), cudaMemcpyDeviceToHost));
        }
        double e = 0;
        for (size_t i = 0; i < n; ++i)
            e = std::max({e, static_cast<double>(std::fabs(g_ez[i] - ez[i])), static_cast<double>(std::fabs(g_hx[i] - hx[i])),
                          static_cast<double>(std::fabs(g_hy[i] - hy[i]))});
        const bool ok = e < 1e-3;
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        const double mcs = static_cast<double>(n) * T / (ms * 1e-3) / 1e6;
        std::printf("%-40s %7d %9d %10.3f %11.0f %8.1f%% %10.2e %s\n", x.name, x.bytes, x.launches, ms, mcs,
                    100.0 * mcs / (peakGBs * 1e3 / x.bytes), e, ok ? "OK" : "!!");
    }
    std::printf("\n7/8. B/cell = minimum DRAM bytes per cell per step; '%% limit' = measured vs that bandwidth limit.\n"
                "     AoS has the same minimum on paper, but its single-field neighbor reads waste 3/4 of every sector.\n");

    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (float* p : {d_ezA, d_hxA, d_hyA, d_ezB, d_hxB, d_hyB}) CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(d_cells));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — 2D FDTD (YEE)
// ============================================================================
//
//  #  | Strategy                    | Layout | B/cell/step | Launches / step | Use when
//  ---+-----------------------------+--------+-------------+-----------------+-------------------------------------
//  1  | CPU reference               | SoA    | —           | —               | validation
//  2  | two kernels, naive          | SoA    | ~36         | 2               | baseline
//  3  | two kernels                 | AoS    | ~36 + waste | 2               | never for stencils
//  4  | two kernels, shared tiles   | SoA    | ~36         | 2               | explicit reuse
//  5  | fused H+E                   | SoA x2 | 24          | 1               | DEFAULT
//  6  | fused + persistent          | SoA x2 | 24          | 1 / T           | small grids, many steps
//  7  | traffic table               | —      | —           | —               | bytes decide memory-bound codes
//  8  | % of limit                  | —      | —           | —               | how close to the roof
//
//  THE LESSONS:
//    1. Stencils read one field at many cells: use SoA (one array per field).
//    2. Dependent phases (H then E) can be fused by recomputing the halo of
//       the first phase in shared memory -> fewer DRAM round trips.
//    3. Fusion needs ping-pong buffers for every field (neighbors read old values).
//    4. Staggered grids have ONE-SIDED halos: load only what each phase needs.
// ============================================================================
