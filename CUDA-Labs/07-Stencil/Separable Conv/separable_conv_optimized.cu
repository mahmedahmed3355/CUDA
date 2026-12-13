// ============================================================================
//  SEPARABLE CONVOLUTION (GAUSSIAN BLUR) — OPTIMIZATION STRATEGIES
// ============================================================================
//  A filter is SEPARABLE when w[dy][dx] = g[dy] * g[dx]. Then
//      out = conv_columns( conv_rows(in, g), g )
//  and the work per pixel drops from (2R+1)^2 to 2(2R+1) multiply-adds:
//      R = 8 (17 taps): 289 -> 34   (8.5x less math)
//  Gaussian, box, binomial and many derivative filters are separable.
//
//  Filter here: the binomial approximation of a Gaussian,
//      g[j] = C(2R, j+R) / 4^R        (exact in float: powers-of-two denominators)
//
//  THE TRADE-OFF this file is about: two passes need an INTERMEDIATE image.
//      two separate kernels: read in, write tmp, read tmp, write out = 16 B/pixel
//      one fused kernel   : read in, write out                    =  8 B/pixel
//  Separability fixes the MATH; fusion fixes the MEMORY TRAFFIC.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo separable_conv_optimized.cu -o sepconv
//  Run:     ./sepconv
//
//  Strategy list:
//   BASIC
//     1. CPU reference (separable, in double)
//     2. Direct 2D convolution with the (2R+1)^2 outer-product filter (best 2D kernel of file 2)
//     3. Two passes, naive: row kernel + column kernel through a global temp image
//     4. Two passes, shared tiling (row tile with x-halo, column tile with y-halo)
//   ADVANCED
//     5. Two passes, coarsened (CUDA SDK convolutionSeparable: 8 results per thread,
//        halo loaded in whole "steps", padded column tile)
//     6. FUSED single kernel: rows into a shared intermediate, columns from it (8 B/pixel)
//     7. Fused + FP16 storage (half in / half out, FP32 math): 4 B/pixel
//   COMBINED
//     8. Radius sweep R = 1, 2, 4, 8: where separable beats direct 2D, and fused beats two-pass
//     9. Traffic analysis: theoretical bytes/pixel of every strategy vs measured Gpixel/s
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>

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

constexpr int BX = 32, BY = 8, CY = 4;          // 2D tiles: 32 x 32 outputs per 256-thread block

__host__ __device__ constexpr float binom(int n, int k)
{
    float r = 1.0f;
    for (int i = 1; i <= k; ++i) r = r * static_cast<float>(n - k + i) / static_cast<float>(i);
    return r;
}
__host__ __device__ constexpr float g(int R, int j) { return binom(2 * R, j + R) / static_cast<float>(1 << (2 * R)); }

__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__half v) { return __half2float(v); }
__device__ __forceinline__ void from_f(float& d, float v) { d = v; }
__device__ __forceinline__ void from_f(__half& d, float v) { d = __float2half(v); }

template <typename T>
__device__ __forceinline__ float ld0(const T* __restrict__ p, int y, int x, int W, int H)
{
    return (x >= 0 && x < W && y >= 0 && y < H) ? to_f(p[static_cast<size_t>(y) * W + x]) : 0.0f;
}


// ============================================================
// 2. DIRECT 2D CONVOLUTION (the baseline separability is compared against)
// ============================================================
// Definition: file 2's best kernel (32x32 tile, 4 outputs per thread in y,
//   register column windows) with w[dy][dx] = g[dy] * g[dx].
// Idea: one pass, 8 B/pixel, but (2R+1)^2 FMAs per pixel.
// What it does: for each dx, a register column of 4+2R pixels; 4 outputs.
// Advantages: one kernel, any filter. Disadvantages: math grows with R^2:
//   at R = 8 the kernel is compute-bound.

template <int R>
__global__ void __launch_bounds__(BX * BY)
conv_direct2d(const float* __restrict__ in, float* __restrict__ out, int W, int H)
{
    constexpr int OT = BY * CY, TW = BX + 2 * R, TH = OT + 2 * R;
    __shared__ float s[TH][TW];
    const int tid = threadIdx.y * BX + threadIdx.x;
    const int ox = blockIdx.x * BX, oy = blockIdx.y * OT;
    for (int l = tid; l < TH * TW; l += BX * BY) { const int r = l / TW, c = l % TW; s[r][c] = ld0(in, oy - R + r, ox - R + c, W, H); }
    __syncthreads();
    float acc[CY] = {0.0f};
    #pragma unroll
    for (int dx = -R; dx <= R; ++dx) {
        float col[CY + 2 * R];
        #pragma unroll
        for (int q = 0; q < CY + 2 * R; ++q) col[q] = s[threadIdx.y * CY + q][threadIdx.x + R + dx];
        #pragma unroll
        for (int k = 0; k < CY; ++k)
            #pragma unroll
            for (int dy = -R; dy <= R; ++dy) acc[k] += (g(R, dy) * g(R, dx)) * col[k + R + dy];
    }
    #pragma unroll
    for (int k = 0; k < CY; ++k) {
        const int y = oy + threadIdx.y * CY + k, x = ox + threadIdx.x;
        if (x < W && y < H) out[static_cast<size_t>(y) * W + x] = acc[k];
    }
}


// ============================================================
// 3. TWO PASSES, NAIVE
// ============================================================
// Definition: kernel A: tmp[y][x] = sum_j g[j] in[y][x+j]; kernel B: out[y][x] = sum_j g[j] tmp[y+j][x].
// Idea: use separability, rely on caches for the reuse.
// What it does: two launches through a global intermediate image.
// Advantages: 2(2R+1) FMAs per pixel; trivial code.
// Disadvantages: 16 B/pixel of DRAM traffic (tmp written + read back); the
//   column pass's neighbors are a full row apart (each from another cache line).

template <int R>
__global__ void row_naive(const float* __restrict__ in, float* __restrict__ out, int W, int H)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int j = -R; j <= R; ++j) acc += g(R, j) * ld0(in, y, x + j, W, H);
    out[static_cast<size_t>(y) * W + x] = acc;
}

template <int R>
__global__ void col_naive(const float* __restrict__ in, float* __restrict__ out, int W, int H)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int j = -R; j <= R; ++j) acc += g(R, j) * ld0(in, y + j, x, W, H);
    out[static_cast<size_t>(y) * W + x] = acc;
}


// ============================================================
// 4. TWO PASSES, SHARED TILING
// ============================================================
// Definition: row kernel: an 8 x (32+2R) tile (x-halo only); column kernel:
//   an (8+2R) x 32 tile (y-halo only). Each pass needs a halo in ONE direction.
// Idea: the 1D-stencil tiling of file 1, applied per pass.
// What it does: strided tile load, sync, 2R+1 FMAs from shared memory.
// Advantages: inputs read ~once per tile in each pass.
// Disadvantages: still 16 B/pixel; the 8-row column tile has a 2R/8 halo
//   overhead (R = 8 -> 3x the loads).

template <int R>
__global__ void __launch_bounds__(BX * BY)
row_tiled(const float* __restrict__ in, float* __restrict__ out, int W, int H)
{
    constexpr int TW = BX + 2 * R;
    __shared__ float s[BY][TW];
    const int ox = blockIdx.x * BX, y = blockIdx.y * BY + threadIdx.y;
    for (int c = threadIdx.x; c < TW; c += BX) s[threadIdx.y][c] = ld0(in, y, ox - R + c, W, H);
    __syncthreads();
    const int x = ox + threadIdx.x;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int j = -R; j <= R; ++j) acc += g(R, j) * s[threadIdx.y][threadIdx.x + R + j];
    out[static_cast<size_t>(y) * W + x] = acc;
}

template <int R>
__global__ void __launch_bounds__(BX * BY)
col_tiled(const float* __restrict__ in, float* __restrict__ out, int W, int H)
{
    constexpr int TH = BY + 2 * R;
    __shared__ float s[TH][BX];
    const int x = blockIdx.x * BX + threadIdx.x, oy = blockIdx.y * BY;
    for (int r = threadIdx.y; r < TH; r += BY) s[r][threadIdx.x] = ld0(in, oy - R + r, x, W, H);
    __syncthreads();
    const int y = oy + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int j = -R; j <= R; ++j) acc += g(R, j) * s[threadIdx.y + R + j][threadIdx.x];
    out[static_cast<size_t>(y) * W + x] = acc;
}


// ============================================================
// 5. TWO PASSES, COARSENED (CUDA SDK convolutionSeparable)
// ============================================================
// Definition: each thread produces STEPS = 8 outputs spaced one block-width
//   apart; the halo is loaded as whole "steps" (one extra block-width on each side).
// Idea: (a) the halo overhead becomes 2/8 instead of 2R/8; (b) every load
//   and store is a full, aligned, coalesced row segment (no per-element
//   halo logic); (c) the column tile is PADDED (+1) so that s[tx][...] with
//   consecutive tx does not hit the same bank.
// What it does:
//   rows:    block 16x4, tile 4 x (8+2)*16;   halo = 16 >= R
//   columns: block 16x8, tile 16 x (8+2)*8+1; halo = 8  >= R
// Advantages: the classic high-performance two-pass design.
// Disadvantages: still 16 B/pixel; needs W % 128 == 0 and H % 64 == 0; R <= 8.

constexpr int RB_X = 16, RB_Y = 4, R_STEPS = 8, R_HALO = 1;
constexpr int CB_X = 16, CB_Y = 8, C_STEPS = 8, C_HALO = 1;

template <int R>
__global__ void __launch_bounds__(RB_X * RB_Y)
row_sdk(const float* __restrict__ in, float* __restrict__ out, int W, int H)
{
    static_assert(R <= R_HALO * RB_X, "halo step too narrow");
    __shared__ float s[RB_Y][(R_STEPS + 2 * R_HALO) * RB_X];
    const int bx = (blockIdx.x * R_STEPS - R_HALO) * RB_X + threadIdx.x;
    const int y = blockIdx.y * RB_Y + threadIdx.y;
    const float* row = in + static_cast<size_t>(y) * W;
    #pragma unroll
    for (int i = 0; i < R_STEPS + 2 * R_HALO; ++i) {
        const int x = bx + i * RB_X;
        s[threadIdx.y][threadIdx.x + i * RB_X] = (x >= 0 && x < W) ? row[x] : 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (int i = R_HALO; i < R_HALO + R_STEPS; ++i) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = -R; j <= R; ++j) acc += g(R, j) * s[threadIdx.y][threadIdx.x + i * RB_X + j];
        out[static_cast<size_t>(y) * W + bx + i * RB_X] = acc;
    }
}

template <int R>
__global__ void __launch_bounds__(CB_X * CB_Y)
col_sdk(const float* __restrict__ in, float* __restrict__ out, int W, int H)
{
    static_assert(R <= C_HALO * CB_Y, "halo step too narrow");
    __shared__ float s[CB_X][(C_STEPS + 2 * C_HALO) * CB_Y + 1];  // +1: no bank conflicts on s[tx][..]
    const int x = blockIdx.x * CB_X + threadIdx.x;
    const int by = (blockIdx.y * C_STEPS - C_HALO) * CB_Y + threadIdx.y;
    #pragma unroll
    for (int i = 0; i < C_STEPS + 2 * C_HALO; ++i) {
        const int y = by + i * CB_Y;
        s[threadIdx.x][threadIdx.y + i * CB_Y] = (y >= 0 && y < H) ? in[static_cast<size_t>(y) * W + x] : 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (int i = C_HALO; i < C_HALO + C_STEPS; ++i) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = -R; j <= R; ++j) acc += g(R, j) * s[threadIdx.x][threadIdx.y + i * CB_Y + j];
        out[static_cast<size_t>(by + i * CB_Y) * W + x] = acc;
    }
}


// ============================================================
// 6 / 7. FUSED SINGLE KERNEL (float or FP16 storage)
// ============================================================
// Definition: one block computes a 32x32 output tile:
//   (1) load the (32+2R)^2 input tile (with its frame) into shared memory;
//   (2) ROW pass for all 32+2R rows (the column pass needs the y-halo rows)
//       into a shared intermediate mid[32+2R][32];
//   (3) COLUMN pass from mid with a register column window (4 outputs/thread).
// Idea: the intermediate image never touches DRAM: 8 B/pixel instead of 16.
//   The price: the row pass is also computed for the 2R halo rows (redundant
//   work (32+2R)/32) and more shared memory.
// T = __half (strategy 7): the image is stored in FP16 (2 B/pixel each way),
//   all math in FP32: 4 B/pixel. For memory-bound filters ~2x faster; error ~1e-3.
// Advantages: separable math AND single-pass traffic.
// Disadvantages: redundant halo-row work; shared memory grows with R.

template <int R, typename T>
__global__ void __launch_bounds__(BX * BY)
sep_fused(const T* __restrict__ in, T* __restrict__ out, int W, int H)
{
    constexpr int OT = BY * CY;                                   // 32
    constexpr int TW = BX + 2 * R, TH = OT + 2 * R;
    __shared__ float s_in[TH][TW];
    __shared__ float mid[TH][BX];
    const int tid = threadIdx.y * BX + threadIdx.x;
    const int ox = blockIdx.x * BX, oy = blockIdx.y * OT;
    for (int l = tid; l < TH * TW; l += BX * BY) { const int r = l / TW, c = l % TW; s_in[r][c] = ld0(in, oy - R + r, ox - R + c, W, H); }
    __syncthreads();
    for (int l = tid; l < TH * BX; l += BX * BY) {                // (2) rows, including the halo rows
        const int r = l / BX, c = l % BX;
        float acc = 0.0f;
        #pragma unroll
        for (int j = -R; j <= R; ++j) acc += g(R, j) * s_in[r][c + R + j];
        mid[r][c] = acc;
    }
    __syncthreads();
    float col[CY + 2 * R];                                        // (3) columns
    #pragma unroll
    for (int q = 0; q < CY + 2 * R; ++q) col[q] = mid[threadIdx.y * CY + q][threadIdx.x];
    #pragma unroll
    for (int k = 0; k < CY; ++k) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = -R; j <= R; ++j) acc += g(R, j) * col[k + R + j];
        const int y = oy + threadIdx.y * CY + k, x = ox + threadIdx.x;
        if (x < W && y < H) from_f(out[static_cast<size_t>(y) * W + x], acc);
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

struct Strategy { const char* name; int bytes_per_px; bool half; std::function<void()> run; };

template <int R>
static bool run_radius(int W, int H, float* d_in, float* d_tmp, float* d_out, __half* d_hin, __half* d_hout,
                       const std::vector<float>& h_in, bool table, std::vector<double>& gpx)
{
    const size_t n = static_cast<size_t>(W) * H;
    // 1. CPU reference: separable, double precision
    std::vector<double> tmp(n);
    std::vector<float> ref(n);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            double a = 0;
            for (int j = -R; j <= R; ++j) { const int xx = x + j; if (xx >= 0 && xx < W) a += static_cast<double>(g(R, j)) * h_in[static_cast<size_t>(y) * W + xx]; }
            tmp[static_cast<size_t>(y) * W + x] = a;
        }
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            double a = 0;
            for (int j = -R; j <= R; ++j) { const int yy = y + j; if (yy >= 0 && yy < H) a += static_cast<double>(g(R, j)) * tmp[static_cast<size_t>(yy) * W + x]; }
            ref[static_cast<size_t>(y) * W + x] = static_cast<float>(a);
        }

    const dim3 b2(BX, BY), gt((W + BX - 1) / BX, (H + BY * CY - 1) / (BY * CY)), g1((W + BX - 1) / BX, (H + BY - 1) / BY);
    const std::vector<Strategy> st = {
        {"2. Direct 2D (2R+1)^2 filter",             8, false, [&]() { conv_direct2d<R><<<gt, b2>>>(d_in, d_out, W, H); }},
        {"3. Two passes, naive",                    16, false, [&]() { row_naive<R><<<g1, b2>>>(d_in, d_tmp, W, H); col_naive<R><<<g1, b2>>>(d_tmp, d_out, W, H); }},
        {"4. Two passes, shared tiling",            16, false, [&]() { row_tiled<R><<<g1, b2>>>(d_in, d_tmp, W, H); col_tiled<R><<<g1, b2>>>(d_tmp, d_out, W, H); }},
        {"5. Two passes, coarsened (SDK)",          16, false, [&]() {
            row_sdk<R><<<dim3(W / (R_STEPS * RB_X), H / RB_Y), dim3(RB_X, RB_Y)>>>(d_in, d_tmp, W, H);
            col_sdk<R><<<dim3(W / CB_X, H / (C_STEPS * CB_Y)), dim3(CB_X, CB_Y)>>>(d_tmp, d_out, W, H); }},
        {"6. Fused single kernel",                   8, false, [&]() { sep_fused<R, float><<<gt, b2>>>(d_in, d_out, W, H); }},
        {"7. Fused + FP16 storage",                  4, true,  [&]() { sep_fused<R, __half><<<gt, b2>>>(d_hin, d_hout, W, H); }},
    };

    std::vector<float> got(n);
    std::vector<__half> goth(n);
    bool all_ok = true;
    if (table) {
        std::printf("R = %d (%d taps; direct 2D = %d FMAs/pixel, separable = %d)\n", R, 2 * R + 1, (2 * R + 1) * (2 * R + 1), 2 * (2 * R + 1));
        std::printf("%-40s %8s %9s %10s %10s\n", "Strategy", "B/pixel", "ms", "Gpixel/s", "max err");
        std::printf("%s\n", std::string(84, '-').c_str());
    }
    gpx.clear();
    for (const Strategy& s : st) {
        s.run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        double err = 0;
        if (s.half) {
            CUDA_CHECK(cudaMemcpy(goth.data(), d_hout, n * sizeof(__half), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i) err = std::max(err, static_cast<double>(std::fabs(__half2float(goth[i]) - ref[i])));
        } else {
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i) err = std::max(err, static_cast<double>(std::fabs(got[i] - ref[i])));
        }
        const bool ok = err < (s.half ? 2e-3 : 1e-5);
        all_ok = all_ok && ok;
        const float ms = benchmark(s.run);
        const double gp = n / (ms * 1e-3) / 1e9;
        gpx.push_back(gp);
        if (table) std::printf("%-40s %8d %9.3f %10.2f %10.2e %s\n", s.name, s.bytes_per_px, ms, gp, err, ok ? "OK" : "!!");
        else if (!ok) std::printf("   R=%d %s FAILED (err %.2e)\n", R, s.name, err);
    }
    return all_ok;
}


int main()
{
    const int W = 4096, H = 4096;                                 // W % 128 == 0, H % 64 == 0 (strategy 5)
    const size_t n = static_cast<size_t>(W) * H;

    int dev = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;
    std::printf("GPU: %s, ~%.0f GB/s -> bandwidth limit: %.1f Gpixel/s at 16 B/px, %.1f at 8 B/px, %.1f at 4 B/px\n\n",
                prop.name, peakGBs, peakGBs / 16, peakGBs / 8, peakGBs / 4);

    std::vector<float> h_in(n);
    std::vector<__half> h_half(n);
    uint32_t s = 3u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        h_half[i] = __float2half((s >> 8) * (1.0f / 16777216.0f));
        h_in[i] = __half2float(h_half[i]);                        // same values for the FP32 and FP16 paths
    }

    float *d_in, *d_tmp, *d_out;
    __half *d_hin, *d_hout;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tmp, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hin, n * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_hout, n * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hin, h_half.data(), n * sizeof(__half), cudaMemcpyHostToDevice));

    bool ok = true;
    std::vector<double> p1, p2, p4, p8;
    ok &= run_radius<4>(W, H, d_in, d_tmp, d_out, d_hin, d_hout, h_in, true, p4);
    ok &= run_radius<1>(W, H, d_in, d_tmp, d_out, d_hin, d_hout, h_in, false, p1);
    ok &= run_radius<2>(W, H, d_in, d_tmp, d_out, d_hin, d_hout, h_in, false, p2);
    ok &= run_radius<8>(W, H, d_in, d_tmp, d_out, d_hin, d_hout, h_in, false, p8);

    const char* names[] = {"2. direct 2D", "3. 2-pass naive", "4. 2-pass tiled", "5. 2-pass SDK", "6. fused", "7. fused FP16"};
    std::printf("\n8. Radius sweep (Gpixel/s)\n%-20s %9s %9s %9s %9s\n", "Strategy", "R=1", "R=2", "R=4", "R=8");
    for (size_t i = 0; i < p4.size(); ++i) std::printf("%-20s %9.2f %9.2f %9.2f %9.2f\n", names[i], p1[i], p2[i], p4[i], p8[i]);
    std::printf("\n9. Traffic: direct 2D and fused = 8 B/px, two-pass = 16 B/px, FP16 fused = 4 B/px.\n"
                "   Compare each Gpixel/s with the bandwidth limits printed at the top.\n");

    std::printf("\n%s\n", ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_tmp)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_hin)); CUDA_CHECK(cudaFree(d_hout));
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SEPARABLE CONVOLUTION
// ============================================================================
//
//  #  | Strategy                  | FMAs / pixel     | DRAM B/pixel | Launches | Use when
//  ---+---------------------------+------------------+--------------+----------+-------------------------------
//  1  | CPU reference (double)    | 2(2R+1)          | —            | —        | validation
//  2  | direct 2D                 | (2R+1)^2         | 8            | 1        | small R, or non-separable filters
//  3  | two-pass naive            | 2(2R+1)          | 16           | 2        | baseline
//  4  | two-pass tiled            | 2(2R+1)          | 16           | 2        | simple
//  5  | two-pass coarsened (SDK)  | 2(2R+1)          | 16           | 2        | intermediate needed anyway
//  6  | fused                     | ~2(2R+1)(1+2R/32)| 8            | 1        | DEFAULT
//  7  | fused + FP16              | same             | 4            | 1        | images / activations in half
//  8  | radius sweep              | —                | —            | —        | direct 2D collapses as R grows
//  9  | traffic analysis          | —                | —            | —        | memory-bound -> bytes decide
//
//  THE LESSONS:
//    1. Change the math first: separability turns R^2 work into R work.
//    2. Then fix the traffic: two passes through DRAM cost 2x the bytes;
//       fuse them through SHARED memory (recompute the halo rows instead).
//    3. Halo in whole "steps" + padded column tiles (SDK design) make every
//       memory access aligned and conflict-free.
//    4. Memory-bound kernels speed up ~linearly with smaller storage types (FP16).
//    5. Very large kernels (R >> 16): FFT convolution (cuFFT) becomes cheaper still.
// ============================================================================
