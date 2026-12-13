// ============================================================================
//  2D CONVOLUTION (IMAGE FILTER) — OPTIMIZATION STRATEGIES
// ============================================================================
//  out[y][x] = sum_{dy=-R..R} sum_{dx=-R..R} w[dy][dx] * in[y+dy][x+dx]
//  (in = 0 outside the image: "zero padding")
//
//  A (2R+1) x (2R+1) filter: 3x3 (R=1), 5x5 (R=2), 7x7 (R=3). Each input
//  pixel is read by (2R+1)^2 outputs -> far more reuse than in 1D, and the
//  halo is now a FRAME around a 2D tile: (T + 2R)^2 / T^2 loads per output.
//  Arithmetic intensity: 2 (2R+1)^2 FLOP per 8 bytes (read + write):
//  3x3 -> 2.25 FLOP/B (memory-bound), 7x7 -> 12 FLOP/B (approaching the
//  compute roof on bandwidth-rich GPUs).
//
//  The filter here is NOT separable (file 3 handles separable filters):
//  w[dy][dx] = (1 + ((dy+R)*3 + (dx+R)*5) % 4) / sum.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo conv2d_optimized.cu -o conv2d
//  Run:     ./conv2d
//
//  Strategy list:
//   BASIC
//     1. CPU reference (the GPU single-thread version would take minutes)
//     2. Naive: thread per pixel, image and filter from global memory
//     3. Read-only image (__ldg) + filter in CONSTANT memory (PMPP 7.3)
//     4. Shared tiling, threads = INPUT tile (32x32 threads, (32-2R)^2 outputs) (PMPP 7.4)
//     5. Shared tiling, threads = OUTPUT tile (32x8 threads, strided frame load)
//     6. Cached halo: interior in shared, frame from L1/L2 (PMPP 7.5)
//   ADVANCED
//     7. Compile-time filter (immediates) on top of 5
//     8. Thread coarsening in y: 4 outputs per thread, register column window
//     9. Texture object: hardware zero-border + 2D-local texture cache
//    10. Boundary split: interior tiles take a check-free fast path
//   COMBINED
//    11. Filter-size sweep 3x3 / 5x5 / 7x7 (GB/s and GFLOPS)
//    12. Roofline position: FLOP/byte vs the GPU's balance point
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

constexpr int RMAX = 3;
constexpr int FMAX = 2 * RMAX + 1;
constexpr int BX = 32, BY = 8;                  // output-tile block shape
constexpr int CY = 4;                           // strategy 8: outputs per thread in y

__host__ __device__ constexpr float wraw(int R, int dy, int dx) { return static_cast<float>(1 + (((dy + R) * 3 + (dx + R) * 5) % 4)); }
__host__ __device__ constexpr float wsum(int R)
{
    float s = 0.0f;
    for (int dy = -R; dy <= R; ++dy) for (int dx = -R; dx <= R; ++dx) s += wraw(R, dy, dx);
    return s;
}
__host__ __device__ constexpr float w2(int R, int dy, int dx) { return wraw(R, dy, dx) / wsum(R); }

__constant__ float c_w[FMAX * FMAX];

__device__ __forceinline__ float ld0(const float* __restrict__ in, int y, int x, int W, int H)
{
    return (x >= 0 && x < W && y >= 0 && y < H) ? __ldg(&in[static_cast<size_t>(y) * W + x]) : 0.0f;
}


// ============================================================
// 2. NAIVE
// ============================================================
// Definition: thread (x, y) computes one output pixel from global memory.
// Idea: the 2D grid maps naturally onto the image; caches catch the reuse.
// What it does: (2R+1)^2 image loads + (2R+1)^2 filter loads + bounds checks per pixel.
// Advantages: simple and coalesced along x. Disadvantages: 2(2R+1)^2 loads per output.

template <int R>
__global__ void conv_naive(const float* in, float* out, const float* w, int W, int H)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int dy = -R; dy <= R; ++dy)
        #pragma unroll
        for (int dx = -R; dx <= R; ++dx) {
            const int yy = y + dy, xx = x + dx;
            const float v = (xx >= 0 && xx < W && yy >= 0 && yy < H) ? in[static_cast<size_t>(yy) * W + xx] : 0.0f;
            acc += w[(dy + R) * (2 * R + 1) + dx + R] * v;
        }
    out[static_cast<size_t>(y) * W + x] = acc;
}


// ============================================================
// 3. READ-ONLY IMAGE + CONSTANT-MEMORY FILTER
// ============================================================
// Definition: the filter goes to __constant__ memory; the image is read via __ldg.
// Idea: every thread of a warp reads the SAME filter element -> one broadcast;
//   the filter loads leave the critical path.
// What it does: strategy 2 with c_w[] and __ldg.
// Advantages: halves the load instructions. Disadvantages: image reuse still left to the caches.

template <int R>
__global__ void conv_const(const float* __restrict__ in, float* __restrict__ out, int W, int H)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int dy = -R; dy <= R; ++dy)
        #pragma unroll
        for (int dx = -R; dx <= R; ++dx) acc += c_w[(dy + R) * (2 * R + 1) + dx + R] * ld0(in, y + dy, x + dx, W, H);
    out[static_cast<size_t>(y) * W + x] = acc;
}


// ============================================================
// 4. SHARED TILING — THREADS = INPUT TILE (32 x 32)
// ============================================================
// Definition: a 32x32 block loads a 32x32 input tile (one pixel per thread);
//   only the inner (32-2R)^2 threads compute.
// Idea: trivial loading; every input pixel is read from DRAM ~once per tile.
// What it does: s[ty][tx] = in[oy - R + ty][ox - R + tx]; sync; inner threads convolve.
// Advantages: simplest tiled 2D code.
// Disadvantages: 5x5 -> (28/32)^2 = 77% of threads compute; 7x7 -> 68%.

template <int R>
__global__ void __launch_bounds__(1024)
conv_tile_input(const float* __restrict__ in, float* __restrict__ out, int W, int H)
{
    constexpr int T = 32, O = T - 2 * R;
    __shared__ float s[T][T];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int gx = blockIdx.x * O - R + tx, gy = blockIdx.y * O - R + ty;
    s[ty][tx] = ld0(in, gy, gx, W, H);
    __syncthreads();
    if (tx >= R && tx < T - R && ty >= R && ty < T - R && gx < W && gy < H) {
        float acc = 0.0f;
        #pragma unroll
        for (int dy = -R; dy <= R; ++dy)
            #pragma unroll
            for (int dx = -R; dx <= R; ++dx) acc += c_w[(dy + R) * (2 * R + 1) + dx + R] * s[ty + dy][tx + dx];
        out[static_cast<size_t>(gy) * W + gx] = acc;
    }
}


// ============================================================
// 5. SHARED TILING — THREADS = OUTPUT TILE (32 x 8)
// ============================================================
// Definition: one thread per output; the (8+2R) x (32+2R) input tile (with
//   its frame) is loaded by a strided loop over the flattened tile.
// Idea: no idle threads; the frame costs ~(8+2R)(32+2R)/256 loads per output.
// What it does: flat index l -> (r, c) of the tile; sync; convolve from shared.
// Advantages: all threads compute; coalesced loads (rows of 32+2R).
// Disadvantages: a thin tile (8 rows) has a big vertical frame: 5x5 -> 1.7 loads/output.

template <int R>
__global__ void __launch_bounds__(BX * BY)
conv_tile_output(const float* __restrict__ in, float* __restrict__ out, int W, int H)
{
    constexpr int TW = BX + 2 * R, TH = BY + 2 * R;
    __shared__ float s[TH][TW];
    const int tid = threadIdx.y * BX + threadIdx.x;
    const int ox = blockIdx.x * BX, oy = blockIdx.y * BY;
    for (int l = tid; l < TH * TW; l += BX * BY) {
        const int r = l / TW, c = l % TW;
        s[r][c] = ld0(in, oy - R + r, ox - R + c, W, H);
    }
    __syncthreads();
    const int x = ox + threadIdx.x, y = oy + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int dy = -R; dy <= R; ++dy)
        #pragma unroll
        for (int dx = -R; dx <= R; ++dx)
            acc += c_w[(dy + R) * (2 * R + 1) + dx + R] * s[threadIdx.y + R + dy][threadIdx.x + R + dx];
    out[static_cast<size_t>(y) * W + x] = acc;
}


// ============================================================
// 6. CACHED HALO
// ============================================================
// Definition: shared memory holds only the 8x32 interior; neighbors outside
//   it are read from global memory (they are another block's interior -> L1/L2).
// Idea: one aligned load per thread, smaller shared memory (PMPP 7.5).
// What it does: per neighbor: inside the tile -> s[][], else __ldg with bounds.
// Advantages: simple; good when L1 is large (Volta+).
// Disadvantages: the frame is a large part of a thin tile -> many branches and L1 hits.

template <int R>
__global__ void __launch_bounds__(BX * BY)
conv_cached_halo(const float* __restrict__ in, float* __restrict__ out, int W, int H)
{
    __shared__ float s[BY][BX];
    const int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
    s[threadIdx.y][threadIdx.x] = ld0(in, y, x, W, H);
    __syncthreads();
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int dy = -R; dy <= R; ++dy)
        #pragma unroll
        for (int dx = -R; dx <= R; ++dx) {
            const int ly = static_cast<int>(threadIdx.y) + dy, lx = static_cast<int>(threadIdx.x) + dx;
            const float v = (ly >= 0 && ly < BY && lx >= 0 && lx < BX) ? s[ly][lx] : ld0(in, y + dy, x + dx, W, H);
            acc += c_w[(dy + R) * (2 * R + 1) + dx + R] * v;
        }
    out[static_cast<size_t>(y) * W + x] = acc;
}


// ============================================================
// 7. COMPILE-TIME FILTER
// ============================================================
// Definition: the filter values are constexpr; fully unrolled loops turn them into FMA immediates.
// Idea: no constant-cache accesses at all.
// What it does: strategy 5 with w2(R, dy, dx).
// Advantages: the cheapest filter access. Disadvantages: one kernel per filter.

template <int R>
__global__ void __launch_bounds__(BX * BY)
conv_constexpr(const float* __restrict__ in, float* __restrict__ out, int W, int H)
{
    constexpr int TW = BX + 2 * R, TH = BY + 2 * R;
    __shared__ float s[TH][TW];
    const int tid = threadIdx.y * BX + threadIdx.x;
    const int ox = blockIdx.x * BX, oy = blockIdx.y * BY;
    for (int l = tid; l < TH * TW; l += BX * BY) {
        const int r = l / TW, c = l % TW;
        s[r][c] = ld0(in, oy - R + r, ox - R + c, W, H);
    }
    __syncthreads();
    const int x = ox + threadIdx.x, y = oy + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int dy = -R; dy <= R; ++dy)
        #pragma unroll
        for (int dx = -R; dx <= R; ++dx) acc += w2(R, dy, dx) * s[threadIdx.y + R + dy][threadIdx.x + R + dx];
    out[static_cast<size_t>(y) * W + x] = acc;
}


// ============================================================
// 8 / 10. THREAD COARSENING IN y (+ BOUNDARY SPLIT)
// ============================================================
// Definition: a 32x8 block produces a 32x32 output tile: each thread
//   computes CY = 4 vertically adjacent outputs.
// Idea: (a) a square 32x32 tile has a much smaller frame than 32x8
//   ((36x36)/(32x32) = 1.27 loads/output for 5x5 instead of 1.7);
//   (b) for each filter column dx, the thread reads the 4 + 2R pixels of
//   that column ONCE into registers and reuses each up to 2R+1 times
//   (shared reads per output: (2R+1)^2 -> (2R+1)(4+2R)/4).
// What it does: load the (32+2R)^2 tile; for dx: col[] = s[ty*4 .. ty*4+3+2R][tx+R+dx];
//   acc[k] += w[dy][dx] * col[k + R + dy].
// BOUNDARY = true (strategy 10): blocks whose tile + frame lies entirely inside
//   the image (almost all of them) load WITHOUT bounds checks — a uniform
//   branch per block; only the border blocks pay for the checks.
// Advantages: fewer shared loads, smaller frame overhead, fewer instructions.
// Disadvantages: more registers; fewer blocks (4x fewer) for small images.

template <int R, bool BOUNDARY_SPLIT>
__global__ void __launch_bounds__(BX * BY)
conv_coarse_y(const float* __restrict__ in, float* __restrict__ out, int W, int H)
{
    constexpr int OT = BY * CY;                                   // 32 output rows
    constexpr int TW = BX + 2 * R, TH = OT + 2 * R;
    __shared__ float s[TH][TW];
    const int tid = threadIdx.y * BX + threadIdx.x;
    const int ox = blockIdx.x * BX, oy = blockIdx.y * OT;
    const bool interior = BOUNDARY_SPLIT && ox - R >= 0 && oy - R >= 0 && ox + BX + R <= W && oy + OT + R <= H;
    if (interior) {
        for (int l = tid; l < TH * TW; l += BX * BY) {
            const int r = l / TW, c = l % TW;
            s[r][c] = __ldg(&in[static_cast<size_t>(oy - R + r) * W + ox - R + c]);
        }
    } else {
        for (int l = tid; l < TH * TW; l += BX * BY) {
            const int r = l / TW, c = l % TW;
            s[r][c] = ld0(in, oy - R + r, ox - R + c, W, H);
        }
    }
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
            for (int dy = -R; dy <= R; ++dy) acc[k] += w2(R, dy, dx) * col[k + R + dy];
    }
    const int x = ox + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < CY; ++k) {
        const int y = oy + threadIdx.y * CY + k;
        if (x < W && y < H) out[static_cast<size_t>(y) * W + x] = acc[k];
    }
}


// ============================================================
// 9. TEXTURE OBJECT (hardware border + 2D cache)
// ============================================================
// Definition: the image is bound to a texture object (pitched 2D memory)
//   with cudaAddressModeBorder: reads outside the image return 0 in HARDWARE.
// Idea: no bounds checks in the kernel; the texture cache is optimized for
//   2D spatial locality (a thread's neighbors above/below are cached too).
// What it does: tex2D<float>(tex, x + dx + 0.5, y + dy + 0.5) with point
//   sampling and unnormalized coordinates.
// Advantages: free boundary handling (clamp / wrap / mirror / border), free
//   interpolation if needed (resampling, warping).
// Disadvantages: texture fetches have their own latency/throughput limits;
//   on modern GPUs a well-tiled shared-memory kernel is usually faster.

template <int R>
__global__ void conv_texture(cudaTextureObject_t tex, float* __restrict__ out, int W, int H)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int dy = -R; dy <= R; ++dy)
        #pragma unroll
        for (int dx = -R; dx <= R; ++dx)
            acc += w2(R, dy, dx) * tex2D<float>(tex, x + dx + 0.5f, y + dy + 0.5f);
    out[static_cast<size_t>(y) * W + x] = acc;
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
struct Result { double ms, gbs, gflops; };

template <int R>
static bool run_filter(int W, int H, const float* d_in, float* d_out, float* d_w, cudaTextureObject_t tex,
                       const std::vector<float>& h_in, double peakGBs, bool table, std::vector<Result>& res)
{
    constexpr int F = 2 * R + 1;
    std::vector<float> w(F * F);
    for (int dy = -R; dy <= R; ++dy) for (int dx = -R; dx <= R; ++dx) w[(dy + R) * F + dx + R] = w2(R, dy, dx);
    CUDA_CHECK(cudaMemcpy(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(c_w, w.data(), w.size() * sizeof(float)));

    // 1. CPU reference
    std::vector<float> ref(static_cast<size_t>(W) * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float acc = 0.0f;
            for (int dy = -R; dy <= R; ++dy)
                for (int dx = -R; dx <= R; ++dx) {
                    const int yy = y + dy, xx = x + dx;
                    if (xx >= 0 && xx < W && yy >= 0 && yy < H) acc += w[(dy + R) * F + dx + R] * h_in[static_cast<size_t>(yy) * W + xx];
                }
            ref[static_cast<size_t>(y) * W + x] = acc;
        }

    const dim3 b2(BX, BY), g2((W + BX - 1) / BX, (H + BY - 1) / BY);
    const int O = 32 - 2 * R;
    const std::vector<Strategy> st = {
        {"2. Naive (global image + filter)",       [&]() { conv_naive<R><<<g2, b2>>>(d_in, d_out, d_w, W, H); }},
        {"3. __ldg + constant-memory filter",      [&]() { conv_const<R><<<g2, b2>>>(d_in, d_out, W, H); }},
        {"4. Shared tile, threads = input tile",   [&]() { conv_tile_input<R><<<dim3((W + O - 1) / O, (H + O - 1) / O), dim3(32, 32)>>>(d_in, d_out, W, H); }},
        {"5. Shared tile, threads = output tile",  [&]() { conv_tile_output<R><<<g2, b2>>>(d_in, d_out, W, H); }},
        {"6. Cached halo (L1/L2)",                 [&]() { conv_cached_halo<R><<<g2, b2>>>(d_in, d_out, W, H); }},
        {"7. + compile-time filter",               [&]() { conv_constexpr<R><<<g2, b2>>>(d_in, d_out, W, H); }},
        {"8. Coarsening in y (4 outputs/thread)",  [&]() { conv_coarse_y<R, false><<<dim3((W + BX - 1) / BX, (H + BY * CY - 1) / (BY * CY)), b2>>>(d_in, d_out, W, H); }},
        {"9. Texture object (hardware border)",    [&]() { conv_texture<R><<<g2, b2>>>(tex, d_out, W, H); }},
        {"10. 8 + interior fast path",             [&]() { conv_coarse_y<R, true><<<dim3((W + BX - 1) / BX, (H + BY * CY - 1) / (BY * CY)), b2>>>(d_in, d_out, W, H); }},
    };

    const size_t n = static_cast<size_t>(W) * H;
    std::vector<float> got(n);
    bool all_ok = true;
    if (table) {
        std::printf("Filter %dx%d, image %d x %d\n", F, F, W, H);
        std::printf("%-44s %9s %9s %8s %9s %10s\n", "Strategy", "ms", "GB/s", "% peak", "GFLOPS", "max err");
        std::printf("%s\n", std::string(96, '-').c_str());
    }
    res.clear();
    for (const Strategy& s : st) {
        CUDA_CHECK(cudaMemset(d_out, 0, n * sizeof(float)));
        s.run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
        double err = 0;
        for (size_t i = 0; i < n; ++i) err = std::max(err, static_cast<double>(std::fabs(got[i] - ref[i])));
        const bool ok = err < 1e-5;
        all_ok = all_ok && ok;
        const float ms = benchmark(s.run);
        const Result r{ms, 8.0 * n / (ms * 1e-3) / 1e9, 2.0 * F * F * n / (ms * 1e-3) / 1e9};
        res.push_back(r);
        if (table)
            std::printf("%-44s %9.3f %9.1f %7.1f%% %9.0f %10.2e %s\n", s.name, r.ms, r.gbs, 100.0 * r.gbs / peakGBs, r.gflops, err, ok ? "OK" : "!!");
        else if (!ok)
            std::printf("   %dx%d %s FAILED (err %.2e)\n", F, F, s.name, err);
    }
    return all_ok;
}


int main()
{
    const int W = 4096, H = 4096;
    const size_t n = static_cast<size_t>(W) * H;

    int dev = 0, memClockKHz = 0, busBits = 0, numSMs = 0, clockKHz = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;
    const double peakGF = numSMs * 128.0 * 2.0 * clockKHz * 1e3 / 1e9;
    std::printf("GPU: %s, ~%.0f GB/s, ~%.0f GFLOPS FP32 (estimate). Balance point ~ %.1f FLOP/byte.\n",
                prop.name, peakGBs, peakGF, peakGF / peakGBs);
    std::printf("Strategy 1 = the CPU reference used for validation.\n\n");

    std::vector<float> h_in(n);
    uint32_t s = 11u;
    for (auto& v : h_in) { s = s * 1664525u + 1013904223u; v = (s >> 8) * (1.0f / 16777216.0f); }

    float *d_in, *d_out, *d_w, *d_pitched;
    size_t pitch = 0;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, FMAX * FMAX * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMallocPitch(reinterpret_cast<void**>(&d_pitched), &pitch, W * sizeof(float), H));
    CUDA_CHECK(cudaMemcpy2D(d_pitched, pitch, h_in.data(), W * sizeof(float), W * sizeof(float), H, cudaMemcpyHostToDevice));

    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypePitch2D;
    rd.res.pitch2D.devPtr = d_pitched;
    rd.res.pitch2D.desc = cudaCreateChannelDesc<float>();
    rd.res.pitch2D.width = W;
    rd.res.pitch2D.height = H;
    rd.res.pitch2D.pitchInBytes = pitch;
    cudaTextureDesc td{};
    td.addressMode[0] = cudaAddressModeBorder;                    // outside -> 0
    td.addressMode[1] = cudaAddressModeBorder;
    td.filterMode = cudaFilterModePoint;
    td.readMode = cudaReadModeElementType;
    td.normalizedCoords = 0;
    cudaTextureObject_t tex = 0;
    CUDA_CHECK(cudaCreateTextureObject(&tex, &rd, &td, nullptr));

    bool ok = true;
    std::vector<Result> r1, r2, r3;
    ok &= run_filter<2>(W, H, d_in, d_out, d_w, tex, h_in, peakGBs, true, r2);
    ok &= run_filter<1>(W, H, d_in, d_out, d_w, tex, h_in, peakGBs, false, r1);
    ok &= run_filter<3>(W, H, d_in, d_out, d_w, tex, h_in, peakGBs, false, r3);

    const char* names[] = {"2. naive", "3. const filter", "4. tile = input", "5. tile = output", "6. cached halo",
                           "7. constexpr", "8. coarse y", "9. texture", "10. + interior path"};
    std::printf("\n11. Filter-size sweep: GB/s (GFLOPS)\n%-22s %18s %18s %18s\n", "Strategy", "3x3", "5x5", "7x7");
    for (size_t i = 0; i < r2.size(); ++i)
        std::printf("%-22s %9.0f (%6.0f) %9.0f (%6.0f) %9.0f (%6.0f)\n", names[i], r1[i].gbs, r1[i].gflops,
                    r2[i].gbs, r2[i].gflops, r3[i].gbs, r3[i].gflops);
    std::printf("\n12. Roofline: FLOP/byte = 2*F*F/8 -> 3x3: %.2f, 5x5: %.2f, 7x7: %.2f (balance point %.1f).\n"
                "    Below the balance point the kernel is memory-bound (judge it by GB/s); above it, by GFLOPS.\n",
                2.0 * 9 / 8, 2.0 * 25 / 8, 2.0 * 49 / 8, peakGF / peakGBs);

    std::printf("\n%s\n", ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUDA_CHECK(cudaDestroyTextureObject(tex));
    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_pitched));
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — 2D CONVOLUTION
// ============================================================================
//
//  #   | Strategy                 | Reuse from                    | Filter from    | Boundary      | Use when
//  ----+--------------------------+-------------------------------+----------------+---------------+---------------------------
//  1   | CPU reference            | —                             | —              | branches      | validation
//  2   | naive                    | L1/L2                         | global         | branches      | baseline
//  3   | __ldg + constant         | L1/L2                         | constant (bc.) | branches      | quick win
//  4   | tile = input (32x32)     | shared                        | constant       | at load       | simplest tiled
//  5   | tile = output (32x8)     | shared (frame 1.7x for 5x5)   | constant       | at load       | all threads compute
//  6   | cached halo              | shared + L1 frame             | constant       | branches      | small filters, big L1
//  7   | constexpr filter         | shared                        | immediates     | at load       | fixed filters
//  8   | coarsening in y          | shared + REGISTER columns     | immediates     | at load       | 5x5 and larger
//  9   | texture                  | texture cache (2D locality)   | immediates     | HARDWARE      | resampling / odd borders
//  10  | + interior fast path     | as 8                          | immediates     | border blocks | DEFAULT
//  11  | filter sweep             | —                             | —              | —             | 3x3 mem-bound, 7x7 ~compute
//  12  | roofline                 | —                             | —              | —             | pick the right metric
//
//  THE LESSONS:
//    1. 2D halo = a frame: overhead (T+2R)^2 / T^2 -> prefer SQUARE-ish,
//       larger output tiles (coarsening gives them without more threads).
//    2. The filter is read identically by all threads: constant memory or immediates.
//    3. Register windows per filter column cut shared-memory reads by ~(2R+1)x.
//    4. Boundary checks are paid only by border tiles when the branch is per BLOCK.
//    5. Large filters move the kernel toward compute-bound; separable filters
//       (next file) change the math instead: (2R+1)^2 -> 2(2R+1).
// ============================================================================
