// ============================================================================
//  BATCHED (PER-TILE) HISTOGRAMS + CLAHE — OPTIMIZATION STRATEGIES
// ============================================================================
//  Problem: split a 4096 x 4096 8-bit image into T x T tiles (T = 64 ->
//  4,096 tiles) and compute one 256-bin histogram PER TILE. This "many small
//  histograms" pattern appears in local image statistics, HOG / LBP feature
//  descriptors, per-row statistics, and above all in
//  CLAHE (Contrast-Limited Adaptive Histogram Equalization):
//      1. histogram per tile
//      2. CLIP each bin at a limit, redistribute the clipped excess evenly
//      3. prefix sum (CDF) -> a 256-entry lookup table (LUT) per tile
//      4. every pixel: interpolate BILINEARLY between the LUTs of its 4
//         nearest tile centers (avoids visible tile borders)
//
//  What is NEW:
//    1. Each histogram belongs to exactly ONE tile -> one block (or warp)
//       owns it: NO global atomics and NO merge, just a plain store.
//    2. The work is many small, independent problems: the question becomes
//       how to map tiles to blocks/warps, and what NOT to do (one library
//       call per tile = thousands of launches).
//    3. FUSION: histogram + clip + CDF + LUT in one kernel; the histogram
//       never leaves shared memory.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_batched_clahe_optimized.cu -o hist_clahe
//  Run:     ./hist_clahe
//
//  Strategy list (per-tile histograms, T = 64):
//   BASIC
//     1. One thread per tile (no atomics, but little parallelism and scattered reads)
//     2. Block per tile, shared histogram, byte loads
//   ADVANCED
//     3. Warp per tile, per-warp shared histograms (8 tiles per block)
//     4. Block per tile, uint4 loads (16 pixels per load)
//     5. CUB HistogramEven called once per tile (2D region form) — the launch-overhead lesson
//   COMBINED (CLAHE)
//     6. Separate: histogram kernel -> clip/CDF/LUT kernel -> interpolation kernel
//     7. Fused: histogram + clip + CDF + LUT in one kernel -> interpolation kernel
//     8. Tile-size sweep (32 / 64 / 128) for the fused CLAHE
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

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

constexpr int BLOCK = 256;
constexpr int WARPS = BLOCK / 32;
constexpr float CLIP = 3.0f;                    // clip limit = CLIP x average bin height


// ============================================================
// 1. ONE THREAD PER TILE
// ============================================================
// Definition: thread t walks its whole tile and increments hist[t][v] in
//   global memory (it owns the row: no atomics).
// Disadvantages: only 4,096 threads; neighbouring threads read addresses
//   T bytes apart (uncoalesced); read-modify-write to global per pixel.

__global__ void t_thread_per_tile(const uint8_t* __restrict__ img, unsigned* __restrict__ hist, int W, int T, int tilesX, int tiles)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tiles) return;
    const int ty = t / tilesX, tx = t % tilesX;
    unsigned* h = hist + static_cast<size_t>(t) * 256;
    for (int y = 0; y < T; ++y)
        for (int x = 0; x < T; ++x) h[img[static_cast<size_t>(ty * T + y) * W + tx * T + x]]++;
}


// ============================================================
// 2 / 4. BLOCK PER TILE (byte loads / uint4 loads)
// ============================================================
// Definition: block b owns tile b: zero 256 shared bins, count the tile's
//   pixels with shared atomics, store the 256 bins (thread t stores bin t).
// VEC: each thread loads 16 pixels with one uint4 (T must be a multiple of
//   16), cutting load instructions 16x.
// Advantages: no global atomics, coalesced reads, enough blocks (4,096).

template <bool VEC>
__device__ __forceinline__ void tile_hist_shared(const uint8_t* __restrict__ img, unsigned* s, int W, int T, int tile, int tilesX)
{
    const int ty = tile / tilesX, tx = tile % tilesX;
    const uint8_t* base = img + static_cast<size_t>(ty) * T * W + static_cast<size_t>(tx) * T;
    if (VEC) {
        const int per_row = T / 16;
        for (int idx = threadIdx.x; idx < T * per_row; idx += BLOCK) {
            const int r = idx / per_row, c = idx % per_row;
            const uint4 v = *reinterpret_cast<const uint4*>(base + static_cast<size_t>(r) * W + c * 16);
            const unsigned w[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                atomicAdd(&s[w[k] & 255u], 1u);         atomicAdd(&s[(w[k] >> 8) & 255u], 1u);
                atomicAdd(&s[(w[k] >> 16) & 255u], 1u); atomicAdd(&s[w[k] >> 24], 1u);
            }
        }
    } else {
        for (int idx = threadIdx.x; idx < T * T; idx += BLOCK)
            atomicAdd(&s[base[static_cast<size_t>(idx / T) * W + idx % T]], 1u);
    }
}

template <bool VEC>
__global__ void __launch_bounds__(BLOCK)
t_block_per_tile(const uint8_t* __restrict__ img, unsigned* __restrict__ hist, int W, int T, int tilesX)
{
    __shared__ unsigned s[256];
    s[threadIdx.x] = 0;
    __syncthreads();
    tile_hist_shared<VEC>(img, s, W, T, blockIdx.x, tilesX);
    __syncthreads();
    hist[static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x] = s[threadIdx.x];
}


// ============================================================
// 3. WARP PER TILE
// ============================================================
// Definition: each warp owns one tile and a private 256-bin shared
//   histogram (8 per block = 8 KB); 32 lanes read a tile row of 64 bytes
//   as 16 x uint32 (2 rows per warp step).
// Idea: synchronization stays within the warp (__syncwarp), and 8 tiles
//   share a block's resources.
// Disadvantages: 32 threads per 4,096 pixels: more work per thread than 2/4.

__global__ void __launch_bounds__(BLOCK)
t_warp_per_tile(const uint8_t* __restrict__ img, unsigned* __restrict__ hist, int W, int T, int tilesX, int tiles)
{
    __shared__ unsigned s[WARPS][256];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int tile = blockIdx.x * WARPS + warp;
    for (int q = lane; q < 256; q += 32) s[warp][q] = 0;
    __syncwarp();
    if (tile < tiles) {
        const int ty = tile / tilesX, tx = tile % tilesX;
        const uint8_t* base = img + static_cast<size_t>(ty) * T * W + static_cast<size_t>(tx) * T;
        const int words = T / 4;                                   // uint32 per tile row
        for (int idx = lane; idx < T * words; idx += 32) {
            const unsigned v = *reinterpret_cast<const unsigned*>(base + static_cast<size_t>(idx / words) * W + (idx % words) * 4);
            atomicAdd(&s[warp][v & 255u], 1u);         atomicAdd(&s[warp][(v >> 8) & 255u], 1u);
            atomicAdd(&s[warp][(v >> 16) & 255u], 1u); atomicAdd(&s[warp][v >> 24], 1u);
        }
    }
    __syncwarp();
    if (tile < tiles) for (int q = lane; q < 256; q += 32) hist[static_cast<size_t>(tile) * 256 + q] = s[warp][q];
}


// ============================================================
// 6. CLAHE STEP: CLIP + REDISTRIBUTE + CDF -> LUT (block per tile)
// ============================================================
// Thread b holds bin b. limit = max(1, CLIP * T*T / 256). Excess above the
// limit is summed (block reduction), then excess/256 is added to every bin
// and the remainder to the first (excess % 256) bins. Inclusive scan over
// 256 bins (Hillis-Steele in shared memory) gives the CDF;
// LUT[b] = min(255, (cdf[b] * 255 + n/2) / n), n = T*T.

__device__ __forceinline__ void clip_cdf_lut(unsigned* s, uint8_t* __restrict__ lut, int n)
{
    __shared__ unsigned excess_sum;
    const int b = threadIdx.x;
    const unsigned limit = max(1u, static_cast<unsigned>(CLIP * n / 256.0f));
    if (b == 0) excess_sum = 0;
    __syncthreads();
    unsigned v = s[b];
    if (v > limit) { atomicAdd(&excess_sum, v - limit); v = limit; }
    __syncthreads();
    const unsigned ex = excess_sum;
    v += ex / 256 + (static_cast<unsigned>(b) < ex % 256 ? 1u : 0u);
    s[b] = v;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {                     // inclusive scan
        const unsigned add = b >= off ? s[b - off] : 0u;
        __syncthreads();
        s[b] += add;
        __syncthreads();
    }
    const unsigned cdf = s[b];
    lut[b] = static_cast<uint8_t>(min(255u, (cdf * 255u + static_cast<unsigned>(n) / 2) / static_cast<unsigned>(n)));
}

__global__ void __launch_bounds__(BLOCK)
c_lut_from_hist(const unsigned* __restrict__ hist, uint8_t* __restrict__ luts, int n)
{
    __shared__ unsigned s[256];
    s[threadIdx.x] = hist[static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x];
    __syncthreads();
    clip_cdf_lut(s, luts + static_cast<size_t>(blockIdx.x) * 256, n);
}


// ============================================================
// 7. FUSED: HISTOGRAM + CLIP + CDF + LUT
// ============================================================
// Definition: block per tile builds the histogram in shared memory (uint4
//   loads) and turns it into the LUT without writing the histogram out.
// Advantages: one launch instead of two; no 4 MB histogram round trip.

__global__ void __launch_bounds__(BLOCK)
c_fused_lut(const uint8_t* __restrict__ img, uint8_t* __restrict__ luts, int W, int T, int tilesX)
{
    __shared__ unsigned s[256];
    s[threadIdx.x] = 0;
    __syncthreads();
    tile_hist_shared<true>(img, s, W, T, blockIdx.x, tilesX);
    __syncthreads();
    clip_cdf_lut(s, luts + static_cast<size_t>(blockIdx.x) * 256, T * T);
}


// ============================================================
// CLAHE STEP: BILINEAR INTERPOLATION BETWEEN 4 TILE LUTS
// ============================================================
// Pixel (x, y) in tile coordinates: gx = (x + 0.5) / T - 0.5. The four
// nearest tile centers (clamped at the borders) each map the pixel value
// through their LUT; the results are blended with weights (1-wx, wx) x
// (1-wy, wy) and rounded. Thread per 4 pixels (uchar4 in, uchar4 out).

__host__ __device__ __forceinline__ int clampi(int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); }

__host__ __device__ __forceinline__ uint8_t clahe_pixel(const uint8_t* luts, int x, int y, uint8_t v, int T, int tilesX, int tilesY)
{
    const float gx = (x + 0.5f) / T - 0.5f, gy = (y + 0.5f) / T - 0.5f;
    const int x0 = static_cast<int>(floorf(gx)), y0 = static_cast<int>(floorf(gy));
    const float wx = gx - x0, wy = gy - y0;
    const int xa = clampi(x0, tilesX - 1), xb = clampi(x0 + 1, tilesX - 1);
    const int ya = clampi(y0, tilesY - 1), yb = clampi(y0 + 1, tilesY - 1);
    const float l00 = luts[(ya * tilesX + xa) * 256 + v], l01 = luts[(ya * tilesX + xb) * 256 + v];
    const float l10 = luts[(yb * tilesX + xa) * 256 + v], l11 = luts[(yb * tilesX + xb) * 256 + v];
    const float top = l00 + wx * (l01 - l00), bot = l10 + wx * (l11 - l10);
    return static_cast<uint8_t>(top + wy * (bot - top) + 0.5f);
}

__global__ void __launch_bounds__(BLOCK)
c_interpolate(const uint8_t* __restrict__ img, const uint8_t* __restrict__ luts, uint8_t* __restrict__ out,
              int W, int H, int T, int tilesX, int tilesY)
{
    const size_t i4 = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i4 >= static_cast<size_t>(W) * H / 4) return;
    const size_t i = i4 * 4;
    const int y = static_cast<int>(i / W), x = static_cast<int>(i % W);
    const uchar4 v = reinterpret_cast<const uchar4*>(img)[i4];
    uchar4 o;
    o.x = clahe_pixel(luts, x, y, v.x, T, tilesX, tilesY);
    o.y = clahe_pixel(luts, x + 1, y, v.y, T, tilesX, tilesY);
    o.z = clahe_pixel(luts, x + 2, y, v.z, T, tilesX, tilesY);
    o.w = clahe_pixel(luts, x + 3, y, v.w, T, tilesX, tilesY);
    reinterpret_cast<uchar4*>(out)[i4] = o;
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

// CPU reference: tile histograms, LUTs (same integer math), interpolated output
static void clahe_cpu(const std::vector<uint8_t>& img, int W, int H, int T,
                      std::vector<unsigned>& hist, std::vector<uint8_t>& luts, std::vector<uint8_t>& out)
{
    const int tx = W / T, ty = H / T, tiles = tx * ty, n = T * T;
    hist.assign(static_cast<size_t>(tiles) * 256, 0);
    luts.assign(static_cast<size_t>(tiles) * 256, 0);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) hist[static_cast<size_t>((y / T) * tx + x / T) * 256 + img[static_cast<size_t>(y) * W + x]]++;
    const unsigned limit = std::max(1u, static_cast<unsigned>(CLIP * n / 256.0f));
    for (int t = 0; t < tiles; ++t) {
        unsigned v[256], ex = 0;
        for (int b = 0; b < 256; ++b) { v[b] = hist[static_cast<size_t>(t) * 256 + b]; if (v[b] > limit) { ex += v[b] - limit; v[b] = limit; } }
        unsigned cdf = 0;
        for (int b = 0; b < 256; ++b) {
            cdf += v[b] + ex / 256 + (static_cast<unsigned>(b) < ex % 256 ? 1u : 0u);
            luts[static_cast<size_t>(t) * 256 + b] = static_cast<uint8_t>(std::min(255u, (cdf * 255u + n / 2) / n));
        }
    }
    out.resize(img.size());
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) out[static_cast<size_t>(y) * W + x] = clahe_pixel(luts.data(), x, y, img[static_cast<size_t>(y) * W + x], T, tx, ty);
}

int main()
{
    const int W = 4096, H = 4096;
    const size_t N = static_cast<size_t>(W) * H;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s. Image %d x %d, 256 bins per tile, clip limit %.1f x average.\n\n", prop.name, W, H, CLIP);

    // low-contrast image: a dark smooth scene with a narrow intensity range + mild noise
    std::vector<uint8_t> img(N);
    uint32_t s = 4242u;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            s = s * 1664525u + 1013904223u;
            const double v = 60.0 + 25.0 * std::sin(x * 0.0021) * std::cos(y * 0.0017) + 15.0 * std::sin((x - y) * 0.0009) + ((s >> 28) & 7);
            img[static_cast<size_t>(y) * W + x] = static_cast<uint8_t>(std::min(255.0, std::max(0.0, v)));
        }

    uint8_t *d_img, *d_luts, *d_out;
    unsigned* d_hist;
    const int maxTiles = (W / 32) * (H / 32);
    CUDA_CHECK(cudaMalloc(&d_img, N)); CUDA_CHECK(cudaMalloc(&d_out, N));
    CUDA_CHECK(cudaMalloc(&d_luts, static_cast<size_t>(maxTiles) * 256));
    CUDA_CHECK(cudaMalloc(&d_hist, static_cast<size_t>(maxTiles) * 256 * 4));
    CUDA_CHECK(cudaMemcpy(d_img, img.data(), N, cudaMemcpyHostToDevice));

    bool all_ok = true;
    // ---------------- per-tile histograms, T = 64 ----------------
    {
        const int T = 64, tilesX = W / T, tiles = tilesX * (H / T);
        std::vector<unsigned> ref, got(static_cast<size_t>(tiles) * 256);
        std::vector<uint8_t> rl, ro;
        clahe_cpu(img, W, H, T, ref, rl, ro);
        size_t cub_bytes = 0;
        CUDA_CHECK(cub::DeviceHistogram::HistogramEven(nullptr, cub_bytes, d_img, d_hist, 257, 0, 256, T, T, static_cast<size_t>(W)));
        void* d_cub = nullptr;
        CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));
        const std::vector<std::pair<const char*, std::function<void()>>> st = {
            {"1. One thread per tile", [&]() { CUDA_CHECK(cudaMemsetAsync(d_hist, 0, static_cast<size_t>(tiles) * 1024)); t_thread_per_tile<<<(tiles + 127) / 128, 128>>>(d_img, d_hist, W, T, tilesX, tiles); }},
            {"2. Block per tile, byte loads", [&]() { t_block_per_tile<false><<<tiles, BLOCK>>>(d_img, d_hist, W, T, tilesX); }},
            {"3. Warp per tile (8 tiles / block)", [&]() { t_warp_per_tile<<<(tiles + WARPS - 1) / WARPS, BLOCK>>>(d_img, d_hist, W, T, tilesX, tiles); }},
            {"4. Block per tile, uint4 loads", [&]() { t_block_per_tile<true><<<tiles, BLOCK>>>(d_img, d_hist, W, T, tilesX); }},
            {"5. CUB HistogramEven, one call per tile", [&]() {
                for (int t = 0; t < tiles; ++t) {
                    size_t b = cub_bytes;
                    const uint8_t* tile_ptr = d_img + static_cast<size_t>(t / tilesX) * T * W + static_cast<size_t>(t % tilesX) * T;
                    CUDA_CHECK(cub::DeviceHistogram::HistogramEven(d_cub, b, tile_ptr, d_hist + static_cast<size_t>(t) * 256, 257, 0, 256, T, T, static_cast<size_t>(W)));
                } }},
        };
        std::printf("Per-tile histograms, T = %d (%d tiles)\n", T, tiles);
        std::printf("  %-42s %10s %10s %8s\n", "Strategy", "ms", "GB/s", "exact");
        std::printf("  %s\n", std::string(74, '-').c_str());
        for (const auto& [name, run] : st) {
            run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_hist, got.size() * 4, cudaMemcpyDeviceToHost));
            const bool ok = got == ref;
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-42s %10.3f %10.1f %8s\n", name, ms, N / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
        }
        CUDA_CHECK(cudaFree(d_cub));
    }

    // ---------------- CLAHE: separate vs fused, tile-size sweep ----------------
    std::printf("\nCLAHE end to end (output compared with CPU, tolerance +-1 for float rounding)\n");
    std::printf("  %-6s %-36s %10s %10s %12s %8s\n", "T", "Pipeline", "ms", "Gpix/s", "max |diff|", "ok");
    std::printf("  %s\n", std::string(88, '-').c_str());
    for (int T : {32, 64, 128}) {
        const int tilesX = W / T, tilesY = H / T, tiles = tilesX * tilesY;
        std::vector<unsigned> rh;
        std::vector<uint8_t> rl, ro, go(N), gl(static_cast<size_t>(tiles) * 256);
        clahe_cpu(img, W, H, T, rh, rl, ro);
        const unsigned gI = static_cast<unsigned>((N / 4 + BLOCK - 1) / BLOCK);
        auto separate = [&]() {
            t_block_per_tile<true><<<tiles, BLOCK>>>(d_img, d_hist, W, T, tilesX);
            c_lut_from_hist<<<tiles, BLOCK>>>(d_hist, d_luts, T * T);
            c_interpolate<<<gI, BLOCK>>>(d_img, d_luts, d_out, W, H, T, tilesX, tilesY);
        };
        auto fused = [&]() {
            c_fused_lut<<<tiles, BLOCK>>>(d_img, d_luts, W, T, tilesX);
            c_interpolate<<<gI, BLOCK>>>(d_img, d_luts, d_out, W, H, T, tilesX, tilesY);
        };
        const std::vector<std::pair<const char*, std::function<void()>>> pipes = {
            {"6. Separate (hist -> LUT -> interp)", separate}, {"7. Fused (hist+LUT -> interp)", fused}};
        for (const auto& [name, run] : pipes) {
            if (T != 64 && name[0] == '6') continue;               // sweep only the fused pipeline
            run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(gl.data(), d_luts, gl.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(go.data(), d_out, N, cudaMemcpyDeviceToHost));
            int maxd = 0;
            for (size_t i = 0; i < N; ++i) maxd = std::max(maxd, std::abs(static_cast<int>(go[i]) - static_cast<int>(ro[i])));
            const bool ok = gl == rl && maxd <= 1;
            all_ok = all_ok && ok;
            const float ms = benchmark(run);
            std::printf("  %-6d %-36s %10.3f %10.2f %12d %8s\n", T, name, ms, N / (ms * 1e-3) / 1e9, maxd, ok ? "yes" : "NO");
        }
    }
    {
        int lo = 255, hi = 0, olo = 255, ohi = 0;
        std::vector<uint8_t> go(N);
        CUDA_CHECK(cudaMemcpy(go.data(), d_out, N, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < N; ++i) { lo = std::min<int>(lo, img[i]); hi = std::max<int>(hi, img[i]); olo = std::min<int>(olo, go[i]); ohi = std::max<int>(ohi, go[i]); }
        std::printf("\n  Contrast: input range [%d, %d] -> CLAHE output range [%d, %d]\n", lo, hi, olo, ohi);
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_img), static_cast<void*>(d_out), static_cast<void*>(d_luts), static_cast<void*>(d_hist)}) CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — BATCHED HISTOGRAMS + CLAHE
// ============================================================================
//
//  #  | Strategy                   | Owner of a histogram | Global atomics | Launches | Use when
//  ---+----------------------------+----------------------+----------------+----------+------------------------------
//  1  | thread per tile            | 1 thread             | none           | 1        | never (uncoalesced, few threads)
//  2  | block per tile, bytes      | 1 block              | none           | 1        | tiles not multiple of 16 wide
//  3  | warp per tile              | 1 warp               | none           | 1        | many small tiles (<= 32 x 32)
//  4  | block per tile, uint4      | 1 block              | none           | 1        | DEFAULT
//  5  | CUB per tile               | library              | —              | #tiles   | never in a loop: launch-bound
//  6  | CLAHE separate             | block                | none           | 3        | when the histograms are needed too
//  7  | CLAHE fused                | block                | none           | 2        | DEFAULT CLAHE
//  8  | tile-size sweep            | —                    | —              | —        | larger tiles: fewer, longer blocks
//
//  THE LESSONS:
//    1. One owner per histogram = no atomics across blocks and no merge.
//    2. Batch small problems into ONE launch; a launch per item is overhead-bound.
//    3. Fuse the consumer (clip/CDF/LUT) while the histogram is still in shared memory.
// ============================================================================
