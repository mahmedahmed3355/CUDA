// ============================================================================
//  MULTI-CHANNEL (RGB) HISTOGRAM — OPTIMIZATION STRATEGIES
// ============================================================================
//  Input: N pixels, RGBA8 interleaved (one uchar4 per pixel, alpha ignored).
//  Output: hist[c][v] for c in {R, G, B}, v in 0..255  (3 x 256 bins).
//
//  What is NEW vs the basic histogram:
//    1. SEVERAL HISTOGRAMS FROM ONE INPUT: computing them in one pass reads
//       the image once instead of three times.
//    2. INTERLEAVED DATA: each pixel is 4 bytes, the 4th (alpha) is read but
//       unused (25% of the traffic wasted). A PLANAR layout (R plane, G
//       plane, B plane) reads only what is needed.
//    3. The private histograms are 3x larger (3 KB per copy): per-warp copies
//       use 24 KB of shared memory per block.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_rgb_optimized.cu -o hist_rgb
//  Run:     ./hist_rgb
//
//  Strategy list:
//   BASIC
//     1. One thread, sequential
//     2. Global atomics: 3 atomics per pixel
//     3. Three passes: one channel per launch, privatized (reads the image 3 times)
//     4. One pass, privatized 3 x 256 bins per block
//   ADVANCED
//     5. Per-warp sub-histograms (8 copies of 3 x 256)
//     6. + uint4 loads: 4 pixels per load
//     7. Warp aggregation per channel (__match_any_sync, one atomic per value group)
//     8. Planar input layout (3 planes), 16 pixels per uint4 per plane: 25% fewer bytes
//     9. CUB DeviceHistogram::MultiHistogramEven<4, 3>
//   COMBINED
//    10. Image sweep: smooth photo-like image / uniform noise / solid colour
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

constexpr int BINS  = 256;
constexpr int CH    = 3;
constexpr int BLOCK = 256;
constexpr int WARPS = BLOCK / 32;
constexpr unsigned FULL_MASK = 0xffffffffu;

// Merge a block's private copies (ncopy x 3 x 256) into the global histogram.
__device__ __forceinline__ void merge_copies(const unsigned* s, int ncopy, unsigned* __restrict__ hist)
{
    for (int b = threadIdx.x; b < CH * BINS; b += BLOCK) {
        unsigned c = 0;
        for (int w = 0; w < ncopy; ++w) c += s[w * CH * BINS + b];
        if (c) atomicAdd(&hist[b], c);
    }
}


// ============================================================
// 1. SEQUENTIAL   (reference)
// ============================================================

__global__ void rgb_sequential(const uchar4* __restrict__ px, unsigned* __restrict__ hist, size_t n)
{
    for (size_t i = 0; i < n; ++i) { const uchar4 p = px[i]; hist[p.x]++; hist[BINS + p.y]++; hist[2 * BINS + p.z]++; }
}


// ============================================================
// 2. GLOBAL ATOMICS
// ============================================================
// Definition: thread per pixel, 3 global atomics. Idea: simplest.
// Disadvantages: 3N global atomics; solid colours serialize completely.

__global__ void __launch_bounds__(BLOCK)
rgb_global(const uchar4* __restrict__ px, unsigned* __restrict__ hist, size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= n) return;
    const uchar4 p = px[i];
    atomicAdd(&hist[p.x], 1u); atomicAdd(&hist[BINS + p.y], 1u); atomicAdd(&hist[2 * BINS + p.z], 1u);
}


// ============================================================
// 3. THREE PASSES (one channel per launch)
// ============================================================
// Definition: the basic privatized kernel run 3 times, each reading one byte
//   of every pixel (stride 4).
// Idea: reuse a single-channel kernel ("one op per kernel").
// Disadvantages: the image is read 3 times; each pass loads whole 32-byte
//   sectors to use one byte in four -> about 12 bytes moved per pixel.

__global__ void __launch_bounds__(BLOCK)
rgb_one_channel(const uchar4* __restrict__ px, unsigned* __restrict__ hist, size_t n, int c)
{
    __shared__ unsigned s[BINS];
    s[threadIdx.x] = 0;
    __syncthreads();
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(px);
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK)
        atomicAdd(&s[bytes[4 * i + c]], 1u);
    __syncthreads();
    if (s[threadIdx.x]) atomicAdd(&hist[c * BINS + threadIdx.x], s[threadIdx.x]);
}


// ============================================================
// 4 / 5 / 6. ONE PASS, PRIVATIZED (block copy / per-warp copies / + uint4)
// ============================================================
// Definition: each block keeps 3 x 256 bins (COPIES = 1) or one 3 x 256 set
//   per warp (COPIES = 8, 24 KB); VEC loads a uint4 = 4 pixels per thread.
// Idea: one read of the image for all three histograms; contention limited
//   to a block (4) or a warp (5, 6); 16-byte loads (6).
// Advantages: 4 bytes per pixel of traffic, cheap shared atomics.
// Disadvantages: per-warp copies need 24 KB (lower occupancy); alpha is still read.

template <int COPIES, bool VEC>
__global__ void __launch_bounds__(BLOCK)
rgb_private(const uchar4* __restrict__ px, unsigned* __restrict__ hist, size_t n)
{
    __shared__ unsigned s[COPIES * CH * BINS];
    for (int q = threadIdx.x; q < COPIES * CH * BINS; q += BLOCK) s[q] = 0;
    __syncthreads();
    unsigned* mine = s + (COPIES > 1 ? (threadIdx.x >> 5) : 0) * CH * BINS;
    const size_t stride = static_cast<size_t>(gridDim.x) * BLOCK;
    if (VEC) {
        const uint4* p4 = reinterpret_cast<const uint4*>(px);
        const size_t n4 = n / 4;
        for (size_t v = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; v < n4; v += stride) {
            const uint4 q = p4[v];
            const unsigned w[4] = {q.x, q.y, q.z, q.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                atomicAdd(&mine[w[k] & 255u], 1u);
                atomicAdd(&mine[BINS + ((w[k] >> 8) & 255u)], 1u);
                atomicAdd(&mine[2 * BINS + ((w[k] >> 16) & 255u)], 1u);
            }
        }
        if (blockIdx.x == 0)
            for (size_t i = n4 * 4 + threadIdx.x; i < n; i += BLOCK) {
                const uchar4 p = px[i];
                atomicAdd(&mine[p.x], 1u); atomicAdd(&mine[BINS + p.y], 1u); atomicAdd(&mine[2 * BINS + p.z], 1u);
            }
    } else {
        for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += stride) {
            const uchar4 p = px[i];
            atomicAdd(&mine[p.x], 1u); atomicAdd(&mine[BINS + p.y], 1u); atomicAdd(&mine[2 * BINS + p.z], 1u);
        }
    }
    __syncthreads();
    merge_copies(s, COPIES, hist);
}


// ============================================================
// 7. WARP AGGREGATION PER CHANNEL
// ============================================================
// Definition: per channel, __match_any_sync finds lanes with the same value;
//   one lane per group adds the group size.
// Idea: solid regions (sky, background) put all 32 lanes on one bin per
//   channel: 96 atomics become 3.
// Disadvantages: 3 match instructions per pixel even when values differ.

__global__ void __launch_bounds__(BLOCK)
rgb_warp_agg(const uchar4* __restrict__ px, unsigned* __restrict__ hist, size_t n)
{
    __shared__ unsigned s[CH * BINS];
    for (int q = threadIdx.x; q < CH * BINS; q += BLOCK) s[q] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (size_t i0 = static_cast<size_t>(blockIdx.x) * BLOCK + warp * 32; i0 < n; i0 += static_cast<size_t>(gridDim.x) * BLOCK) {
        const size_t i = i0 + lane;
        const bool valid = i < n;
        const uchar4 p = valid ? px[i] : make_uchar4(0, 0, 0, 0);
        const int key[CH] = {valid ? p.x : BINS, valid ? p.y : BINS, valid ? p.z : BINS};
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            const unsigned peers = __match_any_sync(FULL_MASK, key[c]);
            if (valid && lane == __ffs(static_cast<int>(peers)) - 1) atomicAdd(&s[c * BINS + key[c]], static_cast<unsigned>(__popc(peers)));
        }
    }
    __syncthreads();
    merge_copies(s, 1, hist);
}


// ============================================================
// 8. PLANAR LAYOUT (R plane, G plane, B plane)
// ============================================================
// Definition: the same image stored as three contiguous byte planes.
// Idea: each uint4 holds 16 values of ONE channel: no alpha bytes are read
//   (3 bytes per pixel instead of 4) and every load is fully used.
// What it does: per-warp copies, one uint4 per plane per iteration (48 values).
// Advantages: 25% less traffic. Disadvantages: needs the planar layout
//   (decoders and DL pipelines often produce it: CHW tensors).

__global__ void __launch_bounds__(BLOCK)
rgb_planar(const uint8_t* __restrict__ planes, unsigned* __restrict__ hist, size_t n)
{
    __shared__ unsigned s[WARPS * CH * BINS];
    for (int q = threadIdx.x; q < WARPS * CH * BINS; q += BLOCK) s[q] = 0;
    __syncthreads();
    unsigned* mine = s + (threadIdx.x >> 5) * CH * BINS;
    const size_t n16 = n / 16;
    for (size_t v = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; v < n16; v += static_cast<size_t>(gridDim.x) * BLOCK) {
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            const uint4 q = reinterpret_cast<const uint4*>(planes + c * n)[v];
            const unsigned w[4] = {q.x, q.y, q.z, q.w};
            #pragma unroll
            for (int k = 0; k < 16; ++k) atomicAdd(&mine[c * BINS + ((w[k >> 2] >> (8 * (k & 3))) & 255u)], 1u);
        }
    }
    if (blockIdx.x == 0)
        for (size_t i = n16 * 16 + threadIdx.x; i < n; i += BLOCK)
            for (int c = 0; c < CH; ++c) atomicAdd(&mine[c * BINS + planes[c * n + i]], 1u);
    __syncthreads();
    merge_copies(s, WARPS, hist);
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

template <typename Kernel>
static int grid_for(Kernel k, int numSMs)
{
    int per = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k, BLOCK, 0));
    return std::max(1, per * numSMs);
}

int main()
{
    const int W = 4096, H = 4096;
    const size_t N = static_cast<size_t>(W) * H;                  // 16M pixels, 64 MB as RGBA

    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s. %d x %d RGBA image. GB/s = bytes the layout must read (4 B/px RGBA, 3 B/px planar) / time.\n\n",
                prop.name, W, H);

    const char* names[3] = {"smooth photo", "uniform noise", "solid colour"};
    std::vector<uchar4> img[3];
    std::vector<uint8_t> planar[3];
    std::vector<unsigned> ref[3];
    uint32_t s = 99u;
    for (int k = 0; k < 3; ++k) {
        img[k].resize(N); planar[k].resize(3 * N); ref[k].assign(CH * BINS, 0);
        for (size_t i = 0; i < N; ++i) {
            s = s * 1664525u + 1013904223u;
            const int x = static_cast<int>(i % W), y = static_cast<int>(i / W);
            uint8_t r, g, b;
            if (k == 0) {
                r = static_cast<uint8_t>(128 + 100 * std::sin(x / 300.0));
                g = static_cast<uint8_t>(128 + 100 * std::cos(y / 400.0));
                b = static_cast<uint8_t>((x + y) / 64 % 256);
            } else if (k == 1) { r = s >> 24; g = (s >> 16) & 255; b = (s >> 8) & 255; }
            else { r = 30; g = 144; b = 255; }
            img[k][i] = make_uchar4(r, g, b, 255);
            planar[k][i] = r; planar[k][N + i] = g; planar[k][2 * N + i] = b;
            ref[k][r]++; ref[k][BINS + g]++; ref[k][2 * BINS + b]++;
        }
    }

    uchar4* d_px;
    uint8_t* d_planar;
    unsigned* d_hist;
    CUDA_CHECK(cudaMalloc(&d_px, N * sizeof(uchar4)));
    CUDA_CHECK(cudaMalloc(&d_planar, 3 * N));
    CUDA_CHECK(cudaMalloc(&d_hist, CH * BINS * sizeof(unsigned)));

    // CUB: 4 channels in the input, 3 active
    unsigned* d_hc[3] = {d_hist, d_hist + BINS, d_hist + 2 * BINS};
    int levels[3] = {BINS + 1, BINS + 1, BINS + 1}, lower[3] = {0, 0, 0}, upper[3] = {BINS, BINS, BINS};
    size_t cub_bytes = 0;
    CUDA_CHECK((cub::DeviceHistogram::MultiHistogramEven<4, 3>(nullptr, cub_bytes, reinterpret_cast<const unsigned char*>(d_px),
                                                              d_hc, levels, lower, upper, static_cast<int>(N))));
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    const unsigned g1 = static_cast<unsigned>((N + BLOCK - 1) / BLOCK);
    const int gOne = grid_for(rgb_one_channel, numSMs), gP1 = grid_for(rgb_private<1, false>, numSMs);
    const int gPW = grid_for(rgb_private<WARPS, false>, numSMs), gPV = grid_for(rgb_private<WARPS, true>, numSMs);
    const int gAgg = grid_for(rgb_warp_agg, numSMs), gPl = grid_for(rgb_planar, numSMs);
    auto zero = [&]() { CUDA_CHECK(cudaMemsetAsync(d_hist, 0, CH * BINS * sizeof(unsigned))); };

    struct Strategy { const char* name; bool planar; std::function<void()> run; };
    const std::vector<Strategy> st = {
        {"1. One thread, sequential",            false, [&]() { zero(); rgb_sequential<<<1, 1>>>(d_px, d_hist, N); }},
        {"2. Global atomics (3 per pixel)",      false, [&]() { zero(); rgb_global<<<g1, BLOCK>>>(d_px, d_hist, N); }},
        {"3. Three passes, one per channel",     false, [&]() { zero(); for (int c = 0; c < CH; ++c) rgb_one_channel<<<gOne, BLOCK>>>(d_px, d_hist, N, c); }},
        {"4. One pass, 3x256 per block",         false, [&]() { zero(); rgb_private<1, false><<<gP1, BLOCK>>>(d_px, d_hist, N); }},
        {"5. Per-warp copies (24 KB)",           false, [&]() { zero(); rgb_private<WARPS, false><<<gPW, BLOCK>>>(d_px, d_hist, N); }},
        {"6. + uint4 (4 pixels per load)",       false, [&]() { zero(); rgb_private<WARPS, true><<<gPV, BLOCK>>>(d_px, d_hist, N); }},
        {"7. Warp aggregation per channel",      false, [&]() { zero(); rgb_warp_agg<<<gAgg, BLOCK>>>(d_px, d_hist, N); }},
        {"8. Planar layout, 16 px per load",     true,  [&]() { zero(); rgb_planar<<<gPl, BLOCK>>>(d_planar, d_hist, N); }},
        {"9. CUB MultiHistogramEven<4,3>",       false, [&]() { zero(); size_t b = cub_bytes; CUDA_CHECK((cub::DeviceHistogram::MultiHistogramEven<4, 3>(d_cub, b,
                                                   reinterpret_cast<const unsigned char*>(d_px), d_hc, levels, lower, upper, static_cast<int>(N)))); }},
    };

    bool all_ok = true;
    std::vector<unsigned> got(CH * BINS);
    std::printf("%-40s", "Strategy");
    for (int k = 0; k < 3; ++k) std::printf(" | %-24s", names[k]);
    std::printf("\n%s\n", std::string(122, '-').c_str());
    for (const Strategy& x : st) {
        std::printf("%-40s", x.name);
        for (int k = 0; k < 3; ++k) {
            CUDA_CHECK(cudaMemcpy(d_px, img[k].data(), N * sizeof(uchar4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_planar, planar[k].data(), 3 * N, cudaMemcpyHostToDevice));
            x.run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_hist, CH * BINS * sizeof(unsigned), cudaMemcpyDeviceToHost));
            const bool ok = got == ref[k];
            all_ok = all_ok && ok;
            const float ms = benchmark(x.run);
            const double bytes = (x.planar ? 3.0 : 4.0) * N;
            std::printf(" | %8.3f ms %7.1f GB/s %s", ms, bytes / (ms * 1e-3) / 1e9, ok ? "OK" : "!!");
        }
        std::printf("\n");
    }
    std::printf("\n10. Columns = image sweep: the solid colour is the contention worst case.\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUDA_CHECK(cudaFree(d_px)); CUDA_CHECK(cudaFree(d_planar)); CUDA_CHECK(cudaFree(d_hist)); CUDA_CHECK(cudaFree(d_cub));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — RGB HISTOGRAM
// ============================================================================
//
//  #  | Strategy                 | Image reads | Bytes / pixel | Private copies     | Use when
//  ---+--------------------------+-------------+---------------+--------------------+-----------------------------
//  1  | sequential               | 1           | 4             | —                  | reference
//  2  | global atomics           | 1           | 4             | none               | never
//  3  | three passes             | 3           | ~12           | block              | never (shows the cost)
//  4  | one pass, block copy     | 1           | 4             | block, 3 KB        | baseline
//  5  | per-warp copies          | 1           | 4             | warp, 24 KB        | low-entropy images
//  6  | + uint4                  | 1           | 4             | warp, 24 KB        | DEFAULT for RGBA
//  7  | warp aggregation         | 1           | 4             | block              | large solid regions
//  8  | planar layout            | 1           | 3             | warp, 24 KB        | CHW / planar data
//  9  | CUB MultiHistogramEven   | 1           | 4             | library            | production
//  10 | image sweep              | —           | —             | —                  | test the worst case
//
//  THE LESSONS:
//    1. Several histograms of one input: compute them in ONE pass.
//    2. Layout decides the bytes: planar data skips the unused channel.
//    3. Private copies grow with the number of histograms: watch shared memory and occupancy.
// ============================================================================
