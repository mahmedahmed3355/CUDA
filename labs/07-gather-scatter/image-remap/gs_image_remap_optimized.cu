// ============================================================================
//  IMAGE REMAP / GEOMETRIC WARP (GATHER WITH INTERPOLATION) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Rotation, scaling, perspective correction, lens undistortion, data
//  augmentation, optical-flow warping: every output pixel computes WHERE in
//  the source it comes from and GATHERS (interpolates) there:
//      out(x, y) = bilinear(src, T(x, y))
//  Here T = rotation by 17 degrees + scale 1.1 about the image center,
//  4096 x 4096 float image, zero outside the source (border).
//
//  The gather is irregular but SPATIALLY COHERENT: neighbouring output
//  pixels read neighbouring source pixels along a rotated direction. The
//  optimizations exploit that coherence: 2D thread blocks, caches, texture
//  hardware, and staging the source footprint of an output tile in shared
//  memory.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo gs_image_remap_optimized.cu -o gs_remap
//  Run:     ./gs_remap
//
//  Strategy list:
//   BASIC
//     1. Nearest neighbour, global loads (1 gather per pixel, no interpolation)
//     2. Software bilinear, global loads, 1D blocks of 256 pixels along a row
//     3. Software bilinear, 2D blocks 16 x 16 (+ __ldg read-only path)
//   ADVANCED
//     4. Texture object with HARDWARE bilinear filtering + border addressing (1 fetch per pixel)
//     5. Shared-memory staging: the block loads the source bounding box of its 16 x 16 output
//        tile (coalesced), then interpolates from shared memory
//     6. Precomputed coordinate maps (cv::remap style: mapx/mapy arrays) instead of computing T on the fly
//   COMBINED
//     7. Accuracy: software bilinear is bit-identical across 2/3/5/6; the texture unit uses
//        9-bit fixed-point weights (error ~ 1/256 of the local contrast)
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

constexpr int W = 4096, H = 4096;
constexpr int TX = 16, TY = 16;                 // 2D output tile
constexpr int SRC_TILE = 48;                    // max source footprint per tile side (rotation + scale <= 1.25)

#ifdef __CUDA_ARCH__
#define FMA(a, b, c) __fmaf_rn((a), (b), (c))
#else
#define FMA(a, b, c) std::fma((a), (b), (c))
#endif

struct Affine { float a, b, c, d, cx, cy; };    // src = [a b; c d] * (p - center) + center

// source coordinate (texel space: pixel i covers [i, i+1), center at i + 0.5)
__host__ __device__ __forceinline__ void map_point(const Affine& m, int x, int y, float& u, float& v)
{
    const float px = (x + 0.5f) - m.cx, py = (y + 0.5f) - m.cy;
    u = FMA(m.a, px, FMA(m.b, py, m.cx));
    v = FMA(m.c, px, FMA(m.d, py, m.cy));
}

// one fixed formula, used by every software strategy and the CPU reference
template <typename Fetch>
__host__ __device__ __forceinline__ float bilinear(float u, float v, Fetch at)
{
    const float fx = u - 0.5f, fy = v - 0.5f;
    const float x0f = floorf(fx), y0f = floorf(fy);
    const int x0 = static_cast<int>(x0f), y0 = static_cast<int>(y0f);
    const float ax = fx - x0f, ay = fy - y0f;
    const float p00 = at(x0, y0), p10 = at(x0 + 1, y0), p01 = at(x0, y0 + 1), p11 = at(x0 + 1, y0 + 1);
    const float top = FMA(ax, p10 - p00, p00), bot = FMA(ax, p11 - p01, p01);
    return FMA(ay, bot - top, top);
}

__host__ __device__ __forceinline__ bool inside(int x, int y) { return x >= 0 && x < W && y >= 0 && y < H; }


// ============================================================
// 1. NEAREST NEIGHBOUR
// ============================================================
// Definition: out = src[floor(v)][floor(u)] (0 outside).
// Idea: the cheapest gather: one load, no arithmetic. Lower bound for
//   time, but blocky results (aliasing) — the quality baseline.

__global__ void r_nearest(const float* __restrict__ src, float* __restrict__ out, Affine m)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float u, v;
    map_point(m, x, y, u, v);
    const int sx = static_cast<int>(floorf(u)), sy = static_cast<int>(floorf(v));
    out[static_cast<size_t>(y) * W + x] = inside(sx, sy) ? src[static_cast<size_t>(sy) * W + sx] : 0.0f;
}


// ============================================================
// 2 / 3. SOFTWARE BILINEAR (block shape decides cache locality)
// ============================================================
// Definition: 4 gathers + 3 interpolation FMAs per pixel.
// 2: launched with 256 x 1 blocks: a block covers 256 pixels of one output
//    row, which map to a long DIAGONAL line through ~80 source rows ->
//    little reuse of cache lines between neighbouring threads.
// 3: launched with 16 x 16 blocks: a block covers a compact square whose
//    source footprint is a compact rotated square -> neighbouring threads
//    share cache lines (and each pixel's 4 taps overlap its neighbours').
//    The same kernel body: only the launch shape changes.

__global__ void r_bilinear(const float* __restrict__ src, float* __restrict__ out, Affine m)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float u, v;
    map_point(m, x, y, u, v);
    out[static_cast<size_t>(y) * W + x] = bilinear(u, v, [&](int sx, int sy) {
        return inside(sx, sy) ? __ldg(&src[static_cast<size_t>(sy) * W + sx]) : 0.0f;
    });
}


// ============================================================
// 4. TEXTURE OBJECT, HARDWARE BILINEAR
// ============================================================
// Definition: the image is bound to a texture object (pitched 2D, linear
//   filtering, border addressing). tex2D<float>(tex, u, v) returns the
//   bilinear interpolation computed by the TEXTURE UNIT.
// Idea: one instruction fetches the 2x2 footprint through the texture
//   cache (optimized for 2D locality) and interpolates for free.
// Advantages: fewest instructions; border handling in hardware.
// Disadvantages: interpolation weights have only 8 fractional bits ->
//   not bit-exact; texture setup code; float/half/8-bit formats only.

__global__ void r_texture(cudaTextureObject_t tex, float* __restrict__ out, Affine m)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float u, v;
    map_point(m, x, y, u, v);
    out[static_cast<size_t>(y) * W + x] = tex2D<float>(tex, u, v);
}


// ============================================================
// 5. SHARED-MEMORY STAGING OF THE SOURCE FOOTPRINT
// ============================================================
// Definition: the block maps the 4 corners of its 16 x 16 output tile,
//   takes the bounding box of their bilinear footprints (at most 48 x 48),
//   loads it into shared memory with coalesced row reads (0 outside), then
//   every thread interpolates from shared memory with the same formula.
// Idea: turn 1,024 scattered global loads per tile into ~1,000-2,000
//   coalesced loads of a compact box, then serve the 4 taps from on-chip.
// Advantages: bit-identical to software bilinear; robust when caches are
//   small. Disadvantages: only for maps with bounded local scaling (affine,
//   mild distortion); box padding loads unused pixels; block-wide sync.

__global__ void __launch_bounds__(TX * TY)
r_shared_tile(const float* __restrict__ src, float* __restrict__ out, Affine m)
{
    __shared__ float tile[SRC_TILE][SRC_TILE + 1];
    __shared__ int box_x0, box_y0;
    const int x = blockIdx.x * TX + threadIdx.x, y = blockIdx.y * TY + threadIdx.y;
    const int tid = threadIdx.y * TX + threadIdx.x;
    if (tid == 0) {
        float minu = 1e30f, minv = 1e30f;
        for (int k = 0; k < 4; ++k) {
            float u, v;
            map_point(m, blockIdx.x * TX + (k & 1) * (TX - 1), blockIdx.y * TY + (k >> 1) * (TY - 1), u, v);
            minu = fminf(minu, u); minv = fminf(minv, v);
        }
        box_x0 = static_cast<int>(floorf(minu - 0.5f)) - 1;       // -1: safety margin for rounding
        box_y0 = static_cast<int>(floorf(minv - 0.5f)) - 1;
    }
    __syncthreads();
    const int bx = box_x0, by = box_y0;
    for (int k = tid; k < SRC_TILE * SRC_TILE; k += TX * TY) {
        const int r = k / SRC_TILE, c = k % SRC_TILE, sx = bx + c, sy = by + r;
        tile[r][c] = inside(sx, sy) ? __ldg(&src[static_cast<size_t>(sy) * W + sx]) : 0.0f;
    }
    __syncthreads();
    if (x >= W || y >= H) return;
    float u, v;
    map_point(m, x, y, u, v);
    out[static_cast<size_t>(y) * W + x] = bilinear(u, v, [&](int sx, int sy) {
        const int c = sx - bx, r = sy - by;
        if (c >= 0 && c < SRC_TILE && r >= 0 && r < SRC_TILE) return tile[r][c];
        return inside(sx, sy) ? __ldg(&src[static_cast<size_t>(sy) * W + sx]) : 0.0f;   // never taken for this map
    });
}


// ============================================================
// 6. PRECOMPUTED COORDINATE MAPS (cv::remap)
// ============================================================
// Definition: mapx/mapy hold the source coordinate of every output pixel
//   (computed once with the same formula); the warp kernel reads them.
// Idea: supports ANY mapping (lens models, flow fields, LUT-based
//   undistortion) with one kernel.
// Advantages: generality. Disadvantages: +8 bytes read per pixel (often
//   more than the image itself for float maps); on-the-fly math is free
//   when T is analytic. Use 16-bit fixed-point maps to halve the cost.

__global__ void r_make_maps(float* __restrict__ mx, float* __restrict__ my, Affine m)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float u, v;
    map_point(m, x, y, u, v);
    mx[static_cast<size_t>(y) * W + x] = u;
    my[static_cast<size_t>(y) * W + x] = v;
}

__global__ void r_remap_maps(const float* __restrict__ src, const float* __restrict__ mx, const float* __restrict__ my, float* __restrict__ out)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t i = static_cast<size_t>(y) * W + x;
    out[i] = bilinear(mx[i], my[i], [&](int sx, int sy) {
        return inside(sx, sy) ? __ldg(&src[static_cast<size_t>(sy) * W + sx]) : 0.0f;
    });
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

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s. %d x %d float image, rotation 17 deg + scale 1.1, bilinear, zero border.\n\n", prop.name, W, H);

    // source: smooth pattern + fine texture, values in [0, 1]
    std::vector<float> hsrc(static_cast<size_t>(W) * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            hsrc[static_cast<size_t>(y) * W + x] = static_cast<float>(0.5 + 0.3 * std::sin(x * 0.01) * std::cos(y * 0.013) + 0.2 * std::sin((x * 7 + y * 3) * 0.05));
    const double ang = 17.0 * 3.14159265358979 / 180.0, sc = 1.1;
    // inverse map: output -> source (rotate by -ang, scale 1/sc)
    const Affine m = {static_cast<float>(std::cos(ang) / sc), static_cast<float>(std::sin(ang) / sc),
                      static_cast<float>(-std::sin(ang) / sc), static_cast<float>(std::cos(ang) / sc), W / 2.0f, H / 2.0f};

    // CPU references
    auto at = [&](int sx, int sy) { return inside(sx, sy) ? hsrc[static_cast<size_t>(sy) * W + sx] : 0.0f; };
    std::vector<float> ref_bl(hsrc.size()), ref_nn(hsrc.size());
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float u, v;
            map_point(m, x, y, u, v);
            ref_bl[static_cast<size_t>(y) * W + x] = bilinear(u, v, at);
            ref_nn[static_cast<size_t>(y) * W + x] = at(static_cast<int>(std::floor(u)), static_cast<int>(std::floor(v)));
        }

    float *d_src, *d_out, *d_mx, *d_my, *d_pitched;
    size_t pitch = 0;
    const size_t bytes = hsrc.size() * 4;
    CUDA_CHECK(cudaMalloc(&d_src, bytes)); CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMalloc(&d_mx, bytes)); CUDA_CHECK(cudaMalloc(&d_my, bytes));
    CUDA_CHECK(cudaMemcpy(d_src, hsrc.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMallocPitch(reinterpret_cast<void**>(&d_pitched), &pitch, W * sizeof(float), H));
    CUDA_CHECK(cudaMemcpy2D(d_pitched, pitch, hsrc.data(), W * sizeof(float), W * sizeof(float), H, cudaMemcpyHostToDevice));
    cudaResourceDesc res{};
    res.resType = cudaResourceTypePitch2D;
    res.res.pitch2D.devPtr = d_pitched;
    res.res.pitch2D.desc = cudaCreateChannelDesc<float>();
    res.res.pitch2D.width = W; res.res.pitch2D.height = H; res.res.pitch2D.pitchInBytes = pitch;
    cudaTextureDesc td{};
    td.addressMode[0] = cudaAddressModeBorder; td.addressMode[1] = cudaAddressModeBorder;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeElementType;
    td.normalizedCoords = 0;
    cudaTextureObject_t tex = 0;
    CUDA_CHECK(cudaCreateTextureObject(&tex, &res, &td, nullptr));

    const dim3 b1(256, 1), g1((W + 255) / 256, H), b2(TX, TY), g2((W + TX - 1) / TX, (H + TY - 1) / TY);
    r_make_maps<<<g2, b2>>>(d_mx, d_my, m);
    CUDA_KERNEL_CHECK();
    enum Check { EXACT_NN, EXACT_BL, TEX };
    struct S { const char* name; Check check; double bytes_per_px; std::function<void()> run; };
    const std::vector<S> st = {
        {"1. Nearest neighbour (16 x 16 blocks)",   EXACT_NN, 8,  [&]() { r_nearest<<<g2, b2>>>(d_src, d_out, m); }},
        {"2. Bilinear, 1D blocks (256 x 1)",       EXACT_BL, 8,  [&]() { r_bilinear<<<g1, b1>>>(d_src, d_out, m); }},
        {"3. Bilinear, 2D blocks (16 x 16)",       EXACT_BL, 8,  [&]() { r_bilinear<<<g2, b2>>>(d_src, d_out, m); }},
        {"4. Texture, hardware bilinear",          TEX,      8,  [&]() { r_texture<<<g2, b2>>>(tex, d_out, m); }},
        {"5. Shared-memory source tile",           EXACT_BL, 8,  [&]() { r_shared_tile<<<g2, b2>>>(d_src, d_out, m); }},
        {"6. Precomputed maps (cv::remap style)",  EXACT_BL, 16, [&]() { r_remap_maps<<<g2, b2>>>(d_src, d_mx, d_my, d_out); }},
    };
    bool all_ok = true;
    std::vector<float> got(hsrc.size());
    std::printf("  %-42s %10s %10s %12s %8s\n", "Strategy", "ms", "Gpix/s", "max |err|", "ok");
    std::printf("  %s\n", std::string(88, '-').c_str());
    for (const S& x : st) {
        CUDA_CHECK(cudaMemset(d_out, 0, bytes));
        x.run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, bytes, cudaMemcpyDeviceToHost));
        const std::vector<float>& ref = x.check == EXACT_NN ? ref_nn : ref_bl;
        double err = 0;
        for (size_t i = 0; i < got.size(); ++i) err = std::max(err, static_cast<double>(std::fabs(got[i] - ref[i])));
        const bool ok = x.check == TEX ? err < 1e-2 : err == 0.0;  // texture: 8-bit weights on values in [0, 1]
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        std::printf("  %-42s %10.3f %10.2f %12.2e %8s\n", x.name, ms, static_cast<double>(W) * H / (ms * 1e-3) / 1e9, err, ok ? "yes" : "NO");
    }
    std::printf("\n7. Software bilinear strategies are bit-identical to the CPU; the texture differs by its 8-bit weights.\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUDA_CHECK(cudaDestroyTextureObject(tex));
    for (void* p : {static_cast<void*>(d_src), static_cast<void*>(d_out), static_cast<void*>(d_mx), static_cast<void*>(d_my), static_cast<void*>(d_pitched)})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — IMAGE REMAP
// ============================================================================
//
//  #  | Strategy                    | Loads per pixel        | Exact | Use when
//  ---+-----------------------------+------------------------+-------+----------------------------------
//  1  | nearest neighbour           | 1                      | yes   | labels / masks (no interpolation)
//  2  | bilinear, 1D blocks         | 4 (poor line reuse)    | yes   | never: wrong block shape
//  3  | bilinear, 2D blocks         | 4 (cached)             | yes   | DEFAULT software path
//  4  | texture, hardware bilinear  | 1 texture fetch        | ~1/256| image processing, augmentation
//  5  | shared-memory source tile   | ~1-2 coalesced + smem  | yes   | bit-exact + bounded distortion
//  6  | precomputed maps            | 4 + 2 map reads        | yes   | arbitrary maps (lens, flow)
//
//  THE LESSONS:
//    1. Coherent gathers want 2D blocks: the thread block should cover a compact source region.
//    2. Texture units do 2D-cached gathers + interpolation in hardware (with reduced weight precision).
//    3. When the footprint of a tile is bounded, stage it in shared memory with coalesced loads.
// ============================================================================
