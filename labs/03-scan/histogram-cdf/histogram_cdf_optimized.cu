// ============================================================================
//  HISTOGRAM -> CDF (HISTOGRAM EQUALIZATION) — OPTIMIZATION STRATEGIES
// ============================================================================
//  8-bit grayscale image, N pixels:
//    hist[v] = number of pixels with value v                    (Histogram pattern)
//    cdf[v]  = hist[0] + ... + hist[v]                          (inclusive SCAN of 256 bins)
//    lut[v]  = round( (cdf[v] - cdf_min) * 255 / (N - cdf_min) ) (map through the CDF)
//    out[i]  = lut[in[i]]                                       (Map)
//  The output uses the whole 0..255 range with a ~flat histogram.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_cdf_optimized.cu -o histcdf
//  Run:     ./histcdf
//
//  Where it is used: contrast enhancement (equalization, CLAHE), percentile /
//  quantile computation (median, p1/p99 auto-contrast, outlier clipping for
//  quantization calibration), inverse-CDF sampling, histogram matching.
//
//  What is NEW:
//
//    1. A TINY SCAN BETWEEN TWO BIG PASSES. The scan has only 256 elements:
//       its cost is LAUNCH OVERHEAD and synchronization, not bandwidth. The
//       optimizations here are about the number of launches and passes:
//         4 launches -> 3 (fused CDF + LUT) -> 2 (last block builds the LUT)
//         -> 1 (cooperative kernel with grid.sync()).
//
//    2. TWO PASSES OVER THE IMAGE ARE UNAVOIDABLE: the LUT depends on the
//       histogram of the WHOLE image, so pixel 0 cannot be mapped before
//       pixel N-1 is counted (the same global dependency as AbsMax).
//       Minimum traffic: read N (histogram) + read N + write N (apply) = 3N.
//
//    3. CONTENTION DEPENDS ON THE IMAGE. Dark / low-contrast images put most
//       pixels in a few bins -> atomic contention (Histogram pattern lesson).
//
//    4. 8-BIT DATA -> VECTORIZE HARD: one uint4 = 16 pixels per load/store;
//       the 256-byte LUT lives in shared memory.
//
//  Strategy list:
//   BASIC
//     1. One thread, sequential
//     2. Global-atomic histogram -> CUB scan -> LUT kernel -> apply (4 launches)
//     3. Shared-memory privatized histogram (same pipeline)
//   ADVANCED
//     4. Fused CDF + LUT in one 256-thread block (3 launches)
//     5. Vectorized: uint4 = 16 pixels per thread, LUT in shared memory
//     6. Last-block-done: the histogram kernel's last block builds the LUT (2 launches)
//     7. Cooperative kernel: histogram -> grid.sync() -> LUT -> grid.sync() -> apply (1 launch)
//     8. CUB DeviceHistogram::HistogramEven + fused LUT + vectorized apply
//   COMBINED
//     9. Percentile contrast stretch: p1 / p99 from the CDF, same pipeline
//    10. Image sweep: uniform / dark / near-constant (atomic contention)
// ============================================================================

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cub/cub.cuh>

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

// ============================================================
// CUDA ERROR CHECKING
// ============================================================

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

constexpr int BLOCK = 256;                      // = number of bins: thread v owns bin v
constexpr int BINS  = 256;
constexpr int WARPS = BLOCK / 32;
constexpr unsigned FULL_MASK = 0xffffffffu;

enum LutMode { EQUALIZE = 0, STRETCH = 1 };

// N pixels is a multiple of 16 here (uint4 vectorization); int counts.


// ============================================================
// THE LUT (shared by CPU and GPU: integer math -> identical results)
// ============================================================
// EQUALIZE: lut[v] = round((cdf[v] - cdf_min) * 255 / (N - cdf_min)), 0 below the minimum.
// STRETCH : lo = first v with cdf[v] >= 1% N, hi = first v with cdf[v] >= 99% N,
//           lut[v] = clamp(round((v - lo) * 255 / (hi - lo)), 0, 255).

__host__ __device__ __forceinline__ unsigned char lut_equalize(long long cdf_v, long long cdf_min, long long n)
{
    if (cdf_v < cdf_min) return 0;
    const long long den = n - cdf_min;
    if (den <= 0) return 255;                                     // constant image
    return static_cast<unsigned char>(((cdf_v - cdf_min) * 255 + den / 2) / den);
}

__host__ __device__ __forceinline__ unsigned char lut_stretch(int v, int lo, int hi)
{
    if (v <= lo) return 0;
    if (v >= hi) return 255;
    return static_cast<unsigned char>(((v - lo) * 255 + (hi - lo) / 2) / (hi - lo));
}


// ============================================================
// SHARED HELPERS
// ============================================================

__device__ __forceinline__ int warp_incl_scan(int v)
{
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int t = __shfl_up_sync(FULL_MASK, v, d);
        if (lane >= d) v += t;
    }
    return v;
}

// Inclusive scan of 256 values (one per thread) — every thread gets its cdf.
__device__ __forceinline__ int block_incl_scan(int v)
{
    __shared__ int ws[WARPS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int incl = warp_incl_scan(v);
    if (lane == 31) ws[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        const int w  = (lane < WARPS) ? ws[lane] : 0;
        const int wi = warp_incl_scan(w);
        if (lane < WARPS) ws[lane] = wi;
    }
    __syncthreads();
    const int r = incl + ((warp > 0) ? ws[warp - 1] : 0);
    __syncthreads();
    return r;
}

// Build the LUT from the histogram with ONE block of 256 threads:
//   inclusive scan (cdf), cdf_min (first non-empty bin) or p1/p99 bins,
//   then lut[v]. Used by strategies 4, 5, 6, 7, 8, 9.
__device__ __forceinline__ void build_lut_block(const int* hist, unsigned char* lut, long long n, int mode)
{
    __shared__ int s_cdf[BINS];
    __shared__ int s_min_bin, s_lo, s_hi;
    const int v = threadIdx.x;
    const int h = hist[v];
    const int c = block_incl_scan(h);
    s_cdf[v] = c;
    if (v == 0) { s_min_bin = BINS; s_lo = BINS; s_hi = BINS; }
    __syncthreads();
    if (h > 0) atomicMin(&s_min_bin, v);                          // first non-empty bin
    if (c >= (n + 99) / 100)       atomicMin(&s_lo, v);          // first v with cdf >= 1% N
    if (c >= (n * 99 + 99) / 100)  atomicMin(&s_hi, v);          // first v with cdf >= 99% N
    __syncthreads();
    if (mode == EQUALIZE) {
        const long long cdf_min = (s_min_bin < BINS) ? s_cdf[s_min_bin] : 0;
        lut[v] = lut_equalize(c, cdf_min, n);
    } else {
        lut[v] = lut_stretch(v, s_lo, s_hi);
    }
}


// ============================================================
// 1. ONE THREAD, SEQUENTIAL
// ============================================================
// How it works: <<<1,1>>>: histogram loop, 256-step scan, LUT, apply loop.
// Advantages: the definition of the result.  Disadvantages: one thread.

__global__ void equalize_sequential(const unsigned char* __restrict__ in, unsigned char* __restrict__ out,
                                    int* __restrict__ hist, unsigned char* __restrict__ lut, int n)
{
    for (int v = 0; v < BINS; ++v) hist[v] = 0;
    for (int i = 0; i < n; ++i) hist[in[i]]++;
    long long cdf[BINS], run = 0, cdf_min = -1;
    for (int v = 0; v < BINS; ++v) { run += hist[v]; cdf[v] = run; if (cdf_min < 0 && hist[v] > 0) cdf_min = run; }
    for (int v = 0; v < BINS; ++v) lut[v] = lut_equalize(cdf[v], cdf_min < 0 ? 0 : cdf_min, n);
    for (int i = 0; i < n; ++i) out[i] = lut[in[i]];
}


// ============================================================
// 2. GLOBAL-ATOMIC HISTOGRAM -> CUB SCAN -> LUT KERNEL -> APPLY
// ============================================================
// How it works: (A) atomicAdd(&hist[in[i]], 1) in global memory;
//   (B) CUB InclusiveSum over the 256 bins -> cdf;  (C) a one-block kernel
//   finds cdf_min and writes the LUT;  (D) apply: out[i] = lut[in[i]].
// Advantages:
//   - Each step is a simple, reusable piece.
// Disadvantages:
//   - Global atomics on only 256 addresses: heavy contention (worse on
//     dark images); 4 launches; byte-sized loads/stores (1 B per thread op).

__global__ void __launch_bounds__(BLOCK)
hist_global(const unsigned char* __restrict__ in, int* __restrict__ hist, int n)
{
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += BLOCK * gridDim.x)
        atomicAdd(&hist[in[i]], 1);
}

__global__ void __launch_bounds__(BLOCK)
lut_from_cdf(const int* __restrict__ cdf, const int* __restrict__ hist, unsigned char* __restrict__ lut, long long n)
{
    __shared__ int s_min_bin;
    const int v = threadIdx.x;
    if (v == 0) s_min_bin = BINS;
    __syncthreads();
    if (hist[v] > 0) atomicMin(&s_min_bin, v);
    __syncthreads();
    const long long cdf_min = (s_min_bin < BINS) ? cdf[s_min_bin] : 0;
    lut[v] = lut_equalize(cdf[v], cdf_min, n);
}

__global__ void __launch_bounds__(BLOCK)
apply_scalar(const unsigned char* __restrict__ in, unsigned char* __restrict__ out,
             const unsigned char* __restrict__ lut, int n)
{
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += BLOCK * gridDim.x) out[i] = lut[in[i]];
}


// ============================================================
// 3 / 5. SHARED-MEMORY PRIVATIZED HISTOGRAM (scalar or uint4 loads)
// ============================================================
// How it works: every block counts into its own 256 shared counters (fast
//   shared atomics, contention limited to one block), then adds its non-zero
//   bins to the global histogram (256 atomics per block, not per pixel).
//   VEC = true: each thread loads a uint4 (16 pixels) and counts them.
// Advantages:
//   - Global atomics drop from N to ~256 x blocks; shared atomics are fast.
// Disadvantages:
//   - Still contention INSIDE a block on low-contrast images (the Histogram
//     pattern's fixes apply: per-warp copies, warp aggregation).

template <bool VEC>
__global__ void __launch_bounds__(BLOCK)
hist_shared(const unsigned char* __restrict__ in, int* __restrict__ hist, int n)
{
    __shared__ int s_hist[BINS];
    s_hist[threadIdx.x] = 0;
    __syncthreads();
    if (VEC) {
        const uint4* in16 = reinterpret_cast<const uint4*>(in);
        for (int v = blockIdx.x * BLOCK + threadIdx.x; v < n / 16; v += BLOCK * gridDim.x) {
            const uint4 q = in16[v];
            const unsigned w[4] = {q.x, q.y, q.z, q.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                atomicAdd(&s_hist[(w[k]      ) & 255u], 1);
                atomicAdd(&s_hist[(w[k] >>  8) & 255u], 1);
                atomicAdd(&s_hist[(w[k] >> 16) & 255u], 1);
                atomicAdd(&s_hist[(w[k] >> 24)       ], 1);
            }
        }
    } else {
        for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += BLOCK * gridDim.x)
            atomicAdd(&s_hist[in[i]], 1);
    }
    __syncthreads();
    const int c = s_hist[threadIdx.x];
    if (c) atomicAdd(&hist[threadIdx.x], c);
}


// ============================================================
// 4. FUSED CDF + LUT IN ONE BLOCK
// ============================================================
// How it works: a single <<<1, 256>>> kernel: thread v loads hist[v], one
//   block scan gives every thread its cdf, cdf_min comes from an atomicMin
//   in shared memory, every thread writes lut[v]. Replaces "CUB scan + LUT
//   kernel" (2 launches + an intermediate cdf array) by 1 launch.
// Advantages:
//   - The scan has 256 elements: a library device-wide scan is overkill
//     (its setup and launch cost dominate). One block does it in registers.
// Disadvantages:
//   - Still a separate launch between the two big passes.

__global__ void __launch_bounds__(BLOCK)
build_lut_kernel(const int* __restrict__ hist, unsigned char* __restrict__ lut, long long n, int mode)
{
    build_lut_block(hist, lut, n, mode);
}

// 5. Vectorized apply: LUT copied to shared memory, 16 pixels per uint4.
__global__ void __launch_bounds__(BLOCK)
apply_vec(const unsigned char* __restrict__ in, unsigned char* __restrict__ out,
          const unsigned char* __restrict__ lut, int n)
{
    __shared__ unsigned char s_lut[BINS];
    s_lut[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();
    const uint4* in16  = reinterpret_cast<const uint4*>(in);
    uint4*       out16 = reinterpret_cast<uint4*>(out);
    for (int v = blockIdx.x * BLOCK + threadIdx.x; v < n / 16; v += BLOCK * gridDim.x) {
        uint4 q = in16[v];
        unsigned* w = reinterpret_cast<unsigned*>(&q);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned x = w[k];
            w[k] =  static_cast<unsigned>(s_lut[x & 255u])
                 | (static_cast<unsigned>(s_lut[(x >> 8) & 255u])  << 8)
                 | (static_cast<unsigned>(s_lut[(x >> 16) & 255u]) << 16)
                 | (static_cast<unsigned>(s_lut[x >> 24])          << 24);
        }
        out16[v] = q;
    }
}


// ============================================================
// 6. LAST-BLOCK-DONE: THE HISTOGRAM KERNEL BUILDS THE LUT
// ============================================================
// How it works: the vectorized shared-memory histogram; every block adds its
//   bins to the global histogram, __threadfence(), bumps a counter; the LAST
//   block reads the complete histogram (volatile: bypass L1) and runs
//   build_lut_block. Then the apply kernel. 2 launches.
// Advantages:
//   - The tiny scan rides inside the histogram kernel: no launch for it.
// Disadvantages:
//   - The whole GPU waits for one block to finish the LUT before the apply
//     kernel starts (unavoidable: global dependency); counter reset.

__device__ unsigned int g_blocks_done = 0;

__global__ void __launch_bounds__(BLOCK)
hist_then_lut_last_block(const unsigned char* __restrict__ in, int* __restrict__ hist,
                         unsigned char* __restrict__ lut, int n, int mode)
{
    __shared__ int s_hist[BINS];
    __shared__ bool is_last;
    s_hist[threadIdx.x] = 0;
    __syncthreads();
    const uint4* in16 = reinterpret_cast<const uint4*>(in);
    for (int v = blockIdx.x * BLOCK + threadIdx.x; v < n / 16; v += BLOCK * gridDim.x) {
        const uint4 q = in16[v];
        const unsigned w[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            atomicAdd(&s_hist[(w[k]      ) & 255u], 1);
            atomicAdd(&s_hist[(w[k] >>  8) & 255u], 1);
            atomicAdd(&s_hist[(w[k] >> 16) & 255u], 1);
            atomicAdd(&s_hist[(w[k] >> 24)       ], 1);
        }
    }
    __syncthreads();
    const int c = s_hist[threadIdx.x];
    if (c) atomicAdd(&hist[threadIdx.x], c);
    __threadfence();                                              // my bins visible before I count myself
    __syncthreads();
    if (threadIdx.x == 0) is_last = (atomicAdd(&g_blocks_done, 1u) == gridDim.x - 1);
    __syncthreads();
    if (is_last) {
        __shared__ int s_full[BINS];
        s_full[threadIdx.x] = reinterpret_cast<volatile int*>(hist)[threadIdx.x];
        __syncthreads();
        build_lut_block(s_full, lut, n, mode);
        if (threadIdx.x == 0) g_blocks_done = 0;
    }
}


// ============================================================
// 7. COOPERATIVE KERNEL: ONE LAUNCH WITH grid.sync()
// ============================================================
// How it works: launched with cudaLaunchCooperativeKernel and at most as many
//   blocks as can be RESIDENT at once (all blocks must run simultaneously, or
//   grid.sync() would deadlock). Phases:
//     1) privatized histogram -> global atomics
//     grid.sync()            every block's bins are in the global histogram
//     2) block 0 builds the LUT
//     grid.sync()            the LUT is ready
//     3) every block copies the LUT to shared memory and applies it (uint4)
// Advantages:
//   - ONE launch for the whole pipeline; no counters to reset; the clearest
//     expression of a multi-phase algorithm with global dependencies.
// Disadvantages:
//   - Grid size limited to the resident blocks (fine for grid-stride code);
//     grid.sync() costs a few microseconds; needs a cooperative launch
//     (not every context supports it, e.g. some MPS / multi-process setups).

__global__ void __launch_bounds__(BLOCK)
equalize_cooperative(const unsigned char* __restrict__ in, unsigned char* __restrict__ out,
                     int* __restrict__ hist, unsigned char* __restrict__ lut, int n, int mode)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ int s_hist[BINS];
    __shared__ unsigned char s_lut[BINS];

    s_hist[threadIdx.x] = 0;
    __syncthreads();
    const uint4* in16 = reinterpret_cast<const uint4*>(in);
    for (int v = blockIdx.x * BLOCK + threadIdx.x; v < n / 16; v += BLOCK * gridDim.x) {
        const uint4 q = in16[v];
        const unsigned w[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            atomicAdd(&s_hist[(w[k]      ) & 255u], 1);
            atomicAdd(&s_hist[(w[k] >>  8) & 255u], 1);
            atomicAdd(&s_hist[(w[k] >> 16) & 255u], 1);
            atomicAdd(&s_hist[(w[k] >> 24)       ], 1);
        }
    }
    __syncthreads();
    if (s_hist[threadIdx.x]) atomicAdd(&hist[threadIdx.x], s_hist[threadIdx.x]);

    grid.sync();                                                  // ---- histogram complete
    if (blockIdx.x == 0) build_lut_block(hist, lut, n, mode);
    grid.sync();                                                  // ---- LUT ready

    s_lut[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();
    uint4* out16 = reinterpret_cast<uint4*>(out);
    for (int v = blockIdx.x * BLOCK + threadIdx.x; v < n / 16; v += BLOCK * gridDim.x) {
        uint4 q = in16[v];
        unsigned* w = reinterpret_cast<unsigned*>(&q);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned x = w[k];
            w[k] =  static_cast<unsigned>(s_lut[x & 255u])
                 | (static_cast<unsigned>(s_lut[(x >> 8) & 255u])  << 8)
                 | (static_cast<unsigned>(s_lut[(x >> 16) & 255u]) << 16)
                 | (static_cast<unsigned>(s_lut[x >> 24])          << 24);
        }
        out16[v] = q;
    }
}


// ============================================================
// 8. CUB DeviceHistogram::HistogramEven (+ fused LUT + vectorized apply)
// ============================================================
// How it works: CUB computes the 256-bin histogram (levels 0..256, even
//   width); our one-block LUT kernel and vectorized apply finish the job.
// Advantages: tuned privatized histogram. Disadvantages: one more launch than
//   strategy 6; temp storage.


// ============================================================
// HOST HELPERS
// ============================================================

enum ImageKind { DARK, UNIFORM_IMG, NEAR_CONSTANT };

static void make_image(std::vector<unsigned char>& img, ImageKind kind, uint32_t seed)
{
    uint32_t s = seed;
    for (auto& p : img) {
        s = s * 1664525u + 1013904223u;
        const float u = (s >> 8) * (1.0f / 16777216.0f);
        if (kind == UNIFORM_IMG)      p = static_cast<unsigned char>(s >> 24);
        else if (kind == DARK)        p = static_cast<unsigned char>(30 + 50.0f * u * u);        // 30..80, skewed dark
        else                          p = ((s >> 9) % 100u == 0u) ? static_cast<unsigned char>(s >> 24) : 128;   // 99% = 128
    }
}

static void cpu_pipeline(const std::vector<unsigned char>& in, std::vector<unsigned char>& out, int mode)
{
    const long long n = static_cast<long long>(in.size());
    long long hist[BINS] = {0}, cdf[BINS];
    for (unsigned char p : in) hist[p]++;
    long long run = 0;
    for (int v = 0; v < BINS; ++v) { run += hist[v]; cdf[v] = run; }
    unsigned char lut[BINS];
    if (mode == EQUALIZE) {
        long long cdf_min = 0;
        for (int v = 0; v < BINS; ++v) if (hist[v] > 0) { cdf_min = cdf[v]; break; }
        for (int v = 0; v < BINS; ++v) lut[v] = lut_equalize(cdf[v], cdf_min, n);
    } else {
        int lo = BINS, hi = BINS;
        for (int v = BINS - 1; v >= 0; --v) {
            if (cdf[v] >= (n + 99) / 100) lo = v;
            if (cdf[v] >= (n * 99 + 99) / 100) hi = v;
        }
        for (int v = 0; v < BINS; ++v) lut[v] = lut_stretch(v, lo, hi);
    }
    out.resize(in.size());
    for (size_t i = 0; i < in.size(); ++i) out[i] = lut[in[i]];
}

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
    const int iterations = one_ms > 50.0f ? 2 : (one_ms > 5.0f ? 10 : 50);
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
static int occupancy_grid(Kernel kernel, int numSMs)
{
    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, kernel, BLOCK, 0));
    return std::max(1, numSMs * perSM);
}


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int N = 1 << 26;                                         // 64M pixels (e.g. 8192 x 8192)

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0, coop = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s, cooperative launch: %s\n",
                prop.name, numSMs, peakGBs, coop ? "yes" : "no");
    std::printf("N = %d pixels (8-bit). GB/s uses the minimum traffic 3N (histogram read + apply read/write).\n\n", N);

    // ---------------- Images + references ----------------
    std::vector<unsigned char> img[3], ref_eq[3], ref_st;
    const char* img_name[3] = {"dark (30..80)", "uniform (0..255)", "99% one value"};
    for (int k = 0; k < 3; ++k) { img[k].resize(N); make_image(img[k], static_cast<ImageKind>(k), 100u + k); cpu_pipeline(img[k], ref_eq[k], EQUALIZE); }
    cpu_pipeline(img[DARK], ref_st, STRETCH);

    unsigned char *d_in = nullptr, *d_out = nullptr, *d_lut = nullptr;
    int *d_hist = nullptr, *d_cdf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in,  N));
    CUDA_CHECK(cudaMalloc(&d_out, N));
    CUDA_CHECK(cudaMalloc(&d_lut, BINS));
    CUDA_CHECK(cudaMalloc(&d_hist, BINS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cdf,  BINS * sizeof(int)));

    size_t b1 = 0, b2 = 0;
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, b1, d_hist, d_cdf, BINS));
    CUDA_CHECK(cub::DeviceHistogram::HistogramEven(nullptr, b2, d_in, d_hist, BINS + 1, 0, BINS, N));
    const size_t cub_bytes = std::max(b1, b2);
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    const int G_HG = occupancy_grid(hist_global, numSMs);
    const int G_HS = occupancy_grid(hist_shared<true>, numSMs);
    const int G_AP = occupancy_grid(apply_vec, numSMs);
    const int G_LB = occupancy_grid(hist_then_lut_last_block, numSMs);
    const int G_CO = occupancy_grid(equalize_cooperative, numSMs);  // all blocks resident at once

    // ---------------- Pipelines ----------------
    auto zero_hist = [&]() { CUDA_CHECK(cudaMemsetAsync(d_hist, 0, BINS * sizeof(int))); };
    auto p1 = [&](int) { equalize_sequential<<<1, 1>>>(d_in, d_out, d_hist, d_lut, N); };
    auto p2 = [&](int) {
        zero_hist();
        hist_global<<<G_HG, BLOCK>>>(d_in, d_hist, N);
        size_t b = cub_bytes; CUDA_CHECK(cub::DeviceScan::InclusiveSum(d_cub, b, d_hist, d_cdf, BINS));
        lut_from_cdf<<<1, BLOCK>>>(d_cdf, d_hist, d_lut, N);
        apply_scalar<<<G_AP, BLOCK>>>(d_in, d_out, d_lut, N);
    };
    auto p3 = [&](int) {
        zero_hist();
        hist_shared<false><<<G_HS, BLOCK>>>(d_in, d_hist, N);
        size_t b = cub_bytes; CUDA_CHECK(cub::DeviceScan::InclusiveSum(d_cub, b, d_hist, d_cdf, BINS));
        lut_from_cdf<<<1, BLOCK>>>(d_cdf, d_hist, d_lut, N);
        apply_scalar<<<G_AP, BLOCK>>>(d_in, d_out, d_lut, N);
    };
    auto p4 = [&](int mode) {
        zero_hist();
        hist_shared<false><<<G_HS, BLOCK>>>(d_in, d_hist, N);
        build_lut_kernel<<<1, BLOCK>>>(d_hist, d_lut, N, mode);
        apply_scalar<<<G_AP, BLOCK>>>(d_in, d_out, d_lut, N);
    };
    auto p5 = [&](int mode) {
        zero_hist();
        hist_shared<true><<<G_HS, BLOCK>>>(d_in, d_hist, N);
        build_lut_kernel<<<1, BLOCK>>>(d_hist, d_lut, N, mode);
        apply_vec<<<G_AP, BLOCK>>>(d_in, d_out, d_lut, N);
    };
    auto p6 = [&](int mode) {
        zero_hist();
        hist_then_lut_last_block<<<G_LB, BLOCK>>>(d_in, d_hist, d_lut, N, mode);
        apply_vec<<<G_AP, BLOCK>>>(d_in, d_out, d_lut, N);
    };
    auto p7 = [&](int mode) {
        zero_hist();
        int n = N, m = mode;
        void* args[] = {&d_in, &d_out, &d_hist, &d_lut, &n, &m};
        CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(equalize_cooperative),
                                               dim3(G_CO), dim3(BLOCK), args, 0, 0));
    };
    auto p8 = [&](int mode) {
        size_t b = cub_bytes;
        CUDA_CHECK(cub::DeviceHistogram::HistogramEven(d_cub, b, d_in, d_hist, BINS + 1, 0, BINS, N));
        build_lut_kernel<<<1, BLOCK>>>(d_hist, d_lut, N, mode);
        apply_vec<<<G_AP, BLOCK>>>(d_in, d_out, d_lut, N);
    };

    struct Strategy { const char* name; int launches; std::function<void(int)> run; bool needs_coop; };
    std::vector<Strategy> strategies = {
        {"1. One thread, sequential",                 1, p1, false},
        {"2. Global atomics | CUB scan | LUT | apply", 4, p2, false},
        {"3. Shared-memory histogram (same pipeline)", 4, p3, false},
        {"4. Fused CDF + LUT in one block",           3, p4, false},
        {"5. + uint4 (16 px) loads, LUT in smem",     3, p5, false},
        {"6. Last block builds the LUT",              2, p6, false},
        {"7. Cooperative kernel, grid.sync()",        1, p7, true},
        {"8. CUB HistogramEven + LUT + vec apply",    3, p8, false},
    };

    // ---------------- Run: dark image (main table) + image sweep (strategy 10) ----------------
    std::vector<unsigned char> h_out(N);
    auto check = [&](const std::vector<unsigned char>& ref) {
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N, cudaMemcpyDeviceToHost));
        return std::memcmp(h_out.data(), ref.data(), N) == 0;
    };
    bool all_ok = true;
    std::printf("%-46s %9s | %-20s | %-20s | %-20s\n", "Strategy (equalization)", "launches",
                img_name[0], img_name[1], img_name[2]);
    std::printf("%-46s %9s | %9s %10s | %9s %10s | %9s %10s\n", "", "", "ms", "GB/s", "ms", "GB/s", "ms", "GB/s");
    std::printf("%s\n", std::string(130, '-').c_str());
    for (const Strategy& st : strategies) {
        if (st.needs_coop && !coop) { std::printf("%-46s   (cooperative launch not supported)\n", st.name); continue; }
        std::printf("%-46s %9d", st.name, st.launches);
        for (int k = 0; k < 3; ++k) {
            CUDA_CHECK(cudaMemcpy(d_in, img[k].data(), N, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_out, 0, N));
            st.run(EQUALIZE);
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            const bool ok = check(ref_eq[k]);
            all_ok = all_ok && ok;
            const float ms = benchmark([&]() { st.run(EQUALIZE); });
            std::printf(" | %9.3f %7.1f %s", ms, 3.0 * N / (ms * 1e-3) / 1e9, ok ? "OK" : "!!");
        }
        std::printf("\n");
    }

    // ---------------- 9. Percentile contrast stretch (dark image) ----------------
    {
        CUDA_CHECK(cudaMemcpy(d_in, img[DARK].data(), N, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_out, 0, N));
        p6(STRETCH);
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool ok = check(ref_st);
        all_ok = all_ok && ok;
        const float ms = benchmark([&]() { p6(STRETCH); });
        std::printf("\n9. Percentile stretch p1/p99 (strategy 6 pipeline, dark image): %.3f ms, %.1f GB/s  %s\n",
                    ms, 3.0 * N / (ms * 1e-3) / 1e9, ok ? "OK" : "FAIL");
    }

    std::printf("\nColumns = strategy 10 (image sweep): low-contrast images concentrate pixels in few bins -> atomic contention.\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_lut));
    CUDA_CHECK(cudaFree(d_hist)); CUDA_CHECK(cudaFree(d_cdf)); CUDA_CHECK(cudaFree(d_cub));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — HISTOGRAM -> CDF (EQUALIZATION)
// ============================================================================
//
//  #  | Strategy                     | Histogram            | CDF / LUT                 | Apply            | Launches | Use when
//  ---+------------------------------+----------------------+---------------------------+------------------+----------+-------------------------
//  1  | sequential                   | one thread           | one thread                | one thread       | 1        | reference
//  2  | global atomics + CUB scan    | global atomics       | CUB scan + LUT kernel     | 1 B / thread     | 4        | never (contention)
//  3  | shared histogram             | privatized (shared)  | CUB scan + LUT kernel     | 1 B / thread     | 4        | baseline histogram
//  4  | fused CDF + LUT              | privatized           | ONE 256-thread block      | 1 B / thread     | 3        | tiny scans: one block
//  5  | + uint4, LUT in smem         | privatized, 16 px    | one block                 | 16 px, smem LUT  | 3        | 8-bit data
//  6  | last block builds LUT        | privatized, 16 px    | inside the hist kernel    | 16 px, smem LUT  | 2        | DEFAULT
//  7  | cooperative, grid.sync()     | privatized, 16 px    | block 0 after grid.sync   | 16 px, smem LUT  | 1        | multi-phase, one launch
//  8  | CUB HistogramEven            | library              | one block                 | 16 px, smem LUT  | 3        | real code
//  9  | percentile stretch           | as 6                 | p1/p99 from the CDF       | as 6             | 2        | auto-contrast, quantiles
//  10 | image sweep                  | —                    | —                         | —                | —        | contention by image type
//
//  THE LESSONS (what Histogram -> CDF adds):
//    1. A 256-element scan is about LAUNCHES, not bandwidth: do it in one
//       block (registers + shuffles), never with a device-wide scan.
//    2. A global dependency (the LUT needs the whole histogram) forces two
//       passes over the data; minimize the launches BETWEEN them: last block
//       done (2 launches) or a cooperative kernel with grid.sync() (1).
//    3. 8-bit data: move 16 pixels per uint4 and keep the LUT in shared memory.
//    4. The CDF answers quantile questions directly (median, p1, p99): binary
//       search or "first bin with cdf >= q" in the same block.
//    5. Contention follows the image: low-contrast images need the Histogram
//       pattern's anti-contention tricks.
// ============================================================================
