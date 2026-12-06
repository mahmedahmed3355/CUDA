// ============================================================================
//  RGB -> GRAYSCALE — OPTIMIZATION STRATEGIES (Map pattern, data-layout focus)
// ============================================================================
//  gray = 0.299 R + 0.587 G + 0.114 B        (ITU-R BT.601, as in OpenCV)
//  Input: interleaved 8-bit RGB  [R0 G0 B0 R1 G1 B1 ...]  (Array of Structures)
//  Output: 8-bit gray, one byte per pixel.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo rgb_to_gray_optimized.cu -o rgb2gray
//  Run:     ./rgb2gray
//
//  THE FACTS THAT DECIDE RGB -> GRAY:
//    Per pixel: read 3 bytes, ~5 math instructions, write 1 byte = 4 bytes.
//    Memory-bound like every Map kernel, BUT with a new problem:
//      - a pixel is 3 bytes: not a power of two, not aligned to 4 bytes;
//      - the natural code issues three 1-byte loads and one 1-byte store per
//        thread: many tiny memory instructions for very few bytes.
//    The bytes are already minimal (8-bit data), so precision tricks do not
//    apply. The gains come from HOW the bytes are loaded: DATA LAYOUT.
//
//  WHAT THIS FILE TEACHES (new compared with the float Map kernels):
//    - AoS (interleaved RGB) vs padded AoS (RGBA) vs SoA (planar R, G, B).
//    - Packing several 8-bit pixels into 32-bit / 128-bit loads and stores.
//    - Shared-memory staging to turn an awkward stride-3 pattern into fully
//      coalesced word loads.
//    - 2D indexing with pitched rows (real images).
//    - Fixed-point integer math instead of float.
//
//  Strategy list:
//     0. Bandwidth reference (cudaMemcpy D2D)
//     1. Baseline: 1 thread per pixel, three byte loads, float math
//     2. const + __restrict__
//     3. 2D grid + pitched memory (cudaMallocPitch)
//     4. uchar3 struct load (still three byte loads)
//     5. Fixed-point integer math: (77R + 150G + 29B + 128) >> 8
//     6. 4 pixels / thread: 3 x 32-bit loads, 1 x 32-bit store
//     7. 16 pixels / thread: 3 x 128-bit loads, 1 x 128-bit store
//     8. Shared-memory staging: coalesced word loads, then per-thread decode
//     9. Kernel fusion: grayscale + brightness/contrast (2 kernels vs 1)
//    10. Padded AoS layout: RGBA (4 bytes / pixel, aligned)
//    11. SoA layout: planar R, G, B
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

typedef unsigned char u8;

// ============================================================
// PIXEL MATH
// ============================================================

// Float formula. +0.5 rounds to nearest. Max value 255.5 -> 255 after truncation.
// NOTE: nvcc may contract the sum into FMAs, so a few results can differ by 1
// from a CPU reference (same lesson as SAXPY): float variants are validated
// with a tolerance of 1.
__device__ __forceinline__ u8 gray_float(unsigned r, unsigned g, unsigned b)
{
    return static_cast<u8>(0.299f * r + 0.587f * g + 0.114f * b + 0.5f);
}

// Fixed-point formula: weights scaled by 256 (77 + 150 + 29 = 256), +128 rounds.
// Integer multiply-adds only: no int->float conversions, exact and reproducible.
__device__ __forceinline__ u8 gray_fixed(unsigned r, unsigned g, unsigned b)
{
    return static_cast<u8>((77u * r + 150u * g + 29u * b + 128u) >> 8);
}

// Decode 4 interleaved RGB pixels from three little-endian 32-bit words and
// return 4 gray bytes packed in one 32-bit word.
//   w0 = R0 G0 B0 R1    w1 = G1 B1 R2 G2    w2 = B2 R3 G3 B3
__device__ __forceinline__ uint32_t gray_4px(uint32_t w0, uint32_t w1, uint32_t w2)
{
    const u8 p0 = gray_float( w0        & 0xFF, (w0 >>  8) & 0xFF, (w0 >> 16) & 0xFF);
    const u8 p1 = gray_float( w0 >> 24,          w1        & 0xFF, (w1 >>  8) & 0xFF);
    const u8 p2 = gray_float((w1 >> 16) & 0xFF,  w1 >> 24,          w2        & 0xFF);
    const u8 p3 = gray_float((w2 >>  8) & 0xFF, (w2 >> 16) & 0xFF,  w2 >> 24);
    return (uint32_t)p0 | ((uint32_t)p1 << 8) | ((uint32_t)p2 << 16) | ((uint32_t)p3 << 24);
}


// ============================================================
// 0. BANDWIDTH REFERENCE (cudaMemcpy D2D)
// ============================================================
// RGB->gray moves 4 bytes per pixel; compare GB/s with this line.


// ============================================================
// 1. BASELINE: ONE THREAD PER PIXEL
// ============================================================
// What:   thread i reads bytes 3i, 3i+1, 3i+2 and writes byte i.
// Memory optimization: coalescing in the weak sense — a warp touches 96
//   contiguous input bytes and 32 contiguous output bytes — but with THREE
//   1-byte load instructions and ONE 1-byte store per thread.
// Use when: reference implementation.
// Why:    correct and simple; shows the cost of byte-granular AoS access.
//
// Advantages:   simple, any image size.
// Disadvantages: 4 memory instructions for 4 bytes; each warp load instruction
//   uses only 32 of the 96 bytes it touches (the rest come from cache).

__global__ void gray_baseline(const u8* rgb, u8* gray, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gray[i] = gray_float(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]);
}


// ============================================================
// 2. CONST + RESTRICT
// ============================================================
// What:   no aliasing between rgb and gray.
// Memory optimization: read-only path for the three byte loads.
// Use when: always.  Why: with three loads per thread from the same array,
//   the compiler can schedule them freely and keep them in the read-only cache.

__global__ void gray_restrict(const u8* __restrict__ rgb, u8* __restrict__ gray, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gray[i] = gray_float(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]);
}


// ============================================================
// 3. 2D GRID + PITCHED MEMORY
// ============================================================
// What:   2D blocks (32 x 8), x = column, y = row. Rows allocated with
//         cudaMallocPitch, so every row starts at an aligned address;
//         row r begins at (char*)base + r * pitch.
// Memory optimization: ALIGNMENT per row — each row starts on a 256/512-byte
//   boundary, so row accesses never straddle unaligned segments.
// Use when: real images: width is arbitrary, ROIs, libraries (NPP, OpenCV
//   GpuMat) all use pitched rows.
// Why:    correctness and alignment for 2D data; speed ~ baseline.
//
// Advantages:   natural 2D indexing, aligned rows, matches image libraries.
// Disadvantages: padding bytes at the end of each row; pitch arithmetic.

__global__ void gray_2d_pitched(const u8* __restrict__ rgb, size_t pitchIn,
                                u8* __restrict__ gray, size_t pitchOut, int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        const u8* row = rgb + y * pitchIn;
        gray[y * pitchOut + x] = gray_float(row[3 * x], row[3 * x + 1], row[3 * x + 2]);
    }
}


// ============================================================
// 4. uchar3 STRUCT LOAD
// ============================================================
// What:   read the pixel as one uchar3.
// Memory optimization: none — uchar3 has 1-byte alignment and size 3, so the
//   compiler still emits three byte loads. Kept to show that a "vector type"
//   is only a vector load when its size and alignment are 4, 8 or 16 bytes.
// Use when: readability only.
// Advantages:   clearer code.  Disadvantages: same instructions as 2.

__global__ void gray_uchar3(const uchar3* __restrict__ rgb, u8* __restrict__ gray, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const uchar3 p = rgb[i];
        gray[i] = gray_float(p.x, p.y, p.z);
    }
}


// ============================================================
// 5. FIXED-POINT INTEGER MATH
// ============================================================
// What:   (77 R + 150 G + 29 B + 128) >> 8 instead of float weights.
// Optimization type: NUMERICAL / INSTRUCTION — integer multiply-adds, no
//   int<->float conversions; exact and bit-reproducible everywhere.
// Use when: 8-bit image pipelines (this is what many libraries do), and
//   whenever float rounding differences are a problem.
// Why:    memory-bound, so expect a small or zero speed gain; the real gain is
//   exact, portable results. Differs from the float formula by at most 1.
//
// Advantages:   exact, reproducible, cheap instructions.
// Disadvantages: weights quantized to 1/256.

__global__ void gray_fixed_point(const u8* __restrict__ rgb, u8* __restrict__ gray, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gray[i] = gray_fixed(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]);
}


// ============================================================
// SCALAR TAIL (for the packed variants 6, 7, 8, 10, 11)
// ============================================================

__global__ void gray_tail(const u8* __restrict__ rgb, u8* __restrict__ gray, int start, int n)
{
    const int i = start + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gray[i] = gray_float(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]);
}


// ============================================================
// 6. 4 PIXELS PER THREAD: 3 x 32-bit LOADS, 1 x 32-bit STORE
// ============================================================
// What:   4 pixels = 12 bytes = exactly three 32-bit words (12i is 4-byte
//         aligned). Decode with shifts, pack 4 gray bytes into one word.
// Memory optimization: VECTORIZED (PACKED) ACCESS for 8-bit AoS data —
//   4 memory instructions for 16 bytes instead of 16 instructions.
// Use when: any 8-bit interleaved image data. The key optimization here.
// Why:    byte loads waste instruction slots; words carry 4x the bytes.
//
// Advantages:   4x fewer load/store instructions; 32-bit aligned stores.
// Disadvantages: bit unpacking code; tail for n % 4 pixels.

__global__ void gray_4px_per_thread(const uint32_t* __restrict__ rgbWords, uint32_t* __restrict__ grayWords, int n4)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const uint32_t w0 = rgbWords[3 * i], w1 = rgbWords[3 * i + 1], w2 = rgbWords[3 * i + 2];
        grayWords[i] = gray_4px(w0, w1, w2);
    }
}


// ============================================================
// 7. 16 PIXELS PER THREAD: 3 x 128-bit LOADS, 1 x 128-bit STORE
// ============================================================
// What:   16 pixels = 48 bytes = three uint4 (48i is 16-byte aligned).
//         The 12 words are 4 groups of 3 words -> 4 packed gray words -> one uint4.
// Memory optimization: widest VECTORIZED ACCESS (16-byte loads and store).
// Use when: large images, high-bandwidth GPUs.
// Why:    fewest memory instructions per byte; more independent work per thread.
//
// Advantages:   4 memory instructions per 64 bytes.
// Disadvantages: more registers; tail for n % 16 pixels; requires 16-byte
//   aligned buffers (cudaMalloc gives 256).

__global__ void gray_16px_per_thread(const uint4* __restrict__ rgb16, uint4* __restrict__ gray16, int n16)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n16) {
        const uint4 a = rgb16[3 * i], b = rgb16[3 * i + 1], c = rgb16[3 * i + 2];
        gray16[i] = make_uint4(gray_4px(a.x, a.y, a.z), gray_4px(a.w, b.x, b.y),
                               gray_4px(b.z, b.w, c.x), gray_4px(c.y, c.z, c.w));
    }
}


// ============================================================
// 8. SHARED-MEMORY STAGING
// ============================================================
// What:   a block of 256 threads handles 1024 pixels = 3072 bytes = 768 words.
//         Step 1: the block loads the 768 words with three FULLY COALESCED
//                 passes (thread t loads words t, t+256, t+512).
//         Step 2: __syncthreads().
//         Step 3: thread t decodes its 4 pixels from shared words 3t..3t+2
//                 and writes one packed 32-bit word.
// Memory optimization: SHARED-MEMORY STAGING / LAYOUT TRANSFORMATION —
//   global loads are perfectly coalesced (consecutive threads, consecutive
//   words), the awkward stride-3 access happens in shared memory.
//   Bank check: thread t reads word 3t -> bank (3t mod 32); 3 and 32 are
//   coprime, so a warp hits 32 different banks: no conflicts.
// Use when: AoS records whose size is not a power of two (3, 6, 12 bytes...)
//   and the direct access pattern is not coalesced per instruction.
// Why:    in variant 6 each warp load instruction is strided by 3 words and
//   relies on L1 to merge them; here every global instruction is ideal.
//
// Advantages:   ideal global access for any record size.
// Disadvantages: shared memory, a barrier, more code; for 3-byte records the
//   L1 cache often already rescues variant 6, so measure.

constexpr int STAGE_THREADS = 256;
constexpr int STAGE_PIXELS  = STAGE_THREADS * 4;          // 1024 pixels per block
constexpr int STAGE_WORDS   = STAGE_PIXELS * 3 / 4;       // 768 words per block

__global__ void gray_shared_staging(const uint32_t* __restrict__ rgbWords, uint32_t* __restrict__ grayWords)
{
    __shared__ uint32_t s[STAGE_WORDS];
    const uint32_t* src = rgbWords + (size_t)blockIdx.x * STAGE_WORDS;
    for (int w = threadIdx.x; w < STAGE_WORDS; w += STAGE_THREADS) s[w] = src[w];   // coalesced
    __syncthreads();
    const int t = threadIdx.x;
    grayWords[(size_t)blockIdx.x * STAGE_THREADS + t] = gray_4px(s[3 * t], s[3 * t + 1], s[3 * t + 2]);
}


// ============================================================
// 9. KERNEL FUSION: GRAYSCALE + BRIGHTNESS / CONTRAST
// ============================================================
// What:   out = clamp(alpha * gray + beta, 0, 255).
//         Unfused: kernel 1 writes gray, kernel 2 reads gray and writes out.
//         Fused:   one kernel, same rounding steps (gray is rounded to 8 bits
//                  first, then adjusted) so the results are identical.
// Memory optimization: TRAFFIC REDUCTION.
//   Unfused: (3 + 1) + (1 + 1) = 6 bytes per pixel.  Fused: 4.  -> ~1.5x.
// Use when: image pipelines (color convert -> adjust -> threshold -> resize ...)
//   are chains of Map kernels: fuse them.
// Why:    the intermediate image never touches DRAM.
//
// Advantages:   one launch, one less image in memory.
// Disadvantages: less reusable kernels.

__device__ __forceinline__ u8 adjust(u8 g, float alpha, float beta)
{
    return static_cast<u8>(fminf(fmaxf(alpha * g + beta + 0.5f, 0.0f), 255.0f));
}

__global__ void adjust_kernel(const u8* __restrict__ gray, u8* __restrict__ out, int n, float alpha, float beta)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = adjust(gray[i], alpha, beta);
}

__global__ void fused_gray_adjust(const u8* __restrict__ rgb, u8* __restrict__ out, int n, float alpha, float beta)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = adjust(gray_float(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]), alpha, beta);
}


// ============================================================
// 10. PADDED AoS LAYOUT: RGBA (4 bytes per pixel)
// ============================================================
// What:   store each pixel as R G B A (A unused). One pixel = one aligned
//         32-bit word; 4 pixels = one uint4 load. Output: 4 gray bytes = one word.
// Memory optimization: DATA LAYOUT PADDING FOR ALIGNMENT — trades 33% more
//   input bytes (4 instead of 3) for simple, aligned, vectorized loads.
// Use when: the data already comes as RGBA / BGRA (GPU textures, video frames,
//   many camera and display APIs) — then it is the natural layout.
// Why:    usually NOT faster than packed RGB (variant 6/7) because it moves
//   more bytes; its advantage is simplicity and alignment.
//
// Advantages:   one aligned word per pixel, trivial vectorization.
// Disadvantages: 5 bytes per pixel instead of 4 (read 4 + write 1).

__global__ void gray_rgba(const uint4* __restrict__ rgba4, uint32_t* __restrict__ grayWords, int n4)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const uint4 p = rgba4[i];                                   // 4 pixels, 16 bytes
        const uint32_t px[4] = {p.x, p.y, p.z, p.w};
        uint32_t out = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            out |= (uint32_t)gray_float(px[k] & 0xFF, (px[k] >> 8) & 0xFF, (px[k] >> 16) & 0xFF) << (8 * k);
        grayWords[i] = out;
    }
}


// ============================================================
// 11. SoA LAYOUT: PLANAR R, G, B
// ============================================================
// What:   three separate planes R[n], G[n], B[n] (like NCHW tensors). Thread i
//         loads one uchar4 from each plane (4 pixels) and stores one uchar4.
// Memory optimization: STRUCTURE OF ARRAYS — every access is a contiguous,
//   aligned, vectorizable stream; no unpacking of interleaved channels.
// Use when: the data is planar already (deep-learning tensors NCHW, many
//   video formats such as YUV420 planes), or many kernels will read it.
// Why:    the cleanest access pattern; converting AoS -> SoA just for one
//   kernel costs a full extra pass, so it pays off only when the planar data
//   is reused (the conversion here is done on the host, not timed).
//
// Advantages:   perfectly coalesced, simple vector loads, no shifts/masks.
// Disadvantages: requires planar input; three streams instead of one.

__global__ void gray_soa(const uchar4* __restrict__ R, const uchar4* __restrict__ G,
                         const uchar4* __restrict__ B, uchar4* __restrict__ out, int n4)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const uchar4 r = R[i], g = G[i], b = B[i];
        out[i] = make_uchar4(gray_float(r.x, g.x, b.x), gray_float(r.y, g.y, b.y),
                             gray_float(r.z, g.z, b.z), gray_float(r.w, g.w, b.w));
    }
}

__global__ void gray_soa_tail(const u8* __restrict__ R, const u8* __restrict__ G, const u8* __restrict__ B,
                              u8* __restrict__ out, int start, int n)
{
    const int i = start + threadIdx.x;
    if (i < n) out[i] = gray_float(R[i], G[i], B[i]);
}


// ============================================================
// HOST UTILITIES
// ============================================================

static void initialize_image(std::vector<u8>& rgb, int n)
{
    // deterministic pseudo-random pixels (covers all byte values)
    uint32_t s = 12345u;
    for (int i = 0; i < 3 * n; ++i) { s = s * 1664525u + 1013904223u; rgb[i] = static_cast<u8>(s >> 24); }
}

static u8 ref_float(u8 r, u8 g, u8 b) { return static_cast<u8>(0.299f * r + 0.587f * g + 0.114f * b + 0.5f); }
static u8 ref_fixed(u8 r, u8 g, u8 b) { return static_cast<u8>((77u * r + 150u * g + 29u * b + 128u) >> 8); }
static u8 ref_adjust(u8 g, float alpha, float beta)
{
    return static_cast<u8>(std::fmin(std::fmax(alpha * g + beta + 0.5f, 0.0f), 255.0f));
}

// Compare with tolerance (1 for float formulas: FMA contraction may move a
// rounding boundary; 0 for exact integer formulas).
static bool compare(const std::vector<u8>& got, const std::vector<u8>& expected, int n, int tol, int* maxDiff)
{
    int md = 0;
    for (int i = 0; i < n; ++i) md = std::max(md, std::abs((int)got[i] - (int)expected[i]));
    if (maxDiff) *maxDiff = md;
    return md <= tol;
}

static void fill_poison(void* d, size_t bytes) { CUDA_CHECK(cudaMemset(d, 0xA5, bytes)); }   // detect unwritten pixels

template <typename Launcher>
static float benchmark(Launcher launch, int iterations = 100)
{
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < 10; ++i) launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / iterations;
}

struct Result { std::string name; float ms; double bytes; bool ok; int maxDiff; };

// A 1D AoS variant: launches the whole image of n pixels from d_rgb into d_gray.
struct AosVariant {
    const char* name;
    int tol;
    bool fixedFormula;
    std::function<void(const u8*, u8*, int)> launch;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int W = 4096, H = 4096;          // 16.7 M pixels
    const int N = W * H;
    const int THREADS = 256, ITERATIONS = 100;

    int dev = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;
    std::printf("GPU: %s, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, peakGBs);
    std::printf("Image %d x %d = %d pixels (RGB 8-bit interleaved)\n\n", W, H, N);

    auto blocks_for = [&](int work) { return std::max(1, (work + THREADS - 1) / THREADS); };

    // ---------------- Host image + references ----------------
    std::vector<u8> h_rgb(3 * (size_t)N), h_out(N), refF(N), refI(N);
    initialize_image(h_rgb, N);
    for (int i = 0; i < N; ++i) {
        refF[i] = ref_float(h_rgb[3 * i], h_rgb[3 * i + 1], h_rgb[3 * i + 2]);
        refI[i] = ref_fixed(h_rgb[3 * i], h_rgb[3 * i + 1], h_rgb[3 * i + 2]);
    }

    u8 *d_rgb, *d_gray, *d_tmp;
    CUDA_CHECK(cudaMalloc(&d_rgb, 3 * (size_t)N));
    CUDA_CHECK(cudaMalloc(&d_gray, N));
    CUDA_CHECK(cudaMalloc(&d_tmp, N));
    CUDA_CHECK(cudaMemcpy(d_rgb, h_rgb.data(), 3 * (size_t)N, cudaMemcpyHostToDevice));

    // ---------------- AoS 1D variants ----------------
    std::vector<AosVariant> variants = {
        {"1. Baseline (3 byte loads, float)", 1, false, [&](const u8* in, u8* out, int n) {
            gray_baseline<<<blocks_for(n), THREADS>>>(in, out, n); }},
        {"2. const + __restrict__", 1, false, [&](const u8* in, u8* out, int n) {
            gray_restrict<<<blocks_for(n), THREADS>>>(in, out, n); }},
        {"4. uchar3 struct load", 1, false, [&](const u8* in, u8* out, int n) {
            gray_uchar3<<<blocks_for(n), THREADS>>>(reinterpret_cast<const uchar3*>(in), out, n); }},
        {"5. Fixed-point integer math", 0, true, [&](const u8* in, u8* out, int n) {
            gray_fixed_point<<<blocks_for(n), THREADS>>>(in, out, n); }},
        {"6. 4 px/thread (32-bit words)", 1, false, [&](const u8* in, u8* out, int n) {
            const int n4 = n / 4;
            if (n4 > 0) gray_4px_per_thread<<<blocks_for(n4), THREADS>>>(
                reinterpret_cast<const uint32_t*>(in), reinterpret_cast<uint32_t*>(out), n4);
            if (n % 4) gray_tail<<<1, 32>>>(in, out, n4 * 4, n); }},
        {"7. 16 px/thread (128-bit words)", 1, false, [&](const u8* in, u8* out, int n) {
            const int n16 = n / 16;
            if (n16 > 0) gray_16px_per_thread<<<blocks_for(n16), THREADS>>>(
                reinterpret_cast<const uint4*>(in), reinterpret_cast<uint4*>(out), n16);
            const int done = n16 * 16;
            if (done < n) gray_tail<<<1, 32>>>(in, out, done, n); }},
        {"8. Shared-memory staging", 1, false, [&](const u8* in, u8* out, int n) {
            const int fullBlocks = n / STAGE_PIXELS;
            if (fullBlocks > 0) gray_shared_staging<<<fullBlocks, STAGE_THREADS>>>(
                reinterpret_cast<const uint32_t*>(in), reinterpret_cast<uint32_t*>(out));
            const int done = fullBlocks * STAGE_PIXELS;
            if (done < n) gray_tail<<<blocks_for(n - done), THREADS>>>(in, out, done, n); }},
    };

    std::vector<Result> results;
    const double aosBytes = 4.0 * N;                       // 3 read + 1 write per pixel

    results.push_back({"0. Bandwidth reference (memcpy D2D)",
                       benchmark([&]() { CUDA_CHECK(cudaMemcpyAsync(d_tmp, d_gray, N, cudaMemcpyDeviceToDevice)); },
                                 ITERATIONS), 2.0 * N, true, 0});

    for (const AosVariant& v : variants) {
        fill_poison(d_gray, N);
        v.launch(d_rgb, d_gray, N);
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_gray, N, cudaMemcpyDeviceToHost));
        int md = 0;
        const bool ok = compare(h_out, v.fixedFormula ? refI : refF, N, v.tol, &md);
        results.push_back({v.name, benchmark([&]() { v.launch(d_rgb, d_gray, N); }, ITERATIONS), aosBytes, ok, md});
    }

    // ---------------- 3. 2D grid + pitched memory ----------------
    {
        u8 *p_rgb, *p_gray;
        size_t pitchIn = 0, pitchOut = 0;
        CUDA_CHECK(cudaMallocPitch(&p_rgb, &pitchIn, 3 * (size_t)W, H));
        CUDA_CHECK(cudaMallocPitch(&p_gray, &pitchOut, W, H));
        CUDA_CHECK(cudaMemcpy2D(p_rgb, pitchIn, h_rgb.data(), 3 * (size_t)W, 3 * (size_t)W, H, cudaMemcpyHostToDevice));
        const dim3 block(32, 8), grid((W + 31) / 32, (H + 7) / 8);
        auto run = [&]() { gray_2d_pitched<<<grid, block>>>(p_rgb, pitchIn, p_gray, pitchOut, W, H); };
        CUDA_CHECK(cudaMemset2D(p_gray, pitchOut, 0xA5, W, H));
        run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy2D(h_out.data(), W, p_gray, pitchOut, W, H, cudaMemcpyDeviceToHost));
        int md = 0;
        const bool ok = compare(h_out, refF, N, 1, &md);
        results.push_back({"3. 2D grid + pitched rows", benchmark(run, ITERATIONS), aosBytes, ok, md});
        std::printf("pitch: input %zu bytes (row = %d), output %zu bytes (row = %d)\n",
                    pitchIn, 3 * W, pitchOut, W);
        CUDA_CHECK(cudaFree(p_rgb));
        CUDA_CHECK(cudaFree(p_gray));
    }

    // ---------------- 9. Fusion: gray + brightness/contrast ----------------
    {
        const float alpha = 1.3f, beta = -20.0f;
        std::vector<u8> refAdj(N);
        for (int i = 0; i < N; ++i) refAdj[i] = ref_adjust(refF[i], alpha, beta);

        auto unfused = [&]() {
            gray_restrict<<<blocks_for(N), THREADS>>>(d_rgb, d_tmp, N);
            adjust_kernel<<<blocks_for(N), THREADS>>>(d_tmp, d_gray, N, alpha, beta);
        };
        auto fused = [&]() { fused_gray_adjust<<<blocks_for(N), THREADS>>>(d_rgb, d_gray, N, alpha, beta); };

        // gray may differ by 1 from the CPU (FMA); x alpha -> up to 2 after adjustment
        int md = 0;
        fill_poison(d_gray, N);  unfused();  CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_gray, N, cudaMemcpyDeviceToHost));
        bool ok = compare(h_out, refAdj, N, 2, &md);
        results.push_back({"9a. Gray + adjust (2 kernels)", benchmark(unfused, ITERATIONS), 6.0 * N, ok, md});

        fill_poison(d_gray, N);  fused();  CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_gray, N, cudaMemcpyDeviceToHost));
        ok = compare(h_out, refAdj, N, 2, &md);
        results.push_back({"9b. Fused gray + adjust", benchmark(fused, ITERATIONS), 4.0 * N, ok, md});
    }

    // ---------------- 10. RGBA padded layout ----------------
    {
        std::vector<u8> h_rgba(4 * (size_t)N);
        for (int i = 0; i < N; ++i) {
            h_rgba[4 * i] = h_rgb[3 * i]; h_rgba[4 * i + 1] = h_rgb[3 * i + 1];
            h_rgba[4 * i + 2] = h_rgb[3 * i + 2]; h_rgba[4 * i + 3] = 255;
        }
        u8* d_rgba;
        CUDA_CHECK(cudaMalloc(&d_rgba, 4 * (size_t)N));
        CUDA_CHECK(cudaMemcpy(d_rgba, h_rgba.data(), 4 * (size_t)N, cudaMemcpyHostToDevice));
        const int n4 = N / 4;                               // N is a multiple of 4 here
        auto run = [&]() { gray_rgba<<<blocks_for(n4), THREADS>>>(
            reinterpret_cast<const uint4*>(d_rgba), reinterpret_cast<uint32_t*>(d_gray), n4); };
        fill_poison(d_gray, N);  run();  CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_gray, N, cudaMemcpyDeviceToHost));
        int md = 0;
        const bool ok = compare(h_out, refF, N, 1, &md);
        results.push_back({"10. RGBA padded layout (uint4)", benchmark(run, ITERATIONS), 5.0 * N, ok, md});
        CUDA_CHECK(cudaFree(d_rgba));
    }

    // ---------------- 11. SoA planar layout ----------------
    {
        std::vector<u8> hR(N), hG(N), hB(N);
        for (int i = 0; i < N; ++i) { hR[i] = h_rgb[3 * i]; hG[i] = h_rgb[3 * i + 1]; hB[i] = h_rgb[3 * i + 2]; }
        u8 *dR, *dG, *dB;
        CUDA_CHECK(cudaMalloc(&dR, N));  CUDA_CHECK(cudaMalloc(&dG, N));  CUDA_CHECK(cudaMalloc(&dB, N));
        CUDA_CHECK(cudaMemcpy(dR, hR.data(), N, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dG, hG.data(), N, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), N, cudaMemcpyHostToDevice));
        const int n4 = N / 4;
        auto run = [&]() {
            gray_soa<<<blocks_for(n4), THREADS>>>(reinterpret_cast<const uchar4*>(dR), reinterpret_cast<const uchar4*>(dG),
                                                  reinterpret_cast<const uchar4*>(dB), reinterpret_cast<uchar4*>(d_gray), n4);
            if (N % 4) gray_soa_tail<<<1, 32>>>(dR, dG, dB, d_gray, n4 * 4, N);
        };
        fill_poison(d_gray, N);  run();  CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_gray, N, cudaMemcpyDeviceToHost));
        int md = 0;
        const bool ok = compare(h_out, refF, N, 1, &md);
        results.push_back({"11. SoA planar R, G, B", benchmark(run, ITERATIONS), aosBytes, ok, md});
        CUDA_CHECK(cudaFree(dR)); CUDA_CHECK(cudaFree(dG)); CUDA_CHECK(cudaFree(dB));
    }

    // ---------------- Results table ----------------
    float base_ms = 0.0f;
    for (const Result& r : results) if (r.name.rfind("1.", 0) == 0) base_ms = r.ms;
    std::printf("\n%-40s %9s %9s %7s %9s %8s  %s\n", "Strategy", "ms", "GB/s", "%peak", "vs base", "maxdiff", "check");
    std::printf("%s\n", std::string(96, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        all_ok = all_ok && r.ok;
        std::printf("%-40s %9.4f %9.1f %6.1f%% %8.2fx %8d  %s\n", r.name.c_str(), r.ms, gbs,
                    peakGBs > 0 ? 100.0 * gbs / peakGBs : 0.0, base_ms > 0 ? base_ms / r.ms : 0.0,
                    r.maxDiff, r.ok ? "PASS" : "FAIL");
    }
    std::printf("\nBytes per pixel: 4 (RGB in, gray out), 6 for 9a, 5 for RGBA, 2 for memcpy.\n");
    std::printf("maxdiff = largest |GPU - CPU| in gray levels (float formulas may differ by 1: FMA).\n");

    // ---------------- Tail tests on small images (1D variants) ----------------
    std::printf("\nTail tests (pixels 1, 2, 3, 4, 5, 15, 16, 17, 33, 255, 1023, 1025, 2049, 3000):\n");
    const int sizes[] = {1, 2, 3, 4, 5, 15, 16, 17, 33, 255, 1023, 1025, 2049, 3000};
    for (const AosVariant& v : variants) {
        bool ok = true;
        for (int n : sizes) {
            std::vector<u8> rgb(3 * n), out(n), ref(n);
            initialize_image(rgb, n);
            for (int i = 0; i < n; ++i)
                ref[i] = v.fixedFormula ? ref_fixed(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2])
                                        : ref_float(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]);
            CUDA_CHECK(cudaMemcpy(d_rgb, rgb.data(), 3 * n, cudaMemcpyHostToDevice));
            fill_poison(d_gray, n);
            v.launch(d_rgb, d_gray, n);
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaMemcpy(out.data(), d_gray, n, cudaMemcpyDeviceToHost));
            if (!compare(out, ref, n, v.tol, nullptr)) { ok = false; std::printf("    %s failed at n = %d\n", v.name, n); break; }
        }
        all_ok = all_ok && ok;
        std::printf("  %-40s %s\n", v.name, ok ? "PASS" : "FAIL");
    }

    std::printf("\nOverall validation: %s\n", all_ok ? "ALL PASS" : "SOME TESTS FAILED");
    CUDA_CHECK(cudaFree(d_tmp)); CUDA_CHECK(cudaFree(d_gray)); CUDA_CHECK(cudaFree(d_rgb));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


/* ============================================================================
   COMPARISON OF ALL STRATEGIES — RGB -> GRAYSCALE ONLY
   ============================================================================

   Strategy                        What it contains                           Optimization type                            Use it when / why                                  Expected effect
   ------------------------------  -----------------------------------------  -------------------------------------------  -------------------------------------------------  ---------------------------------------
   0. Bandwidth reference          memcpy D2D                                 None: achievable GB/s                        Always                                             The ceiling
   1. Baseline                     1 px/thread, 3 byte loads + 1 byte store   Weak coalescing (byte granularity)           Reference                                          Instruction-heavy: below the ceiling
   2. const + __restrict__         Aliasing / read-only info                  Read-only path for the 3 loads               Always                                             Small or none
   3. 2D grid + pitched rows       cudaMallocPitch, 2D blocks                 Row ALIGNMENT, 2D indexing                   Real images, ROIs, image libraries                 ~ baseline; correctness for 2D data
   4. uchar3 load                  3-byte struct                              None (alignment 1 -> still 3 byte loads)     Readability only                                   = baseline
   5. Fixed-point math             (77R+150G+29B+128)>>8                      NUMERICAL: integer math, exact               8-bit pipelines, reproducibility                   Small speed gain; exact results
   6. 4 px/thread, 32-bit words    3 word loads + 1 word store per 4 px       PACKED / VECTORIZED access for 8-bit AoS     Any 8-bit interleaved data                         Large gain vs 1            <-- KEY
   7. 16 px/thread, 128-bit        3 uint4 loads + 1 uint4 store per 16 px    Widest vectorized access                     Large images, fast DRAM                            Close to the ceiling       <-- KEY
   8. Shared-memory staging        Coalesced word loads -> shared -> decode   STAGING / layout transform in shared mem     Odd-sized AoS records (3, 6, 12 B ...)             ~ 6–7; measure (L1 may already help)
   9. Fusion: gray + adjust        Color convert + brightness/contrast        TRAFFIC REDUCTION 6 -> 4 B/px                Image pipelines (chains of Map kernels)            ~1.5x vs 2 kernels         <-- BIG
  10. RGBA padded layout           4 B/pixel, one aligned word per pixel      LAYOUT PADDING for alignment                 Data already RGBA/BGRA (textures, video)           Simple; not faster than 7 (more bytes)
  11. SoA planar R, G, B           Three planes, uchar4 per plane             STRUCTURE OF ARRAYS                          Planar data (NCHW tensors, YUV planes)             Clean and fast; AoS->SoA pass not free

   WHAT IS NEW COMPARED WITH THE FLOAT MAP KERNELS
     - The bottleneck is not bytes but MEMORY INSTRUCTIONS per byte: 8-bit data loaded one byte
       at a time wastes the load/store units. Packing pixels into 32/128-bit words fixes it (6, 7).
     - A "vector type" is only a vector load if its size and alignment are 4/8/16 bytes (uchar3: no).
     - Layout is a design decision: interleaved RGB (smallest), RGBA (aligned), SoA (cleanest).
       Choose by where the data comes from and how often it is reused.
     - Shared memory as a layout converter (8): coalesced global loads, awkward access on chip.
     - Precision tricks do not apply: 8-bit is already the smallest type. Integer math (5) is
       about exactness, not bytes.

   SUMMARY FOR RGB -> GRAY
     Must have:          coalesced access AND multi-pixel packed loads/stores (6 or 7).
     Big wins:           packing 4–16 pixels per thread (6, 7); fusing the pipeline (9).
     Layout choices:     RGBA when the data already is RGBA; SoA when planar data is reused.
     Correctness:        2D pitched rows for real images; fixed-point for exact results.
   ============================================================================ */
