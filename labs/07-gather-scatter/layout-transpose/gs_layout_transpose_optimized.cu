// ============================================================================
//  LAYOUT TRANSFORMS: TRANSPOSE, AoS -> SoA, HEAD PERMUTE — OPTIMIZATION STRATEGIES
// ============================================================================
//  A layout change is a STRUCTURED permutation: every element moves to a
//  computable place, out[f(i)] = in[i] (scatter form) or out[j] =
//  in[f^-1(j)] (gather form). Unlike random gathers, the structure lets us
//  make BOTH sides coalesced by staging tiles in shared memory.
//    A. Matrix transpose 8192 x 8192 fp32 (B^T for GEMM, FFT stages, image rotation)
//    B. AoS -> SoA: particles {x, y, z} (12-byte records) -> three arrays
//    C. Attention permute [B, S, H, D] -> [B, H, S, D] (q/k/v head split,
//       torch .permute(0, 2, 1, 3).contiguous()): the innermost D stays
//       contiguous, so it is a ROW gather — no shared memory needed.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo gs_layout_transpose_optimized.cu -o gs_transpose
//  Run:     ./gs_transpose
//
//  Strategy list:
//   A. TRANSPOSE
//     1. Copy (roofline)
//     2. Naive, scatter form: coalesced reads, strided writes
//     3. Naive, gather form: coalesced writes, strided reads (__ldg)
//     4. Shared-memory tile 32 x 32 (both sides coalesced, but 32-way bank conflicts)
//     5. + padding [32][33]: conflict-free
//     6. + 32 x 8 threads, 4 elements per thread (the classic optimized transpose)
//   B. AoS -> SoA
//     7a. Thread per particle: 3 strided 4-byte loads (12-byte stride)
//     7b. Shared-memory staging: coalesced load of the block's raw AoS floats, then coalesced SoA stores
//   C. HEAD PERMUTE
//     8a. Thread per element (index math per element, 4-byte accesses)
//     8b. Warp per (b, s, h) row of D = 128 fp32: float4 row copy (a row gather)
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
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

constexpr int N = 8192;                         // transpose: N x N
constexpr int TILE = 32, ROWS = 8;
constexpr int NP = 1 << 24;                     // particles
constexpr int PB = 256;                         // particles per block in 7b
constexpr int BB = 8, SS = 2048, HH = 32, DD = 128;   // head permute
constexpr int BLOCK = 256;


// ============================================================
// 1. COPY (roofline)
// ============================================================

__global__ void t_copy(const float* __restrict__ in, float* __restrict__ out)
{
    const int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += blockDim.y) out[static_cast<size_t>(y + j) * N + x] = in[static_cast<size_t>(y + j) * N + x];
}


// ============================================================
// 2 / 3. NAIVE TRANSPOSE: SCATTER FORM vs GATHER FORM
// ============================================================
// 2 (scatter): thread (x, y) reads in[y][x] (coalesced) and writes
//   out[x][y]: consecutive threads write addresses N floats apart -> one
//   32-byte sector per 4-byte store.
// 3 (gather): thread (x, y) writes out[y][x] (coalesced) and reads
//   in[x][y] (strided). Strided READS go through L1/L2: the other 7 floats
//   of each fetched sector are used by the neighbouring blocks soon after,
//   so the gather form is usually faster than the scatter form.

__global__ void t_naive_scatter(const float* __restrict__ in, float* __restrict__ out)
{
    const int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += blockDim.y) out[static_cast<size_t>(x) * N + y + j] = in[static_cast<size_t>(y + j) * N + x];
}

__global__ void t_naive_gather(const float* __restrict__ in, float* __restrict__ out)
{
    const int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += blockDim.y) out[static_cast<size_t>(y + j) * N + x] = __ldg(&in[static_cast<size_t>(x) * N + y + j]);
}


// ============================================================
// 4 / 5 / 6. SHARED-MEMORY TILED TRANSPOSE
// ============================================================
// Definition: the block reads a 32 x 32 tile row by row (coalesced) into
//   shared memory, synchronizes, and writes the transposed tile row by row
//   (coalesced), reading the tile by COLUMNS.
// 4 (no padding): a column of tile[32][32] lies in ONE bank (stride 32
//   words) -> the 32 lanes reading a column serialize: 32-way conflict.
// 5 (padding [32][33]): column stride 33 words -> 32 different banks.
// 6 (32 x 8 threads): each thread moves 4 elements; fewer threads per tile
//   = more tiles per SM and more independent loads per thread.
// Advantages: both global sides coalesced -> ~copy bandwidth.
// Disadvantages: a __syncthreads per tile; padding wastes 3% of smem.

template <int PAD>
__global__ void t_tiled(const float* __restrict__ in, float* __restrict__ out)
{
    __shared__ float tile[TILE][TILE + PAD];
    int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += blockDim.y) tile[threadIdx.y + j][threadIdx.x] = in[static_cast<size_t>(y + j) * N + x];
    __syncthreads();
    x = blockIdx.y * TILE + threadIdx.x;                          // transposed block position
    y = blockIdx.x * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += blockDim.y) out[static_cast<size_t>(y + j) * N + x] = tile[threadIdx.x][threadIdx.y + j];
}


// ============================================================
// 7a / 7b. AoS -> SoA
// ============================================================
// 7a: thread p loads x, y, z at aos[3p], aos[3p+1], aos[3p+2]: a warp's
//   first load touches 32 floats spread over 384 bytes (3 loads together
//   do cover it, relying on L1 to merge them).
// 7b: the block loads its 3 x 256 floats as a flat contiguous array
//   (thread k loads floats k, k+256, k+512: perfectly coalesced) into shared
//   memory, then thread p reads its record from shared memory (stride 3
//   words: 3 and 32 are coprime -> conflict-free) and writes the three
//   SoA arrays coalesced.

__global__ void __launch_bounds__(BLOCK)
a_naive(const float* __restrict__ aos, float* __restrict__ sx, float* __restrict__ sy, float* __restrict__ sz)
{
    const int p = blockIdx.x * BLOCK + threadIdx.x;
    if (p >= NP) return;
    sx[p] = aos[3 * static_cast<size_t>(p)];
    sy[p] = aos[3 * static_cast<size_t>(p) + 1];
    sz[p] = aos[3 * static_cast<size_t>(p) + 2];
}

__global__ void __launch_bounds__(PB)
a_staged(const float* __restrict__ aos, float* __restrict__ sx, float* __restrict__ sy, float* __restrict__ sz)
{
    __shared__ float buf[3 * PB];
    const size_t base = static_cast<size_t>(blockIdx.x) * PB;    // NP is a multiple of PB
    #pragma unroll
    for (int k = 0; k < 3; ++k) buf[threadIdx.x + k * PB] = aos[3 * base + threadIdx.x + k * PB];
    __syncthreads();
    sx[base + threadIdx.x] = buf[3 * threadIdx.x];
    sy[base + threadIdx.x] = buf[3 * threadIdx.x + 1];
    sz[base + threadIdx.x] = buf[3 * threadIdx.x + 2];
}


// ============================================================
// 8a / 8b. HEAD PERMUTE [B, S, H, D] -> [B, H, S, D]
// ============================================================
// 8a: thread per output element: decompose the flat index into (b, h, s,
//   d), compute the input index, copy 4 bytes. Correct, but 4-byte
//   accesses and integer division per element.
// 8b: the permutation never splits the innermost D = 128 floats (512 B):
//   it is a gather of ROWS. Warp per row: lane l copies float4 l. Both
//   sides are 512-byte contiguous runs -> copy bandwidth, no smem needed.

__global__ void __launch_bounds__(BLOCK)
p_elementwise(const float* __restrict__ in, float* __restrict__ out)
{
    const size_t o = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (o >= static_cast<size_t>(BB) * SS * HH * DD) return;
    const int d = static_cast<int>(o % DD);
    const int s = static_cast<int>((o / DD) % SS);
    const int h = static_cast<int>((o / (static_cast<size_t>(DD) * SS)) % HH);
    const int b = static_cast<int>(o / (static_cast<size_t>(DD) * SS * HH));
    out[o] = in[((static_cast<size_t>(b) * SS + s) * HH + h) * DD + d];
}

__global__ void __launch_bounds__(BLOCK)
p_rows(const float* __restrict__ in, float* __restrict__ out)
{
    const size_t r = static_cast<size_t>(blockIdx.x) * (BLOCK / 32) + (threadIdx.x >> 5);   // output row (b, h, s)
    if (r >= static_cast<size_t>(BB) * HH * SS) return;
    const int lane = threadIdx.x & 31;
    const int s = static_cast<int>(r % SS), h = static_cast<int>((r / SS) % HH), b = static_cast<int>(r / (static_cast<size_t>(SS) * HH));
    const float4* src = reinterpret_cast<const float4*>(in + ((static_cast<size_t>(b) * SS + s) * HH + h) * DD);
    reinterpret_cast<float4*>(out + r * DD)[lane] = __ldg(&src[lane]);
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
    std::printf("GPU: %s. GB/s = (bytes read + bytes written) / time.\n\n", prop.name);
    bool all_ok = true;
    auto row = [&](const char* n, float ms, double bytes, bool ok) {
        all_ok = all_ok && ok;
        std::printf("  %-50s %10.3f %10.1f %8s\n", n, ms, bytes / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
    };

    // ---------------- A. transpose ----------------
    {
        const size_t n2 = static_cast<size_t>(N) * N;
        std::vector<float> h(n2), got(n2);
        for (size_t i = 0; i < n2; ++i) h[i] = static_cast<float>(i % 16777213);
        float *d_in, *d_out;
        CUDA_CHECK(cudaMalloc(&d_in, n2 * 4)); CUDA_CHECK(cudaMalloc(&d_out, n2 * 4));
        CUDA_CHECK(cudaMemcpy(d_in, h.data(), n2 * 4, cudaMemcpyHostToDevice));
        const dim3 grid(N / TILE, N / TILE), full(TILE, TILE), slim(TILE, ROWS);
        auto check = [&](bool transposed) {
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, n2 * 4, cudaMemcpyDeviceToHost));
            for (size_t r = 0; r < static_cast<size_t>(N); r += 7)
                for (size_t c = 0; c < static_cast<size_t>(N); ++c)
                    if (got[r * N + c] != (transposed ? h[c * N + r] : h[r * N + c])) return false;
            return true;
        };
        const std::vector<std::tuple<const char*, bool, std::function<void()>>> st = {
            {"1. Copy (roofline)",                       false, [&]() { t_copy<<<grid, slim>>>(d_in, d_out); }},
            {"2. Naive transpose, scatter form",         true,  [&]() { t_naive_scatter<<<grid, slim>>>(d_in, d_out); }},
            {"3. Naive transpose, gather form (__ldg)",  true,  [&]() { t_naive_gather<<<grid, slim>>>(d_in, d_out); }},
            {"4. Tiled 32x32, no padding (bank conflicts)", true, [&]() { t_tiled<0><<<grid, full>>>(d_in, d_out); }},
            {"5. Tiled 32x32, padded [32][33]",          true,  [&]() { t_tiled<1><<<grid, full>>>(d_in, d_out); }},
            {"6. Tiled, padded, 32x8 threads (4/thread)", true, [&]() { t_tiled<1><<<grid, slim>>>(d_in, d_out); }},
        };
        std::printf("A. Transpose %d x %d fp32\n", N, N);
        std::printf("  %-50s %10s %10s %8s\n", "Strategy", "ms", "GB/s", "exact");
        std::printf("  %s\n", std::string(82, '-').c_str());
        for (const auto& [name, transposed, run] : st) {
            CUDA_CHECK(cudaMemset(d_out, 0, n2 * 4));
            run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
            const bool ok = check(transposed);
            row(name, benchmark(run), 8.0 * n2, ok);
        }
        CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out));
    }

    // ---------------- B. AoS -> SoA ----------------
    {
        std::vector<float> aos(3ull * NP), gx(NP), gy(NP), gz(NP);
        for (size_t i = 0; i < aos.size(); ++i) aos[i] = static_cast<float>(i % 1000003) * 0.25f;
        float *d_aos, *d_x, *d_y, *d_z;
        CUDA_CHECK(cudaMalloc(&d_aos, aos.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_x, NP * 4ull)); CUDA_CHECK(cudaMalloc(&d_y, NP * 4ull)); CUDA_CHECK(cudaMalloc(&d_z, NP * 4ull));
        CUDA_CHECK(cudaMemcpy(d_aos, aos.data(), aos.size() * 4, cudaMemcpyHostToDevice));
        auto check = [&]() {
            CUDA_CHECK(cudaMemcpy(gx.data(), d_x, NP * 4ull, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(gy.data(), d_y, NP * 4ull, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(gz.data(), d_z, NP * 4ull, cudaMemcpyDeviceToHost));
            for (int p = 0; p < NP; ++p)
                if (gx[p] != aos[3ull * p] || gy[p] != aos[3ull * p + 1] || gz[p] != aos[3ull * p + 2]) return false;
            return true;
        };
        std::printf("\nB. AoS {x,y,z} -> SoA, %d particles\n", NP);
        auto r7a = [&]() { a_naive<<<NP / BLOCK, BLOCK>>>(d_aos, d_x, d_y, d_z); };
        auto r7b = [&]() { a_staged<<<NP / PB, PB>>>(d_aos, d_x, d_y, d_z); };
        CUDA_CHECK(cudaMemset(d_x, 0, NP * 4ull)); r7a(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        row("7a. Thread per particle (12-byte stride loads)", benchmark(r7a), 24.0 * NP, check());
        CUDA_CHECK(cudaMemset(d_x, 0, NP * 4ull)); r7b(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        row("7b. Shared-memory staged (coalesced both sides)", benchmark(r7b), 24.0 * NP, check());
        for (float* p : {d_aos, d_x, d_y, d_z}) CUDA_CHECK(cudaFree(p));
    }

    // ---------------- C. head permute ----------------
    {
        const size_t ne = static_cast<size_t>(BB) * SS * HH * DD;
        std::vector<float> h(ne), got(ne);
        for (size_t i = 0; i < ne; ++i) h[i] = static_cast<float>(i % 8388593);
        float *d_in, *d_out;
        CUDA_CHECK(cudaMalloc(&d_in, ne * 4)); CUDA_CHECK(cudaMalloc(&d_out, ne * 4));
        CUDA_CHECK(cudaMemcpy(d_in, h.data(), ne * 4, cudaMemcpyHostToDevice));
        auto check = [&]() {
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, ne * 4, cudaMemcpyDeviceToHost));
            for (int b = 0; b < BB; ++b)
                for (int hh = 0; hh < HH; ++hh)
                    for (int s = 0; s < SS; ++s)
                        if (std::memcmp(&got[((static_cast<size_t>(b) * HH + hh) * SS + s) * DD],
                                        &h[((static_cast<size_t>(b) * SS + s) * HH + hh) * DD], DD * 4) != 0) return false;
            return true;
        };
        std::printf("\nC. Head permute [%d, %d, %d, %d] -> [B, H, S, D] fp32\n", BB, SS, HH, DD);
        auto r8a = [&]() { p_elementwise<<<static_cast<unsigned>((ne + BLOCK - 1) / BLOCK), BLOCK>>>(d_in, d_out); };
        auto r8b = [&]() { p_rows<<<static_cast<unsigned>(static_cast<size_t>(BB) * HH * SS / (BLOCK / 32)), BLOCK>>>(d_in, d_out); };
        CUDA_CHECK(cudaMemset(d_out, 0, ne * 4)); r8a(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        row("8a. Thread per element", benchmark(r8a), 8.0 * ne, check());
        CUDA_CHECK(cudaMemset(d_out, 0, ne * 4)); r8b(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        row("8b. Warp per D-row, float4 (row gather)", benchmark(r8b), 8.0 * ne, check());
        CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out));
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — LAYOUT TRANSFORMS
// ============================================================================
//
//  #   | Strategy                          | Reads       | Writes      | Use when
//  ----+-----------------------------------+-------------+-------------+-----------------------------------
//  1   | copy                              | coalesced   | coalesced   | roofline
//  2   | naive transpose, scatter form     | coalesced   | strided     | never
//  3   | naive transpose, gather form      | strided     | coalesced   | quick fallback
//  4   | tiled, no padding                 | coalesced   | coalesced   | never (bank conflicts)
//  5   | tiled, padded                     | coalesced   | coalesced   | good
//  6   | tiled, padded, 32 x 8             | coalesced   | coalesced   | DEFAULT transpose
//  7a  | AoS->SoA thread per record        | strided 12B | coalesced   | records of 16 B (use float4 instead)
//  7b  | AoS->SoA staged in smem           | coalesced   | coalesced   | DEFAULT for odd record sizes
//  8a  | permute, element-wise             | 4 B         | 4 B         | never when an inner dim is kept
//  8b  | permute, row gather (float4)      | 512 B runs  | 512 B runs  | DEFAULT for [B,S,H,D] permutes
//
//  THE LESSONS:
//    1. A structured permutation can be made coalesced on BOTH sides by staging tiles in shared memory.
//    2. Pad shared tiles to avoid bank conflicts when reading columns.
//    3. If the permutation keeps an inner contiguous dimension, it is a row gather: copy rows, no smem.
// ============================================================================
