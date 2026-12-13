// ============================================================================
//  1D STENCIL — OPTIMIZATION STRATEGIES
// ============================================================================
//  out[i] = sum_{j=-R..R} w[j] * in[i + j]          (in[k] = 0 outside [0, N))
//
//  Every input element is read by 2R+1 different outputs. A Map reads each
//  input once; a stencil reads it 2R+1 times — the whole game is to make
//  those repeated reads come from FAST memory (shared memory, registers)
//  instead of DRAM. The data near a tile's border that belongs to the
//  neighboring tile is the HALO (R elements on each side).
//
//  Minimum traffic: read N + write N floats = 8N bytes. With 2R+1 FMAs per
//  output the arithmetic intensity is ~ (2R+1)*2 / 8 FLOP/byte -> a 1D
//  stencil is MEMORY-BOUND for every practical R: the target is % of DRAM peak.
//
//  Weights: a triangle filter w[j] = (R+1-|j|) / (R+1)^2 (sums to 1),
//  known at compile time (strategy 8 exploits this).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo stencil_1d_optimized.cu -o st1d
//  Run:     ./st1d
//
//  Strategy list:
//   BASIC
//     1. One thread, sequential
//     2. Naive: thread per output, inputs and weights from global memory
//     3. Read-only data cache: const __restrict__ + __ldg
//     4. Shared tiling, threads = INPUT tile (edge threads only load)
//     5. Shared tiling, threads = OUTPUT tile (strided halo load)
//     6. Cached halo: interior in shared memory, halo from L1/L2
//   ADVANCED
//     7. Constant memory weights (broadcast) on top of 5
//     8. Compile-time weights (constexpr, fully unrolled immediates)
//     9. float4: 4 outputs per thread, vectorized tile load
//    10. Thread coarsening: 8 outputs per thread from a register window
//    11. Warp shuffle halo: no shared memory, no __syncthreads
//   COMBINED
//    12. Radius sweep R = 1, 2, 4 (halo overhead and compute grow with R)
//    13. Roofline: % of DRAM peak for every strategy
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

constexpr int BLOCK = 256;
constexpr int RMAX  = 4;                        // largest radius in this file
constexpr unsigned FULL_MASK = 0xffffffffu;

// Triangle weights, usable on host, device and at compile time.
__host__ __device__ constexpr float wgt(int R, int j)
{
    return static_cast<float>(R + 1 - (j < 0 ? -j : j)) / static_cast<float>((R + 1) * (R + 1));
}

__constant__ float c_w[2 * RMAX + 1];

__device__ __forceinline__ float load0(const float* __restrict__ in, int k, int n)
{
    return (k >= 0 && k < n) ? in[k] : 0.0f;
}


// ============================================================
// 1. ONE THREAD, SEQUENTIAL
// ============================================================
// Definition: the textbook loop on one GPU thread.
// Idea: the reference (and a reminder that one thread is ~1000x too slow).
// What it does: for every i, sum the 2R+1 weighted neighbors.

template <int R>
__global__ void st_sequential(const float* in, float* out, const float* w, int n)
{
    for (int i = 0; i < n; ++i) {
        float acc = 0.0f;
        for (int j = -R; j <= R; ++j) acc += w[j + R] * load0(in, i + j, n);
        out[i] = acc;
    }
}


// ============================================================
// 2. NAIVE: THREAD PER OUTPUT, EVERYTHING FROM GLOBAL MEMORY
// ============================================================
// Definition: thread i computes out[i] reading in[i-R .. i+R] and w[] from DRAM addresses.
// Idea: rely on the hardware caches (L1/L2) to catch the 2R+1 repeated reads.
// What it does: coalesced loads (neighbors of consecutive threads are
//   consecutive), but every input is REQUESTED 2R+1 times and every weight
//   is requested by every thread.
// Advantages: simplest; on modern GPUs the L1 already removes much of the DRAM traffic.
// Disadvantages: 2(2R+1) load instructions per output; bounds checks on every load.

template <int R>
__global__ void __launch_bounds__(BLOCK)
st_naive(const float* in, float* out, const float* w, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    #pragma unroll
    for (int j = -R; j <= R; ++j) acc += w[j + R] * load0(in, i + j, n);
    out[i] = acc;
}


// ============================================================
// 3. READ-ONLY DATA CACHE (const __restrict__ + __ldg)
// ============================================================
// Definition: tell the compiler the input is never written during the kernel.
// Idea: loads can go through the read-only / texture path and be scheduled
//   more freely (no aliasing with out[]).
// What it does: same math as 2, loads via __ldg.
// Advantages: one-keyword change; helps when the compiler could not prove no-aliasing.
// Disadvantages: still 2(2R+1) load instructions per output.

template <int R>
__global__ void __launch_bounds__(BLOCK)
st_readonly(const float* __restrict__ in, float* __restrict__ out, const float* __restrict__ w, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    #pragma unroll
    for (int j = -R; j <= R; ++j) {
        const int k = i + j;
        acc += __ldg(&w[j + R]) * ((k >= 0 && k < n) ? __ldg(&in[k]) : 0.0f);
    }
    out[i] = acc;
}


// ============================================================
// 4. SHARED TILING — THREADS = INPUT TILE
// ============================================================
// Definition: the block has as many threads as the INPUT tile (256); it
//   produces only 256 - 2R outputs.
// Idea: every thread loads exactly ONE element (no loops, trivial indexing);
//   the 2R edge threads only load and then sit idle.
// What it does: s[t] = in[base - R + t]; sync; threads R .. 255-R compute.
// Advantages: simplest tiled code; each input read from DRAM ~once per tile.
// Disadvantages: 2R / 256 of the threads idle during the math; tiles overlap
//   by 2R (those elements are loaded twice).

template <int R>
__global__ void __launch_bounds__(BLOCK)
st_tile_input(const float* __restrict__ in, float* __restrict__ out, const float* __restrict__ w, int n)
{
    constexpr int OUT = BLOCK - 2 * R;
    __shared__ float s[BLOCK];
    const int base = blockIdx.x * OUT;                            // first OUTPUT of this block
    const int g = base - R + threadIdx.x;
    s[threadIdx.x] = load0(in, g, n);
    __syncthreads();
    if (threadIdx.x >= R && threadIdx.x < BLOCK - R && g < n) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = -R; j <= R; ++j) acc += w[j + R] * s[threadIdx.x + j];
        out[g] = acc;
    }
}


// ============================================================
// 5. SHARED TILING — THREADS = OUTPUT TILE
// ============================================================
// Definition: one thread per OUTPUT; the tile (256 + 2R) is loaded with a
//   strided loop (most threads load 1 element, the first 2R load 2).
// Idea: no idle threads during the math; tiles do not overlap in outputs.
// What it does: for (l = t; l < 256 + 2R; l += 256) s[l] = in[base - R + l];
//   sync; out[base + t] = sum w[j] * s[t + R + j].
// Advantages: every thread computes; DRAM reads ~ (256 + 2R) / 256 per output.
// Disadvantages: a second (partial) load iteration; weights still from global.

template <int R>
__global__ void __launch_bounds__(BLOCK)
st_tile_output(const float* __restrict__ in, float* __restrict__ out, const float* __restrict__ w, int n)
{
    __shared__ float s[BLOCK + 2 * R];
    const int base = blockIdx.x * BLOCK;
    for (int l = threadIdx.x; l < BLOCK + 2 * R; l += BLOCK) s[l] = load0(in, base - R + l, n);
    __syncthreads();
    const int i = base + threadIdx.x;
    if (i < n) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = -R; j <= R; ++j) acc += w[j + R] * s[threadIdx.x + R + j];
        out[i] = acc;
    }
}


// ============================================================
// 6. CACHED HALO: INTERIOR IN SHARED, HALO FROM L1/L2
// ============================================================
// Definition: shared memory holds only the block's own 256 inputs; reads
//   that fall outside the tile (the halo) go to global memory.
// Idea: the halo is ALSO the neighbor block's interior — it is very likely
//   in L1/L2 already. Simpler loading, smaller shared memory (PMPP 7.5).
// What it does: s[t] = in[base + t]; sync; for each neighbor: in the tile ->
//   s[], otherwise __ldg(in[k]).
// Advantages: one aligned load per thread, no halo bookkeeping.
// Disadvantages: a branch per neighbor (divergent only for the 2R edge threads).

template <int R>
__global__ void __launch_bounds__(BLOCK)
st_cached_halo(const float* __restrict__ in, float* __restrict__ out, const float* __restrict__ w, int n)
{
    __shared__ float s[BLOCK];
    const int base = blockIdx.x * BLOCK;
    const int i = base + threadIdx.x;
    s[threadIdx.x] = (i < n) ? in[i] : 0.0f;
    __syncthreads();
    if (i >= n) return;
    float acc = 0.0f;
    #pragma unroll
    for (int j = -R; j <= R; ++j) {
        const int l = static_cast<int>(threadIdx.x) + j;
        const float v = (l >= 0 && l < BLOCK) ? s[l] : load0(in, i + j, n);
        acc += w[j + R] * v;
    }
    out[i] = acc;
}


// ============================================================
// 7. CONSTANT MEMORY WEIGHTS
// ============================================================
// Definition: the 2R+1 weights live in __constant__ memory.
// Idea: all threads of a warp read the SAME weight at the same time ->
//   the constant cache broadcasts it in one transaction (and the compiler
//   can use it directly as an FMA operand: no load instruction).
// What it does: strategy 5 with c_w[] instead of w[].
// Advantages: removes 2R+1 global/L1 loads per output.
// Disadvantages: 64 KB limit; slow if threads of a warp read DIFFERENT
//   constant addresses (serialized) — fine here.

template <int R>
__global__ void __launch_bounds__(BLOCK)
st_constant(const float* __restrict__ in, float* __restrict__ out, int n)
{
    __shared__ float s[BLOCK + 2 * R];
    const int base = blockIdx.x * BLOCK;
    for (int l = threadIdx.x; l < BLOCK + 2 * R; l += BLOCK) s[l] = load0(in, base - R + l, n);
    __syncthreads();
    const int i = base + threadIdx.x;
    if (i < n) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = -R; j <= R; ++j) acc += c_w[j + R] * s[threadIdx.x + R + j];
        out[i] = acc;
    }
}


// ============================================================
// 8. COMPILE-TIME WEIGHTS
// ============================================================
// Definition: the weights are a constexpr function of (R, j); with the loop
//   fully unrolled, each becomes an IMMEDIATE operand of the FMA.
// Idea: zero memory traffic and zero load instructions for the weights.
// What it does: strategy 5 with wgt(R, j) inlined.
// Advantages: the cheapest possible weights (common in real codes: finite
//   difference coefficients, fixed blur filters).
// Disadvantages: one kernel instantiation per filter; not for runtime weights.

template <int R>
__global__ void __launch_bounds__(BLOCK)
st_constexpr(const float* __restrict__ in, float* __restrict__ out, int n)
{
    __shared__ float s[BLOCK + 2 * R];
    const int base = blockIdx.x * BLOCK;
    for (int l = threadIdx.x; l < BLOCK + 2 * R; l += BLOCK) s[l] = load0(in, base - R + l, n);
    __syncthreads();
    const int i = base + threadIdx.x;
    if (i < n) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = -R; j <= R; ++j) acc += wgt(R, j) * s[threadIdx.x + R + j];
        out[i] = acc;
    }
}


// ============================================================
// 9. float4: 4 OUTPUTS PER THREAD
// ============================================================
// Definition: each thread loads/stores 16 bytes and computes 4 consecutive outputs.
// Idea: 4x fewer memory instructions; the halo is padded to 4 elements
//   (R <= 4) so the whole tile [base-4, base+1024+4) is loaded as aligned float4.
// What it does: tile of 1024 outputs per block; s[] = 258 float4; each
//   thread reads its 4 + 2R neighbors from shared memory, writes one float4.
// Advantages: fewer instructions on the critical path; aligned 128-bit loads.
// Disadvantages: needs N % 4 == 0 and 16-byte alignment; R <= 4 here.

template <int R>
__global__ void __launch_bounds__(BLOCK)
st_float4(const float* __restrict__ in, float* __restrict__ out, int n)
{
    static_assert(R <= 4, "halo padded to one float4");
    constexpr int TILE = BLOCK * 4;
    __shared__ __align__(16) float s[TILE + 8];
    const int base = blockIdx.x * TILE;
    const int n4 = n / 4;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    for (int q = threadIdx.x; q < (TILE + 8) / 4; q += BLOCK) {
        const int g4 = base / 4 - 1 + q;
        const float4 v = (g4 >= 0 && g4 < n4) ? in4[g4] : make_float4(0.f, 0.f, 0.f, 0.f);
        reinterpret_cast<float4*>(s)[q] = v;
    }
    __syncthreads();
    const int i0 = base + threadIdx.x * 4;
    if (i0 >= n) return;
    float r[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = -R; j <= R; ++j) acc += wgt(R, j) * s[4 + threadIdx.x * 4 + q + j];
        r[q] = acc;
    }
    reinterpret_cast<float4*>(out)[i0 / 4] = make_float4(r[0], r[1], r[2], r[3]);
}


// ============================================================
// 10. THREAD COARSENING: 8 OUTPUTS FROM A REGISTER WINDOW
// ============================================================
// Definition: each thread computes COARSE = 8 consecutive outputs.
// Idea: read the 8 + 2R inputs ONCE from shared memory into registers, then
//   do all 8 * (2R+1) FMAs from registers: shared reads per output drop
//   from 2R+1 to (8 + 2R) / 8.
// What it does: tile of 2048 outputs (+4 pad each side, float4 loads);
//   each thread reads 4 float4 (16 floats) of its window, computes 8
//   outputs, stores 2 float4.
// Advantages: the register file becomes the innermost cache (same idea as
//   GEMM's register tiling).
// Disadvantages: more registers; fewer threads per element (needs enough
//   blocks to fill the GPU).

template <int R>
__global__ void __launch_bounds__(BLOCK)
st_coarse(const float* __restrict__ in, float* __restrict__ out, int n)
{
    static_assert(R <= 4, "window = 4 float4");
    constexpr int C = 8;
    constexpr int TILE = BLOCK * C;
    __shared__ __align__(16) float s[TILE + 8];
    const int base = blockIdx.x * TILE;
    const int n4 = n / 4;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    for (int q = threadIdx.x; q < (TILE + 8) / 4; q += BLOCK) {
        const int g4 = base / 4 - 1 + q;
        reinterpret_cast<float4*>(s)[q] = (g4 >= 0 && g4 < n4) ? in4[g4] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
    const int i0 = base + threadIdx.x * C;
    if (i0 >= n) return;
    float win[16];                                                // s[tid*8 .. tid*8+15] = in[i0-4 .. i0+11]
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 v = reinterpret_cast<const float4*>(s)[threadIdx.x * 2 + q];
        win[4 * q + 0] = v.x; win[4 * q + 1] = v.y; win[4 * q + 2] = v.z; win[4 * q + 3] = v.w;
    }
    float r[C];
    #pragma unroll
    for (int q = 0; q < C; ++q) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = -R; j <= R; ++j) acc += wgt(R, j) * win[4 + q + j];
        r[q] = acc;
    }
    float4* o4 = reinterpret_cast<float4*>(out);
    o4[i0 / 4]     = make_float4(r[0], r[1], r[2], r[3]);
    o4[i0 / 4 + 1] = make_float4(r[4], r[5], r[6], r[7]);
}


// ============================================================
// 11. WARP SHUFFLE HALO (no shared memory)
// ============================================================
// Definition: each lane holds 4 inputs (one float4) in registers; the left
//   and right neighbors it needs live in lanes - 1 and + 1.
// Idea: get them with __shfl_up_sync / __shfl_down_sync (register to
//   register, no shared memory, no __syncthreads). Only lane 0 and lane 31
//   need data outside the warp: they load one extra float4 from global.
// What it does: warp covers 128 outputs; left4 = shfl_up(mine, 1)
//   (lane 0: load the float4 before the warp); right4 = shfl_down(mine, 1)
//   (lane 31: load the float4 after); 12-element window in registers.
// Advantages: no shared memory (occupancy), no block barriers, minimal latency.
// Disadvantages: R <= 4 for a one-float4 neighborhood; 8 shuffles per lane.

template <int R>
__global__ void __launch_bounds__(BLOCK)
st_shuffle(const float* __restrict__ in, float* __restrict__ out, int n)
{
    static_assert(R <= 4, "neighbors fit in the adjacent lanes' float4");
    const int lane = threadIdx.x & 31;
    const int n4 = n / 4;
    const int g4 = blockIdx.x * BLOCK + threadIdx.x;              // float4 index (warp-contiguous)
    const float4* in4 = reinterpret_cast<const float4*>(in);
    const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 mine = (g4 < n4) ? in4[g4] : zero;
    float4 left, right;
    left.x  = __shfl_up_sync(FULL_MASK, mine.x, 1);   left.y  = __shfl_up_sync(FULL_MASK, mine.y, 1);
    left.z  = __shfl_up_sync(FULL_MASK, mine.z, 1);   left.w  = __shfl_up_sync(FULL_MASK, mine.w, 1);
    right.x = __shfl_down_sync(FULL_MASK, mine.x, 1); right.y = __shfl_down_sync(FULL_MASK, mine.y, 1);
    right.z = __shfl_down_sync(FULL_MASK, mine.z, 1); right.w = __shfl_down_sync(FULL_MASK, mine.w, 1);
    if (lane == 0)  left  = (g4 - 1 >= 0 && g4 - 1 < n4) ? in4[g4 - 1] : zero;
    if (lane == 31) right = (g4 + 1 < n4) ? in4[g4 + 1] : zero;
    if (g4 >= n4) return;
    const float win[12] = {left.x, left.y, left.z, left.w, mine.x, mine.y, mine.z, mine.w,
                           right.x, right.y, right.z, right.w};
    float r[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = -R; j <= R; ++j) acc += wgt(R, j) * win[4 + q + j];
        r[q] = acc;
    }
    reinterpret_cast<float4*>(out)[g4] = make_float4(r[0], r[1], r[2], r[3]);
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

template <int R>
static bool run_radius(int n, float* d_in, float* d_out, float* d_w, const std::vector<float>& h_in,
                       double peakGBs, bool full_table, std::vector<float>& gbs_out)
{
    // weights (runtime copies for strategies that read them from memory)
    std::vector<float> w(2 * R + 1);
    for (int j = -R; j <= R; ++j) w[j + R] = wgt(R, j);
    CUDA_CHECK(cudaMemcpy(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(c_w, w.data(), w.size() * sizeof(float)));

    std::vector<float> ref(n);
    for (int i = 0; i < n; ++i) {
        float acc = 0.0f;
        for (int j = -R; j <= R; ++j) { const int k = i + j; acc += w[j + R] * ((k >= 0 && k < n) ? h_in[k] : 0.0f); }
        ref[i] = acc;
    }

    const int g1 = (n + BLOCK - 1) / BLOCK;
    const std::vector<Strategy> st = {
        {"1. One thread, sequential",                 [&]() { st_sequential<R><<<1, 1>>>(d_in, d_out, d_w, n); }},
        {"2. Naive (global inputs + weights)",        [&]() { st_naive<R><<<g1, BLOCK>>>(d_in, d_out, d_w, n); }},
        {"3. Read-only cache (__ldg)",                [&]() { st_readonly<R><<<g1, BLOCK>>>(d_in, d_out, d_w, n); }},
        {"4. Shared tile, threads = input tile",      [&]() { st_tile_input<R><<<(n + BLOCK - 2 * R - 1) / (BLOCK - 2 * R), BLOCK>>>(d_in, d_out, d_w, n); }},
        {"5. Shared tile, threads = output tile",     [&]() { st_tile_output<R><<<g1, BLOCK>>>(d_in, d_out, d_w, n); }},
        {"6. Cached halo (L1/L2)",                    [&]() { st_cached_halo<R><<<g1, BLOCK>>>(d_in, d_out, d_w, n); }},
        {"7. + constant-memory weights",              [&]() { st_constant<R><<<g1, BLOCK>>>(d_in, d_out, n); }},
        {"8. + compile-time weights",                 [&]() { st_constexpr<R><<<g1, BLOCK>>>(d_in, d_out, n); }},
        {"9. float4, 4 outputs / thread",             [&]() { st_float4<R><<<(n + BLOCK * 4 - 1) / (BLOCK * 4), BLOCK>>>(d_in, d_out, n); }},
        {"10. Coarsening, 8 outputs / thread",        [&]() { st_coarse<R><<<(n + BLOCK * 8 - 1) / (BLOCK * 8), BLOCK>>>(d_in, d_out, n); }},
        {"11. Warp-shuffle halo (no smem)",           [&]() { st_shuffle<R><<<(n / 4 + BLOCK - 1) / BLOCK, BLOCK>>>(d_in, d_out, n); }},
    };

    bool all_ok = true;
    std::vector<float> got(n);
    if (full_table) {
        std::printf("R = %d (%d-point stencil), N = %d\n", R, 2 * R + 1, n);
        std::printf("%-44s %10s %10s %10s %10s\n", "Strategy", "ms", "GB/s", "% peak", "max err");
        std::printf("%s\n", std::string(90, '-').c_str());
    }
    gbs_out.clear();
    for (size_t s = 0; s < st.size(); ++s) {
        CUDA_CHECK(cudaMemset(d_out, 0, n * sizeof(float)));
        st[s].run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
        double err = 0;
        for (int i = 0; i < n; ++i) err = std::max(err, static_cast<double>(std::fabs(got[i] - ref[i])));
        const bool ok = err < 1e-5;
        all_ok = all_ok && ok;
        const float ms = benchmark(st[s].run);
        const double gbs = 8.0 * n / (ms * 1e-3) / 1e9;
        gbs_out.push_back(gbs);
        if (full_table)
            std::printf("%-44s %10.3f %10.1f %9.1f%% %10.2e %s\n", st[s].name, ms, gbs, 100.0 * gbs / peakGBs, err, ok ? "OK" : "!!");
        else if (!ok)
            std::printf("   R=%d %s FAILED (err %.2e)\n", R, st[s].name, err);
    }
    return all_ok;
}


int main()
{
    const int N = 1 << 26;                                         // 64M floats = 256 MB

    int dev = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;
    std::printf("GPU: %s, peak DRAM ~ %.0f GB/s. GB/s counts the minimum traffic 8N bytes.\n\n", prop.name, peakGBs);

    std::vector<float> h_in(N);
    uint32_t s = 7u;
    for (auto& v : h_in) { s = s * 1664525u + 1013904223u; v = ((s >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f; }

    float *d_in, *d_out, *d_w;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, (2 * RMAX + 1) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    bool ok = true;
    std::vector<float> g1, g2, g4;
    ok &= run_radius<2>(N, d_in, d_out, d_w, h_in, peakGBs, true, g2);     // main table (5-point)
    ok &= run_radius<1>(N, d_in, d_out, d_w, h_in, peakGBs, false, g1);
    ok &= run_radius<4>(N, d_in, d_out, d_w, h_in, peakGBs, false, g4);

    // 12. Radius sweep
    const char* names[] = {"1. sequential", "2. naive", "3. read-only", "4. tile = input", "5. tile = output",
                           "6. cached halo", "7. constant w", "8. constexpr w", "9. float4", "10. coarsening", "11. shuffle"};
    std::printf("\n12. Radius sweep (GB/s)\n%-24s %10s %10s %10s\n", "Strategy", "R=1", "R=2", "R=4");
    for (size_t i = 0; i < g2.size(); ++i) std::printf("%-24s %10.1f %10.1f %10.1f\n", names[i], g1[i], g2[i], g4[i]);

    std::printf("\n%s\n", ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_w));
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — 1D STENCIL
// ============================================================================
//
//  #   | Strategy                    | Where the 2R+1 reads come from | Weights from   | Sync | Use when
//  ----+-----------------------------+--------------------------------+----------------+------+------------------------------
//  1   | sequential                  | global, one thread             | global         | —    | reference
//  2   | naive                       | global (L1/L2 catch reuse)     | global         | no   | quick baseline
//  3   | read-only __ldg             | read-only cache                | read-only      | no   | aliasing unclear to compiler
//  4   | tile = input                | shared                         | global         | 1    | simplest tiled code
//  5   | tile = output               | shared                         | global         | 1    | all threads compute
//  6   | cached halo                 | shared + L1 for the halo       | global         | 1    | simple, small smem
//  7   | constant weights            | shared                         | constant (bc.) | 1    | runtime weights
//  8   | constexpr weights           | shared                         | immediates     | 1    | fixed filters
//  9   | float4                      | shared, 128-bit loads          | immediates     | 1    | aligned data
//  10  | coarsening x8               | REGISTERS (window)             | immediates     | 1    | best memory efficiency
//  11  | warp shuffle                | REGISTERS of neighbor lanes    | immediates     | none | DEFAULT for small R
//  12  | radius sweep                | —                              | —              | —    | halo cost grows with R
//  13  | % of DRAM peak              | —                              | —              | —    | the real target (~80-90%)
//
//  THE LESSONS:
//    1. A stencil is a Map with REUSE: each input is needed 2R+1 times.
//       Move the reuse into fast memory: shared tile -> registers -> lanes.
//    2. The halo is the price of tiling: (tile + 2R) / tile loads per output.
//    3. Weights: constant memory (broadcast) or, better, compile-time immediates.
//    4. Memory-bound: the winners are the ones with the FEWEST INSTRUCTIONS per
//       byte (float4, coarsening, shuffles), all close to DRAM bandwidth.
// ============================================================================
