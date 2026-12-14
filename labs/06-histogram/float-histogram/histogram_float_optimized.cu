// ============================================================================
//  FLOAT HISTOGRAM: EVEN BINS, NON-UNIFORM BINS, WEIGHTED — OPTIMIZATION STRATEGIES
// ============================================================================
//  Three variants met in practice (data analysis, physics, ML tooling):
//    EVEN   : B equal-width bins over [lo, hi):   bin = floor((x - lo) * B / (hi - lo))
//    RANGE  : B bins with arbitrary sorted edges e[0..B]: bin = largest b with e[b] <= x
//             (log-spaced, quantile bins, ...): a BINARY SEARCH per sample
//    WEIGHTED: hist[bin] += w[i] (float): a sum per bin, not a count
//  Samples outside the range are dropped (like numpy / CUB).
//
//  What is NEW:
//    1. The BIN COMPUTATION can cost more than the atomic: a binary search
//       over 1025 edges is 10 dependent loads per sample. Where the edges
//       live (global / shared / constant memory) matters.
//    2. FLOAT ATOMICS ARE NOT DETERMINISTIC: the order of additions changes
//       run to run, and float addition is not associative -> the weighted
//       histogram differs in its last bits between runs. Fix: accumulate in
//       64-bit FIXED POINT with integer atomics (integer addition IS
//       associative) and convert at the end.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_float_optimized.cu -o hist_float
//  Run:     ./hist_float
//
//  Strategy list:
//   BASIC
//     1. One thread, sequential (even bins)
//     2. Even bins, global atomics
//     3. Even bins, shared-memory privatization (1024 bins = 4 KB per block)
//   ADVANCED
//     4. Range bins, binary search with the edges in global memory (__ldg)
//     5. Range bins, edges copied to shared memory, branchless binary search
//     6. Range bins, edges in constant memory (divergent addresses: serialized)
//     7. Weighted, privatized float atomics (fast, NOT bitwise reproducible)
//     8. Weighted, 64-bit fixed-point integer atomics (deterministic)
//     9. CUB HistogramEven / HistogramRange
//   COMBINED
//    10. Determinism check: weighted strategies run twice, bits compared
//    11. Accuracy of the weighted sums vs a double-precision reference
// ============================================================================

#include <cuda_runtime.h>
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

constexpr int B = 1024;                         // bins (power of two: fixed-step binary search)
constexpr int LOG2B = 10;
constexpr int BLOCK = 256;
constexpr float LO = -4.0f, HI = 4.0f;
constexpr double FIX = 4294967296.0;            // 2^32: fixed-point scale for weights in [0, 1)

__constant__ float c_edges[B + 1];

__host__ __device__ __forceinline__ int even_bin(float x)
{
    if (!(x >= LO && x < HI)) return -1;                          // also drops NaN
    const int b = static_cast<int>((x - LO) * (B / (HI - LO)));
    return b < B ? b : B - 1;
}

// Largest b in [0, B) with e[b] <= x, or -1 if x is outside [e[0], e[B]).
template <typename EdgeRead>
__host__ __device__ __forceinline__ int range_bin(float x, float e0, float eB, EdgeRead e)
{
    if (!(x >= e0 && x < eB)) return -1;
    int lo = 0;
    #pragma unroll
    for (int step = B / 2; step > 0; step >>= 1)
        if (e(lo + step) <= x) lo += step;                       // lo + step < B always
    return lo;
}


// ============================================================
// 1 / 2 / 3. EVEN BINS: SEQUENTIAL, GLOBAL, SHARED
// ============================================================
// 1: reference. 2: thread per sample, global atomic.
// 3: block-private 1024 bins in shared memory (4 KB), grid-stride, merged
//    with one global atomic per non-empty bin per block.

__global__ void f_sequential(const float* __restrict__ x, unsigned* __restrict__ hist, size_t n)
{
    for (size_t i = 0; i < n; ++i) { const int b = even_bin(x[i]); if (b >= 0) hist[b]++; }
}

__global__ void __launch_bounds__(BLOCK)
f_even_global(const float* __restrict__ x, unsigned* __restrict__ hist, size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= n) return;
    const int b = even_bin(x[i]);
    if (b >= 0) atomicAdd(&hist[b], 1u);
}

__global__ void __launch_bounds__(BLOCK)
f_even_shared(const float* __restrict__ x, unsigned* __restrict__ hist, size_t n)
{
    __shared__ unsigned s[B];
    for (int q = threadIdx.x; q < B; q += BLOCK) s[q] = 0;
    __syncthreads();
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK) {
        const int b = even_bin(x[i]);
        if (b >= 0) atomicAdd(&s[b], 1u);
    }
    __syncthreads();
    for (int q = threadIdx.x; q < B; q += BLOCK) if (s[q]) atomicAdd(&hist[q], s[q]);
}


// ============================================================
// 4 / 5 / 6. RANGE BINS: WHERE THE EDGES LIVE
// ============================================================
// Definition: binary search over B+1 sorted edges, 10 fixed steps.
// 4 (GLOBAL): edges read with __ldg: 10 dependent loads per sample, mostly
//   L1 hits (4 KB of edges), but each costs L1 latency.
// 5 (SHARED): the block copies the edges to shared memory once; the 10
//   reads become shared loads (lower latency). Lanes reading different
//   edges hit different banks most of the time.
// 6 (CONSTANT): edges in __constant__: perfect when all lanes read the SAME
//   address, but a binary search sends lanes to DIFFERENT edges after the
//   first steps -> the constant cache serializes the distinct addresses.
//   Included to show when constant memory is the wrong choice.
// Advantages (5): best general choice. Disadvantages: the search itself
//   dominates; for even-ish bins, compute the bin directly (strategy 3).

enum EdgePlace { EDGES_GLOBAL, EDGES_SHARED, EDGES_CONST };

template <EdgePlace P>
__global__ void __launch_bounds__(BLOCK)
f_range(const float* __restrict__ x, const float* __restrict__ edges, unsigned* __restrict__ hist, size_t n)
{
    __shared__ unsigned s[B];
    __shared__ float se[P == EDGES_SHARED ? B + 1 : 1];
    for (int q = threadIdx.x; q < B; q += BLOCK) s[q] = 0;
    if (P == EDGES_SHARED) for (int q = threadIdx.x; q <= B; q += BLOCK) se[q] = edges[q];
    __syncthreads();
    const float e0 = P == EDGES_CONST ? c_edges[0] : __ldg(&edges[0]);
    const float eB = P == EDGES_CONST ? c_edges[B] : __ldg(&edges[B]);
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK) {
        int b;
        if (P == EDGES_GLOBAL)      b = range_bin(x[i], e0, eB, [&](int k) { return __ldg(&edges[k]); });
        else if (P == EDGES_SHARED) b = range_bin(x[i], e0, eB, [&](int k) { return se[k]; });
        else                        b = range_bin(x[i], e0, eB, [&](int k) { return c_edges[k]; });
        if (b >= 0) atomicAdd(&s[b], 1u);
    }
    __syncthreads();
    for (int q = threadIdx.x; q < B; q += BLOCK) if (s[q]) atomicAdd(&hist[q], s[q]);
}


// ============================================================
// 7. WEIGHTED, PRIVATIZED FLOAT ATOMICS
// ============================================================
// Definition: shared float bins, atomicAdd(float), merged with global float atomics.
// Idea: the same structure as counting.
// Disadvantages: the summation ORDER depends on scheduling -> the last bits
//   change from run to run (strategy 10 shows it). Fine for plots, a
//   problem for reproducible training/evaluation and for tests.

__global__ void __launch_bounds__(BLOCK)
f_weighted_float(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ hist, size_t n)
{
    __shared__ float s[B];
    for (int q = threadIdx.x; q < B; q += BLOCK) s[q] = 0.0f;
    __syncthreads();
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK) {
        const int b = even_bin(x[i]);
        if (b >= 0) atomicAdd(&s[b], w[i]);
    }
    __syncthreads();
    for (int q = threadIdx.x; q < B; q += BLOCK) if (s[q] != 0.0f) atomicAdd(&hist[q], s[q]);
}


// ============================================================
// 8. WEIGHTED, 64-BIT FIXED-POINT INTEGER ATOMICS (deterministic)
// ============================================================
// Definition: each weight w in [0, 1) is converted to an integer
//   round(w * 2^32) and accumulated with 64-bit integer atomics (shared,
//   then global); the host divides by 2^32 at the end.
// Idea: integer addition is associative, so ANY order gives the same bits.
//   Range: 2^25 samples x 2^32 < 2^57, no overflow. Precision: 2^-32 per
//   sample (far finer than float's 2^-24 relative).
// Advantages: bitwise reproducible, and more accurate than float sums.
// Disadvantages: needs a known weight range; 64-bit atomics; a conversion.

__global__ void __launch_bounds__(BLOCK)
f_weighted_fixed(const float* __restrict__ x, const float* __restrict__ w, unsigned long long* __restrict__ hist, size_t n)
{
    __shared__ unsigned long long s[B];
    for (int q = threadIdx.x; q < B; q += BLOCK) s[q] = 0ull;
    __syncthreads();
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK) {
        const int b = even_bin(x[i]);
        if (b >= 0) atomicAdd(&s[b], static_cast<unsigned long long>(__double2ull_rn(static_cast<double>(w[i]) * FIX)));
    }
    __syncthreads();
    for (int q = threadIdx.x; q < B; q += BLOCK) if (s[q]) atomicAdd(&hist[q], s[q]);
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
    const size_t N = size_t(1) << 25;
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s. N = %zu float samples, %d bins. GB/s = bytes read (4 or 8 per sample) / time.\n\n", prop.name, N, B);

    // ---- non-uniform edges over [LO, HI): denser near 0 (quadratic spacing) ----
    std::vector<float> edges(B + 1);
    for (int k = 0; k <= B; ++k) {
        const double t = (k - B / 2) / static_cast<double>(B / 2);      // -1 .. 1
        edges[k] = static_cast<float>(HI * (t < 0 ? -t * t : t * t));
    }
    edges[0] = LO; edges[B] = HI;

    // ---- samples placed strictly inside a bin (no edge ambiguity), ~1% out of range ----
    std::vector<float> hx(N), hxr(N), hw(N);
    std::vector<unsigned> ref_even(B, 0), ref_range(B, 0);
    std::vector<double> ref_w(B, 0.0);
    uint32_t s = 2025u;
    auto u01 = [&]() { s = s * 1664525u + 1013904223u; return ((s >> 8) + 0.5) / 16777216.0; };
    for (size_t i = 0; i < N; ++i) {
        const bool out = u01() < 0.01;
        // even-bin sample: a Gaussian-ish bin index, placed at 1%..99% of the bin
        const double g = (u01() + u01() + u01() - 1.5) * 1.6;                       // ~N(0, 0.8), mostly |g| < 2.4
        int b = static_cast<int>((g - LO) * B / (HI - LO));
        b = std::min(B - 1, std::max(0, b));
        hx[i] = out ? 5.0f + static_cast<float>(u01()) : static_cast<float>(LO + (b + 0.01 + 0.98 * u01()) * (HI - LO) / B);
        // range-bin sample: inside bin rb of the non-uniform edges
        const int rb = static_cast<int>(u01() * B) % B;
        hxr[i] = out ? -5.0f : static_cast<float>(edges[rb] + (0.01 + 0.98 * u01()) * (edges[rb + 1] - edges[rb]));
        hw[i] = static_cast<float>(u01() * 0.999);
        const int be = even_bin(hx[i]);
        if (be >= 0) { ref_even[be]++; ref_w[be] += static_cast<double>(hw[i]); }
        const int br = range_bin(hxr[i], edges[0], edges[B], [&](int k) { return edges[k]; });
        if (br >= 0) ref_range[br]++;
    }

    float *d_x, *d_xr, *d_w, *d_edges, *d_whist;
    unsigned* d_hist;
    unsigned long long* d_fix;
    CUDA_CHECK(cudaMalloc(&d_x, N * 4)); CUDA_CHECK(cudaMalloc(&d_xr, N * 4)); CUDA_CHECK(cudaMalloc(&d_w, N * 4));
    CUDA_CHECK(cudaMalloc(&d_edges, (B + 1) * 4)); CUDA_CHECK(cudaMalloc(&d_hist, B * 4));
    CUDA_CHECK(cudaMalloc(&d_whist, B * 4)); CUDA_CHECK(cudaMalloc(&d_fix, B * 8));
    CUDA_CHECK(cudaMemcpy(d_x, hx.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xr, hxr.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, hw.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_edges, edges.data(), (B + 1) * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(c_edges, edges.data(), (B + 1) * 4));

    size_t cb1 = 0, cb2 = 0;
    CUDA_CHECK(cub::DeviceHistogram::HistogramEven(nullptr, cb1, d_x, d_hist, B + 1, LO, HI, static_cast<int>(N)));
    CUDA_CHECK(cub::DeviceHistogram::HistogramRange(nullptr, cb2, d_xr, d_hist, B + 1, d_edges, static_cast<int>(N)));
    const size_t cub_bytes = std::max(cb1, cb2);
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    const unsigned g1 = static_cast<unsigned>((N + BLOCK - 1) / BLOCK);
    const int gS = grid_for(f_even_shared, numSMs), gR = grid_for(f_range<EDGES_SHARED>, numSMs);
    const int gWf = grid_for(f_weighted_float, numSMs), gWx = grid_for(f_weighted_fixed, numSMs);
    auto zero = [&]() { CUDA_CHECK(cudaMemsetAsync(d_hist, 0, B * 4)); };

    enum Kind { EVEN, RANGE };
    struct Strategy { const char* name; Kind kind; std::function<void()> run; };
    const std::vector<Strategy> st = {
        {"1. One thread, sequential (even)",        EVEN,  [&]() { zero(); f_sequential<<<1, 1>>>(d_x, d_hist, N); }},
        {"2. Even bins, global atomics",            EVEN,  [&]() { zero(); f_even_global<<<g1, BLOCK>>>(d_x, d_hist, N); }},
        {"3. Even bins, shared privatization",      EVEN,  [&]() { zero(); f_even_shared<<<gS, BLOCK>>>(d_x, d_hist, N); }},
        {"4. Range bins, edges in global (__ldg)",  RANGE, [&]() { zero(); f_range<EDGES_GLOBAL><<<gR, BLOCK>>>(d_xr, d_edges, d_hist, N); }},
        {"5. Range bins, edges in shared",          RANGE, [&]() { zero(); f_range<EDGES_SHARED><<<gR, BLOCK>>>(d_xr, d_edges, d_hist, N); }},
        {"6. Range bins, edges in constant",        RANGE, [&]() { zero(); f_range<EDGES_CONST><<<gR, BLOCK>>>(d_xr, d_edges, d_hist, N); }},
        {"9a. CUB HistogramEven",                   EVEN,  [&]() { zero(); size_t b = cub_bytes; CUDA_CHECK(cub::DeviceHistogram::HistogramEven(d_cub, b, d_x, d_hist, B + 1, LO, HI, static_cast<int>(N))); }},
        {"9b. CUB HistogramRange",                  RANGE, [&]() { zero(); size_t b = cub_bytes; CUDA_CHECK(cub::DeviceHistogram::HistogramRange(d_cub, b, d_xr, d_hist, B + 1, d_edges, static_cast<int>(N))); }},
    };

    bool all_ok = true;
    std::vector<unsigned> got(B);
    std::printf("%-44s %10s %10s %8s\n", "Counting strategy", "ms", "GB/s", "exact");
    std::printf("%s\n", std::string(76, '-').c_str());
    for (const Strategy& x : st) {
        x.run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_hist, B * 4, cudaMemcpyDeviceToHost));
        const bool ok = got == (x.kind == EVEN ? ref_even : ref_range);
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        std::printf("%-44s %10.3f %10.1f %8s\n", x.name, ms, 4.0 * N / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
    }

    // ---------------- 7 / 8 + 10 / 11: weighted ----------------
    std::printf("\n%-44s %10s %10s %14s %12s\n", "Weighted strategy", "ms", "GB/s", "max rel error", "repeatable");
    std::printf("%s\n", std::string(94, '-').c_str());
    std::vector<float> wf1(B), wf2(B);
    std::vector<unsigned long long> fx1(B), fx2(B);
    auto run_float = [&]() { CUDA_CHECK(cudaMemsetAsync(d_whist, 0, B * 4)); f_weighted_float<<<gWf, BLOCK>>>(d_x, d_w, d_whist, N); };
    auto run_fixed = [&]() { CUDA_CHECK(cudaMemsetAsync(d_fix, 0, B * 8)); f_weighted_fixed<<<gWx, BLOCK>>>(d_x, d_w, d_fix, N); };
    auto rel = [&](auto value_of) {
        double e = 0;
        for (int b = 0; b < B; ++b) if (ref_w[b] > 0) e = std::max(e, std::fabs(value_of(b) - ref_w[b]) / ref_w[b]);
        return e;
    };
    for (int pass = 0; pass < 2; ++pass) {
        run_float(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(pass ? wf2.data() : wf1.data(), d_whist, B * 4, cudaMemcpyDeviceToHost));
        run_fixed(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(pass ? fx2.data() : fx1.data(), d_fix, B * 8, cudaMemcpyDeviceToHost));
    }
    {
        const double e = rel([&](int b) { return static_cast<double>(wf1[b]); });
        const bool rep = std::memcmp(wf1.data(), wf2.data(), B * 4) == 0;
        const float ms = benchmark(run_float);
        all_ok = all_ok && e < 1e-3;
        std::printf("%-44s %10.3f %10.1f %14.2e %12s\n", "7. Float atomics (privatized)", ms, 8.0 * N / (ms * 1e-3) / 1e9, e, rep ? "yes" : "NO");
    }
    {
        const double e = rel([&](int b) { return fx1[b] / FIX; });
        const bool rep = fx1 == fx2;
        const float ms = benchmark(run_fixed);
        all_ok = all_ok && e < 1e-7 && rep;
        std::printf("%-44s %10.3f %10.1f %14.2e %12s\n", "8. 64-bit fixed-point atomics", ms, 8.0 * N / (ms * 1e-3) / 1e9, e, rep ? "yes" : "NO");
    }
    std::printf("\n10/11. Float atomics may print 'NO' (bits differ between runs); fixed point is exact to 2^-32 per sample.\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_xr), static_cast<void*>(d_w), static_cast<void*>(d_edges),
                    static_cast<void*>(d_hist), static_cast<void*>(d_whist), static_cast<void*>(d_fix), d_cub})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — FLOAT HISTOGRAM
// ============================================================================
//
//  #  | Strategy                    | Bin computation          | Accumulator           | Deterministic | Use when
//  ---+-----------------------------+--------------------------+-----------------------+---------------+-------------------------
//  1  | sequential                  | arithmetic               | global                | yes           | reference
//  2  | even, global atomics        | arithmetic               | global u32            | yes (ints)    | never
//  3  | even, shared                | arithmetic               | shared u32            | yes (ints)    | DEFAULT for even bins
//  4  | range, edges global         | 10-step search, L1       | shared u32            | yes           | baseline
//  5  | range, edges shared         | 10-step search, smem     | shared u32            | yes           | DEFAULT for range bins
//  6  | range, edges constant       | serialized when lanes differ | shared u32        | yes           | never for searches
//  7  | weighted, float atomics     | arithmetic               | shared/global float   | NO            | plots, approximate stats
//  8  | weighted, fixed point       | arithmetic               | shared/global u64     | YES           | reproducible results
//  9  | CUB Even / Range            | library                  | library               | yes (counts)  | production
//
//  THE LESSONS:
//    1. The bin computation can dominate: compute it directly when bins are even.
//    2. Constant memory is for uniform reads; data-dependent addresses serialize.
//    3. Float atomics give different bits each run; integer (fixed-point)
//       accumulation is associative, hence reproducible and more accurate.
// ============================================================================
