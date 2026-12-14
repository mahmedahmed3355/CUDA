// ============================================================================
//  JOINT HISTOGRAM (2D, 256 x 256) + MUTUAL INFORMATION — OPTIMIZATION STRATEGIES
// ============================================================================
//  Problem: two aligned 8-bit images A and B (4096 x 4096). The joint
//  histogram H[a][b] counts pixels where A = a and B = b: 65,536 bins.
//  From it: MUTUAL INFORMATION
//      MI = sum_ab p(a,b) * log( p(a,b) / (p(a) p(b)) )
//  the standard similarity measure for MEDICAL IMAGE REGISTRATION (CT vs
//  MRI: intensities differ but are statistically related). A registration
//  loop recomputes MI for every candidate transform: the joint histogram is
//  the hot kernel.
//
//  What is NEW:
//    1. 65,536 bins x 4 B = 256 KB: a private uint32 copy does NOT fit in
//       shared memory (max 227 KB on H100, 163 KB on A100, 99 KB on RTX 4090).
//    2. Answers: fewer bins (64 x 64 is common in registration), SMALLER
//       COUNTERS (16-bit packed: 128 KB, fits A100/H100 with opt-in), or
//       passes over row ranges.
//    3. The structure of the data decides the cost: CORRELATED images put
//       all counts near the diagonal (few hot bins -> contention, but a
//       sparse merge); INDEPENDENT images spread over all 65K bins (no
//       contention, but every block merges ~65K non-zero bins).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_joint_optimized.cu -o hist_joint
//  Run:     ./hist_joint
//
//  Strategy list:
//   BASIC
//     1. One thread, sequential
//     2. Global atomics on 65,536 bins
//     3. Reduced bins 64 x 64 (a>>2, b>>2) in shared memory (16 KB) — a DIFFERENT, coarser histogram
//   ADVANCED
//     4. Multi-pass row ranges: pass p counts rows a in [p*R, (p+1)*R) in shared memory
//     5. 16-bit packed counters: full 256 x 256 in 128 KB opt-in shared memory,
//        <= 65,280 pixels per block so a counter cannot overflow (skipped if too little shared memory)
//     6. Warp aggregation (__match_any_sync on the 16-bit key) + global atomics
//   COMBINED
//     7. Mutual information on the GPU from the joint histogram (one block)
//     8. Sweep: correlated (CT/MRI-like) vs independent images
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

constexpr int BINS = 256 * 256;
constexpr int BLOCK = 256;
constexpr int PACKED_PIXELS = 255 * BLOCK;      // 65,280 < 65,536: one 16-bit counter cannot overflow
constexpr unsigned FULL_MASK = 0xffffffffu;


// ============================================================
// 1 / 2. SEQUENTIAL, GLOBAL ATOMICS
// ============================================================

__global__ void j_sequential(const uint8_t* __restrict__ A, const uint8_t* __restrict__ B, unsigned* __restrict__ H, size_t n)
{
    for (size_t i = 0; i < n; ++i) H[A[i] * 256 + B[i]]++;
}

// Thread per 4 pixels (uchar4 loads of both images), global atomics.
__global__ void __launch_bounds__(BLOCK)
j_global(const uchar4* __restrict__ A, const uchar4* __restrict__ B, unsigned* __restrict__ H, size_t n4)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= n4) return;
    const uchar4 a = A[i], b = B[i];
    atomicAdd(&H[a.x * 256 + b.x], 1u); atomicAdd(&H[a.y * 256 + b.y], 1u);
    atomicAdd(&H[a.z * 256 + b.z], 1u); atomicAdd(&H[a.w * 256 + b.w], 1u);
}


// ============================================================
// 3. REDUCED BINS 64 x 64 IN SHARED MEMORY
// ============================================================
// Definition: bin by (a >> 2, b >> 2): 4,096 bins = 16 KB private copy.
// Idea: registration rarely needs 256 levels per axis; 32-64 bins give a
//   smoother MI estimate with fewer samples. It is a different histogram,
//   validated against its own reference.
// Advantages: fits shared memory comfortably; fastest.
// Disadvantages: changes the result (coarser intensity resolution).

__global__ void __launch_bounds__(BLOCK)
j_reduced64(const uchar4* __restrict__ A, const uchar4* __restrict__ B, unsigned* __restrict__ H, size_t n4)
{
    __shared__ unsigned s[64 * 64];
    for (int q = threadIdx.x; q < 64 * 64; q += BLOCK) s[q] = 0;
    __syncthreads();
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n4; i += static_cast<size_t>(gridDim.x) * BLOCK) {
        const uchar4 a = A[i], b = B[i];
        atomicAdd(&s[(a.x >> 2) * 64 + (b.x >> 2)], 1u); atomicAdd(&s[(a.y >> 2) * 64 + (b.y >> 2)], 1u);
        atomicAdd(&s[(a.z >> 2) * 64 + (b.z >> 2)], 1u); atomicAdd(&s[(a.w >> 2) * 64 + (b.w >> 2)], 1u);
    }
    __syncthreads();
    for (int q = threadIdx.x; q < 64 * 64; q += BLOCK) if (s[q]) atomicAdd(&H[q], s[q]);
}


// ============================================================
// 4. MULTI-PASS ROW RANGES
// ============================================================
// Definition: pass p privatizes the rows a in [row0, row0 + R) of the joint
//   histogram (R x 256 counters, R chosen to fill the opt-in shared memory);
//   pixels with A outside the range are skipped.
// Advantages: full resolution, uint32 counters, shared atomics.
// Disadvantages: both images are re-read 256 / R times (~2 passes on H100,
//   ~3 on A100, ~6 at 48 KB).

__global__ void __launch_bounds__(BLOCK)
j_rows(const uchar4* __restrict__ A, const uchar4* __restrict__ B, unsigned* __restrict__ H, size_t n4, int row0, int R)
{
    extern __shared__ unsigned s[];
    for (int q = threadIdx.x; q < R * 256; q += BLOCK) s[q] = 0;
    __syncthreads();
    const unsigned r = static_cast<unsigned>(R);
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n4; i += static_cast<size_t>(gridDim.x) * BLOCK) {
        const uchar4 a = A[i], b = B[i];
        unsigned d;
        d = a.x - row0; if (d < r) atomicAdd(&s[d * 256 + b.x], 1u);
        d = a.y - row0; if (d < r) atomicAdd(&s[d * 256 + b.y], 1u);
        d = a.z - row0; if (d < r) atomicAdd(&s[d * 256 + b.z], 1u);
        d = a.w - row0; if (d < r) atomicAdd(&s[d * 256 + b.w], 1u);
    }
    __syncthreads();
    for (int q = threadIdx.x; q < R * 256 && row0 * 256 + q < BINS; q += BLOCK) if (s[q]) atomicAdd(&H[row0 * 256 + q], s[q]);
}


// ============================================================
// 5. 16-BIT PACKED COUNTERS (full resolution, one pass)
// ============================================================
// Definition: two 16-bit counters per 32-bit word: bin k lives in word k/2,
//   half k%2; increment = atomicAdd(&w[k >> 1], 1u << (16 * (k & 1))).
//   65,536 counters = 128 KB of opt-in shared memory. Each block handles at
//   most 65,280 pixels, so no counter exceeds 65,535 and never carries into
//   its neighbour.
// Idea: halve the counter size so the whole joint histogram fits on chip.
// Advantages: one pass, full resolution, shared atomics.
// Disadvantages: needs >= 128 KB shared (A100/H100, not consumer GPUs);
//   many blocks (one per 65K pixels) each merging up to 65K non-zero bins:
//   cheap for correlated images (sparse), expensive for independent ones.

__global__ void __launch_bounds__(BLOCK)
j_packed16(const uchar4* __restrict__ A, const uchar4* __restrict__ B, unsigned* __restrict__ H, size_t n4)
{
    extern __shared__ unsigned w[];                               // BINS / 2 words
    for (int q = threadIdx.x; q < BINS / 2; q += BLOCK) w[q] = 0;
    __syncthreads();
    const size_t begin = static_cast<size_t>(blockIdx.x) * (PACKED_PIXELS / 4);
    const size_t end = (begin + PACKED_PIXELS / 4 < n4) ? begin + PACKED_PIXELS / 4 : n4;
    for (size_t i = begin + threadIdx.x; i < end; i += BLOCK) {
        const uchar4 a = A[i], b = B[i];
        unsigned k;
        k = a.x * 256u + b.x; atomicAdd(&w[k >> 1], 1u << ((k & 1) * 16));
        k = a.y * 256u + b.y; atomicAdd(&w[k >> 1], 1u << ((k & 1) * 16));
        k = a.z * 256u + b.z; atomicAdd(&w[k >> 1], 1u << ((k & 1) * 16));
        k = a.w * 256u + b.w; atomicAdd(&w[k >> 1], 1u << ((k & 1) * 16));
    }
    __syncthreads();
    for (int q = threadIdx.x; q < BINS / 2; q += BLOCK) {
        const unsigned v = w[q];
        if (v & 0xffffu) atomicAdd(&H[2 * q], v & 0xffffu);
        if (v >> 16)     atomicAdd(&H[2 * q + 1], v >> 16);
    }
}


// ============================================================
// 6. WARP AGGREGATION + GLOBAL ATOMICS
// ============================================================
// Definition: key = a*256 + b; lanes with equal keys merged by
//   __match_any_sync; the leader adds the group size to global memory.
// Idea: correlated images (and flat regions) repeat the same (a, b) pair
//   inside a warp; independent noise rarely does.
// Advantages: one pass, no shared memory limit. Disadvantages: helps only
//   with repetition inside a warp.

__global__ void __launch_bounds__(BLOCK)
j_warp_agg(const uint8_t* __restrict__ A, const uint8_t* __restrict__ B, unsigned* __restrict__ H, size_t n)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (size_t i0 = static_cast<size_t>(blockIdx.x) * BLOCK + warp * 32; i0 < n; i0 += static_cast<size_t>(gridDim.x) * BLOCK) {
        const size_t i = i0 + lane;
        const int key = (i < n) ? A[i] * 256 + B[i] : -1;
        const unsigned peers = __match_any_sync(FULL_MASK, key);
        if (key >= 0 && lane == __ffs(static_cast<int>(peers)) - 1) atomicAdd(&H[key], static_cast<unsigned>(__popc(peers)));
    }
}


// ============================================================
// 7. MUTUAL INFORMATION FROM THE JOINT HISTOGRAM
// ============================================================
// One block: marginals p(a) (row sums) and p(b) (column sums) into shared
// memory, then MI = sum over non-zero bins of p log(p / (pa pb)), reduced
// in double precision with warp shuffles. Bits = log2.

__device__ __forceinline__ double warp_sum(double v)
{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(FULL_MASK, v, o);
    return v;
}

__global__ void __launch_bounds__(BLOCK)
j_mutual_info(const unsigned* __restrict__ H, double total, double* __restrict__ mi)
{
    __shared__ double pa[256], pb[256], partial[BLOCK / 32];
    const int t = threadIdx.x;
    double ra = 0, cb = 0;
    for (int k = 0; k < 256; ++k) { ra += H[t * 256 + k]; cb += H[k * 256 + t]; }
    pa[t] = ra / total; pb[t] = cb / total;
    __syncthreads();
    double acc = 0;
    for (int q = t; q < BINS; q += BLOCK) {
        const unsigned h = H[q];
        if (h) { const double p = h / total; acc += p * log2(p / (pa[q >> 8] * pb[q & 255])); }
    }
    acc = warp_sum(acc);
    if ((t & 31) == 0) partial[t >> 5] = acc;
    __syncthreads();
    if (t < 32) {
        double v = t < BLOCK / 32 ? partial[t] : 0.0;
        v = warp_sum(v);
        if (t == 0) *mi = v;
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

static double mi_cpu(const std::vector<unsigned>& H, double total)
{
    std::vector<double> pa(256, 0), pb(256, 0);
    for (int q = 0; q < BINS; ++q) { pa[q >> 8] += H[q]; pb[q & 255] += H[q]; }
    double mi = 0;
    for (int q = 0; q < BINS; ++q)
        if (H[q]) { const double p = H[q] / total; mi += p * std::log2(p / ((pa[q >> 8] / total) * (pb[q & 255] / total))); }
    return mi;
}

int main()
{
    const int W = 4096, Hh = 4096;
    const size_t N = static_cast<size_t>(W) * Hh, N4 = N / 4;
    int dev = 0, numSMs = 0, optin = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    const size_t packed_smem = BINS / 2 * 4;                      // 128 KB
    const bool packed_ok = static_cast<size_t>(optin) >= packed_smem;
    const int R = std::min(256, (optin - 1024) / (256 * 4));      // rows per pass
    const size_t rows_smem = static_cast<size_t>(R) * 256 * 4;
    CUDA_CHECK(cudaFuncSetAttribute(j_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(rows_smem)));
    if (packed_ok) CUDA_CHECK(cudaFuncSetAttribute(j_packed16, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(packed_smem)));
    std::printf("GPU: %s. Images %d x %d, 65,536 joint bins. Opt-in shared: %d KB -> %d rows/pass (%d passes); packed 16-bit: %s\n\n",
                prop.name, W, Hh, optin / 1024, R, (256 + R - 1) / R, packed_ok ? "yes" : "no (needs 128 KB)");

    uint8_t *d_A, *d_B;
    unsigned *d_H, *d_H64;
    double* d_mi;
    CUDA_CHECK(cudaMalloc(&d_A, N)); CUDA_CHECK(cudaMalloc(&d_B, N));
    CUDA_CHECK(cudaMalloc(&d_H, BINS * 4)); CUDA_CHECK(cudaMalloc(&d_H64, 64 * 64 * 4)); CUDA_CHECK(cudaMalloc(&d_mi, 8));

    int perR = 0, perS = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perR, j_rows, BLOCK, rows_smem));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perS, j_reduced64, BLOCK, 0));
    const int gR = std::max(1, perR * numSMs), gS = std::max(1, perS * numSMs), gW = numSMs * 8;
    const unsigned g4 = static_cast<unsigned>((N4 + BLOCK - 1) / BLOCK);
    const unsigned gP = static_cast<unsigned>((N4 + PACKED_PIXELS / 4 - 1) / (PACKED_PIXELS / 4));
    const uchar4* A4 = reinterpret_cast<const uchar4*>(d_A);
    const uchar4* B4 = reinterpret_cast<const uchar4*>(d_B);
    auto zero = [&]() { CUDA_CHECK(cudaMemsetAsync(d_H, 0, BINS * 4)); };

    struct S { const char* name; bool enabled; bool reduced; std::function<void()> run; };
    const std::vector<S> st = {
        {"1. One thread, sequential",         true,      false, [&]() { zero(); j_sequential<<<1, 1>>>(d_A, d_B, d_H, N); }},
        {"2. Global atomics (65K bins)",      true,      false, [&]() { zero(); j_global<<<g4, BLOCK>>>(A4, B4, d_H, N4); }},
        {"3. Reduced 64x64 bins in shared",   true,      true,  [&]() { CUDA_CHECK(cudaMemsetAsync(d_H64, 0, 64 * 64 * 4)); j_reduced64<<<gS, BLOCK>>>(A4, B4, d_H64, N4); }},
        {"4. Multi-pass row ranges",          true,      false, [&]() { zero(); for (int r0 = 0; r0 < 256; r0 += R) j_rows<<<gR, BLOCK, rows_smem>>>(A4, B4, d_H, N4, r0, R); }},
        {"5. 16-bit packed counters (128 KB)", packed_ok, false, [&]() { zero(); j_packed16<<<gP, BLOCK, packed_smem>>>(A4, B4, d_H, N4); }},
        {"6. Warp aggregation + global",      true,      false, [&]() { zero(); j_warp_agg<<<gW, BLOCK>>>(d_A, d_B, d_H, N); }},
    };

    bool all_ok = true;
    std::vector<uint8_t> hA(N), hB(N);
    std::vector<unsigned> got(BINS);
    for (int pair = 0; pair < 2; ++pair) {
        // A: smooth "anatomy"; B correlated: nonlinear remap of A + small noise (CT/MRI-like); or independent noise
        uint32_t s = 77u + pair;
        for (int y = 0; y < Hh; ++y)
            for (int x = 0; x < W; ++x) {
                const size_t i = static_cast<size_t>(y) * W + x;
                s = s * 1664525u + 1013904223u;
                const double v = 127.5 + 60.0 * std::sin(x * 0.004) * std::cos(y * 0.003) + 50.0 * std::sin((x + y) * 0.0011);
                hA[i] = static_cast<uint8_t>(std::min(255.0, std::max(0.0, v + ((s >> 28) & 3))));
                const int noise = static_cast<int>((s >> 20) & 7) - 3;
                hB[i] = pair == 0 ? static_cast<uint8_t>(std::min(255, std::max(0, 255 - hA[i] * hA[i] / 255 + noise)))
                                  : static_cast<uint8_t>(s >> 8);
            }
        std::vector<unsigned> ref(BINS, 0), ref64(64 * 64, 0);
        for (size_t i = 0; i < N; ++i) { ref[hA[i] * 256 + hB[i]]++; ref64[(hA[i] >> 2) * 64 + (hB[i] >> 2)]++; }
        size_t nonzero = 0;
        for (unsigned v : ref) nonzero += v != 0;
        CUDA_CHECK(cudaMemcpy(d_A, hA.data(), N, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, hB.data(), N, cudaMemcpyHostToDevice));

        std::printf("%s images (%zu non-zero joint bins of 65,536)\n", pair == 0 ? "CORRELATED" : "INDEPENDENT", nonzero);
        std::printf("  %-38s %10s %12s %8s\n", "Strategy", "ms", "Gpixel/s", "exact");
        std::printf("  %s\n", std::string(72, '-').c_str());
        for (const S& x : st) {
            if (!x.enabled) { std::printf("  %-38s %10s\n", x.name, "skipped"); continue; }
            x.run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            bool ok;
            if (x.reduced) {
                std::vector<unsigned> g64(64 * 64);
                CUDA_CHECK(cudaMemcpy(g64.data(), d_H64, 64 * 64 * 4, cudaMemcpyDeviceToHost));
                ok = g64 == ref64;
            } else {
                CUDA_CHECK(cudaMemcpy(got.data(), d_H, BINS * 4, cudaMemcpyDeviceToHost));
                ok = got == ref;
            }
            all_ok = all_ok && ok;
            const float ms = benchmark(x.run);
            std::printf("  %-38s %10.3f %12.2f %8s\n", x.name, ms, N / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
        }
        // 7. MI from the (correct) full-resolution histogram left by strategy 6
        auto runMI = [&]() { j_mutual_info<<<1, BLOCK>>>(d_H, static_cast<double>(N), d_mi); };
        runMI();
        CUDA_KERNEL_CHECK();
        double mi = 0;
        CUDA_CHECK(cudaMemcpy(&mi, d_mi, 8, cudaMemcpyDeviceToHost));
        const double mref = mi_cpu(ref, static_cast<double>(N));
        const bool okmi = std::fabs(mi - mref) < 1e-9 * std::max(1.0, mref);
        all_ok = all_ok && okmi;
        std::printf("  7. Mutual information: GPU %.6f bits, CPU %.6f bits (%s), MI kernel %.1f us\n\n",
                    mi, mref, okmi ? "match" : "MISMATCH", benchmark(runMI) * 1e3);
    }
    std::printf("8. Correlated vs independent = the two tables above. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_A), static_cast<void*>(d_B), static_cast<void*>(d_H), static_cast<void*>(d_H64), static_cast<void*>(d_mi)})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — JOINT HISTOGRAM
// ============================================================================
//
//  #  | Strategy                 | Resolution | Private copy           | Passes  | Use when
//  ---+--------------------------+------------+------------------------+---------+-------------------------------
//  1  | sequential               | 256 x 256  | —                      | 1       | reference
//  2  | global atomics           | 256 x 256  | none                   | 1       | independent / noisy images
//  3  | reduced 64 x 64          | 64 x 64    | 16 KB shared           | 1       | DEFAULT for registration (MI)
//  4  | multi-pass row ranges    | 256 x 256  | R rows (opt-in)        | 256/R   | any GPU, full resolution
//  5  | 16-bit packed counters   | 256 x 256  | 128 KB shared          | 1       | A100/H100, correlated images
//  6  | warp aggregation         | 256 x 256  | none                   | 1       | flat / correlated data, no smem
//  7  | mutual information       | —          | marginals in shared    | —       | consume the histogram on the GPU
//
//  THE LESSONS:
//    1. When the private copy does not fit: fewer bins, smaller counters, or passes.
//    2. Packed counters need an overflow bound (pixels per block) — design it in.
//    3. Data correlation moves the cost between contention (few hot bins)
//       and merge traffic (many non-zero bins).
// ============================================================================
