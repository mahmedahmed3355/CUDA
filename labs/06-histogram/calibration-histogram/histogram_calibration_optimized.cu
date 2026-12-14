// ============================================================================
//  CALIBRATION HISTOGRAM FOR INT8 / FP8 QUANTIZATION — OPTIMIZATION STRATEGIES
// ============================================================================
//  Post-training quantization needs a CLIPPING THRESHOLD T per tensor:
//  values are mapped to int8 as q = round(clamp(x, -T, T) * 127 / T).
//  T = max|x| (absmax) wastes resolution on rare outliers; better thresholds
//  come from the HISTOGRAM OF |x| collected over calibration batches:
//    - PERCENTILE: T = the 99.99th percentile of |x|
//    - ENTROPY / KL (TensorRT's default INT8 calibrator): for every candidate
//      T (bin i = 128 .. 2048), compare the distribution P (with the outliers
//      folded into the last kept bin) against its 128-level quantized version
//      Q; choose the T with the smallest KL(P || Q).
//
//  Pipeline: absmax pass -> 2048-bin |x| histogram accumulated over all
//  batches -> threshold search.
//
//  What is NEW:
//    1. Activations are near zero most of the time: the first bins are HOT
//       (contention), the tail is almost empty.
//    2. The histogram is the INPUT of a second computation (percentile scan,
//       KL search). The "last block done" pattern lets the final block of
//       the histogram kernel run the percentile scan in the same launch.
//    3. The KL search is itself parallel: 1,921 independent candidates ->
//       one block per candidate on the GPU, instead of copying the histogram
//       to the CPU and looping there.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_calibration_optimized.cu -o hist_calib
//  Run:     ./hist_calib
//
//  Strategy list:
//   BASIC
//     1. Histogram of |x| with global atomics (16 batches accumulated)
//     2. Shared-memory privatized histogram (2048 bins = 8 KB)
//   ADVANCED
//     3. Per-warp private copies (8 x 8 KB = 64 KB opt-in shared): splits the hot low bins
//     4. Fused: privatized histogram + "last block done" percentile in the same launch
//     5. absmax with warp reduction + one atomicMax per block (float bits as uint)
//   COMBINED
//     6. KL threshold search: CPU loop (after copying the histogram) vs GPU block per candidate
//     7. Threshold comparison: absmax vs percentile vs KL -> int8 quantization error
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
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

constexpr int NBINS = 2048;
constexpr int QLEVELS = 128;                    // int8 positive levels used by the KL search
constexpr int FIRST_CAND = QLEVELS;             // candidates i = 128 .. 2048
constexpr int NCAND = NBINS - FIRST_CAND + 1;   // 1,921
constexpr int BLOCK = 256;
constexpr int WARPS = BLOCK / 32;
constexpr double PCT = 0.9999;
constexpr unsigned FULL_MASK = 0xffffffffu;

__host__ __device__ __forceinline__ int calib_bin(float x, float scale)
{
    const int b = static_cast<int>(fabsf(x) * scale);           // one rounded multiply: identical on CPU and GPU
    return b < NBINS ? b : NBINS - 1;
}


// ============================================================
// 5. ABSMAX
// ============================================================
// Definition: grid-stride max of |x|, warp shuffle max, block max in shared
//   memory, one atomicMax per block on the float's bit pattern.
// Idea: for non-negative floats, the IEEE bit pattern read as an unsigned
//   integer has the same order as the value -> integer atomicMax works.

__global__ void __launch_bounds__(BLOCK)
k_absmax(const float* __restrict__ x, size_t n, unsigned* __restrict__ out_bits)
{
    __shared__ float wmax[WARPS];
    float m = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK)
        m = fmaxf(m, fabsf(x[i]));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(FULL_MASK, m, o));
    if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < WARPS; ++w) m = fmaxf(m, wmax[w]);
        atomicMax(out_bits, __float_as_uint(m));
    }
}


// ============================================================
// 1. GLOBAL ATOMICS
// ============================================================
// Gaussian-like activations put a large share of the samples into the first
// few dozen bins -> heavy contention on those addresses.

__global__ void __launch_bounds__(BLOCK)
k_hist_global(const float* __restrict__ x, size_t n, float scale, unsigned* __restrict__ hist)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i < n) atomicAdd(&hist[calib_bin(x[i], scale)], 1u);
}


// ============================================================
// 2 / 4. SHARED PRIVATIZED (+ LAST-BLOCK-DONE PERCENTILE)
// ============================================================
// 2: 2048 shared bins per block, grid-stride, merge non-zero bins.
// 4 (FUSED): after merging, each block does __threadfence() and takes a
//   ticket with atomicAdd on a counter. The block that draws the LAST
//   ticket knows every other block's merge is visible, so it scans the
//   2048 bins (block-wide: each thread sums 8 bins, then a shared-memory
//   scan) and writes the percentile bin, then resets the counter for the
//   next launch. One launch instead of histogram + separate scan kernel.
// Advantages (4): saves a launch and a pass over the histogram per batch.
// Disadvantages: the last block does serial-ish extra work while the rest
//   of the GPU idles (small here: 2048 bins).

template <bool LAST_BLOCK_PERCENTILE>
__global__ void __launch_bounds__(BLOCK)
k_hist_shared(const float* __restrict__ x, size_t n, float scale, unsigned* __restrict__ hist,
              unsigned* __restrict__ ticket, int* __restrict__ pct_bin, unsigned long long target)
{
    __shared__ unsigned s[NBINS];
    __shared__ bool am_last;
    for (int q = threadIdx.x; q < NBINS; q += BLOCK) s[q] = 0;
    __syncthreads();
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK)
        atomicAdd(&s[calib_bin(x[i], scale)], 1u);
    __syncthreads();
    for (int q = threadIdx.x; q < NBINS; q += BLOCK) if (s[q]) atomicAdd(&hist[q], s[q]);
    if (!LAST_BLOCK_PERCENTILE) return;

    __threadfence();                                              // make this block's merges visible device-wide
    __syncthreads();
    if (threadIdx.x == 0) am_last = atomicAdd(ticket, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!am_last) return;
    __threadfence();
    // block-wide inclusive scan of the 2048 global bins: thread t owns bins 8t .. 8t+7
    constexpr int PER = NBINS / BLOCK;
    unsigned long long local[PER], run = 0;
    for (int k = 0; k < PER; ++k) { run += atomicAdd(&hist[threadIdx.x * PER + k], 0u); local[k] = run; }   // atomic read: L2-coherent
    __shared__ unsigned long long part[BLOCK];
    part[threadIdx.x] = run;
    __syncthreads();
    for (int off = 1; off < BLOCK; off <<= 1) {
        const unsigned long long add = threadIdx.x >= off ? part[threadIdx.x - off] : 0ull;
        __syncthreads();
        part[threadIdx.x] += add;
        __syncthreads();
    }
    const unsigned long long before = threadIdx.x > 0 ? part[threadIdx.x - 1] : 0ull;
    for (int k = 0; k < PER; ++k) {
        const unsigned long long c = before + local[k], prev = k > 0 ? before + local[k - 1] : before;
        if (c >= target && prev < target) *pct_bin = threadIdx.x * PER + k;   // exactly one bin crosses the target
    }
    if (threadIdx.x == 0) *ticket = 0;                            // ready for the next launch
}


// ============================================================
// 3. PER-WARP PRIVATE COPIES
// ============================================================
// Definition: each warp owns a 2048-bin copy (8 warps x 8 KB = 64 KB of
//   opt-in dynamic shared memory); copies summed at the end.
// Idea: the hot low bins are hit by every warp; separate copies remove the
//   inter-warp collisions (intra-warp collisions remain).
// Disadvantages: 64 KB per block lowers occupancy; 8x the merge work.

__global__ void __launch_bounds__(BLOCK)
k_hist_per_warp(const float* __restrict__ x, size_t n, float scale, unsigned* __restrict__ hist)
{
    extern __shared__ unsigned sw[];                              // [WARPS][NBINS]
    for (int q = threadIdx.x; q < WARPS * NBINS; q += BLOCK) sw[q] = 0;
    __syncthreads();
    unsigned* mine = sw + (threadIdx.x >> 5) * NBINS;
    for (size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * BLOCK)
        atomicAdd(&mine[calib_bin(x[i], scale)], 1u);
    __syncthreads();
    for (int q = threadIdx.x; q < NBINS; q += BLOCK) {
        unsigned v = 0;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) v += sw[w * NBINS + q];
        if (v) atomicAdd(&hist[q], v);
    }
}


// ============================================================
// 6. KL-DIVERGENCE THRESHOLD SEARCH (block per candidate)
// ============================================================
// For candidate i (keep bins 0..i-1):
//   P[b] = hist[b] for b < i, plus sum(hist[i..]) added to P[i-1] (outliers clipped)
//   Q: split bins 0..i-1 into 128 groups (group j = [j*i/128, (j+1)*i/128));
//      each group's total of hist (without outliers) is spread evenly over
//      the group's NON-ZERO bins; zero bins stay zero.
//   KL = sum_{P[b] > 0} p log(p / q), p and q normalized; q == 0 gets a
//      tiny epsilon (smoothing, as calibrators do).
// Thread j < 128 handles group j (Q), all threads stride over bins (KL);
// double-precision block reduction. Output: kl[i - 128].

constexpr double KL_EPS = 1e-12;

__device__ __forceinline__ double block_sum(double v, double* red)
{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(FULL_MASK, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    double t = 0;
    for (int w = 0; w < WARPS; ++w) t += red[w];
    __syncthreads();
    return t;
}

__global__ void __launch_bounds__(BLOCK)
k_kl_search(const unsigned* __restrict__ hist, double* __restrict__ kl)
{
    __shared__ double q[NBINS];
    __shared__ double red[WARPS];
    const int i = FIRST_CAND + blockIdx.x;
    // outliers and the P total
    double out = 0, ptot = 0;
    for (int b = threadIdx.x; b < NBINS; b += BLOCK) { if (b >= i) out += hist[b]; else ptot += hist[b]; }
    out = block_sum(out, red);
    ptot = block_sum(ptot, red) + out;                            // P includes the folded outliers
    // Q: group j spread over its non-zero bins
    double qpart = 0;
    if (threadIdx.x < QLEVELS) {
        const int j = threadIdx.x, b0 = j * i / QLEVELS, b1 = (j + 1) * i / QLEVELS;
        double sum = 0; int nz = 0;
        for (int b = b0; b < b1; ++b) { sum += hist[b]; nz += hist[b] != 0; }
        for (int b = b0; b < b1; ++b) { q[b] = hist[b] ? sum / nz : 0.0; qpart += q[b]; }
    }
    const double qtot = block_sum(qpart, red);                    // also a barrier: q[] complete
    double acc = 0;
    for (int b = threadIdx.x; b < i; b += BLOCK) {
        const double p = (hist[b] + (b == i - 1 ? out : 0.0)) / ptot;
        if (p > 0) acc += p * log(p / fmax(q[b] / qtot, KL_EPS));
    }
    acc = block_sum(acc, red);
    if (threadIdx.x == 0) kl[blockIdx.x] = acc;
}

// CPU version of the same computation (identical formula)
static void kl_search_cpu(const std::vector<unsigned>& hist, std::vector<double>& kl)
{
    kl.assign(NCAND, 0.0);
    std::vector<double> q(NBINS);
    for (int c = 0; c < NCAND; ++c) {
        const int i = FIRST_CAND + c;
        double out = 0, ptot = 0;
        for (int b = 0; b < NBINS; ++b) { if (b >= i) out += hist[b]; else ptot += hist[b]; }
        ptot += out;
        double qtot = 0;
        for (int j = 0; j < QLEVELS; ++j) {
            const int b0 = j * i / QLEVELS, b1 = (j + 1) * i / QLEVELS;
            double sum = 0; int nz = 0;
            for (int b = b0; b < b1; ++b) { sum += hist[b]; nz += hist[b] != 0; }
            for (int b = b0; b < b1; ++b) { q[b] = hist[b] ? sum / nz : 0.0; qtot += q[b]; }
        }
        double acc = 0;
        for (int b = 0; b < i; ++b) {
            const double p = (hist[b] + (b == i - 1 ? out : 0.0)) / ptot;
            if (p > 0) acc += p * std::log(p / std::max(q[b] / qtot, KL_EPS));
        }
        kl[c] = acc;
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

template <typename Kernel>
static int grid_for(Kernel k, int numSMs, size_t smem = 0)
{
    int per = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k, BLOCK, smem));
    return std::max(1, per * numSMs);
}

static double int8_mse(const std::vector<float>& x, double T)
{
    double e = 0;
    const double s = 127.0 / T;
    for (float v : x) {
        const double c = std::min(T, std::max(-T, static_cast<double>(v)));
        const double r = std::nearbyint(c * s) / s;
        e += (v - r) * (v - r);
    }
    return e / x.size();
}

int main()
{
    const int BATCHES = 16;
    const size_t PER_BATCH = size_t(1) << 20, N = PER_BATCH * BATCHES;
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s. %d calibration batches x %zu activations, %d bins of |x|.\n\n", prop.name, BATCHES, PER_BATCH, NBINS);

    // activations: Gaussian-like body (sum of uniforms) + rare large outliers (0.01%, up to ~20 sigma)
    std::vector<float> hx(N);
    uint32_t s = 123u;
    auto u01 = [&]() { s = s * 1664525u + 1013904223u; return ((s >> 8) + 0.5) / 16777216.0; };
    for (size_t i = 0; i < N; ++i) {
        double g = (u01() + u01() + u01() + u01() - 2.0) * 1.7320508;      // ~N(0, 1)
        if (u01() < 1e-4) g *= 6.0 + 14.0 * u01();
        hx[i] = static_cast<float>(g);
    }
    float absmax_ref = 0;
    for (float v : hx) absmax_ref = std::max(absmax_ref, std::fabs(v));
    const float scale = NBINS / absmax_ref;                       // same float on CPU and GPU
    std::vector<unsigned> ref(NBINS, 0);
    for (float v : hx) ref[calib_bin(v, scale)]++;
    const unsigned long long target = static_cast<unsigned long long>(std::ceil(PCT * N));
    int ref_pct = 0;
    { unsigned long long c = 0; for (int b = 0; b < NBINS; ++b) { c += ref[b]; if (c >= target) { ref_pct = b; break; } } }

    float* d_x;
    unsigned *d_hist, *d_ticket, *d_absmax;
    int* d_pct;
    double* d_kl;
    CUDA_CHECK(cudaMalloc(&d_x, N * 4)); CUDA_CHECK(cudaMalloc(&d_hist, NBINS * 4));
    CUDA_CHECK(cudaMalloc(&d_ticket, 4)); CUDA_CHECK(cudaMalloc(&d_absmax, 4));
    CUDA_CHECK(cudaMalloc(&d_pct, 4)); CUDA_CHECK(cudaMalloc(&d_kl, NCAND * 8));
    CUDA_CHECK(cudaMemcpy(d_x, hx.data(), N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_ticket, 0, 4));

    bool all_ok = true;
    // ---------------- 5. absmax ----------------
    const int gA = grid_for(k_absmax, numSMs);
    auto runAbs = [&]() { CUDA_CHECK(cudaMemsetAsync(d_absmax, 0, 4)); k_absmax<<<gA, BLOCK>>>(d_x, N, d_absmax); };
    runAbs();
    CUDA_KERNEL_CHECK();
    unsigned bits = 0;
    CUDA_CHECK(cudaMemcpy(&bits, d_absmax, 4, cudaMemcpyDeviceToHost));
    float absmax_gpu;
    std::memcpy(&absmax_gpu, &bits, 4);
    const bool okA = absmax_gpu == absmax_ref;
    all_ok = all_ok && okA;
    std::printf("5. absmax: %.6f (%s), %.3f ms\n\n", absmax_gpu, okA ? "exact" : "MISMATCH", benchmark(runAbs));

    // ---------------- 1-4. histogram over all batches ----------------
    const size_t pw_smem = static_cast<size_t>(WARPS) * NBINS * 4;
    CUDA_CHECK(cudaFuncSetAttribute(k_hist_per_warp, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(pw_smem)));
    const unsigned g1 = static_cast<unsigned>((PER_BATCH + BLOCK - 1) / BLOCK);
    const int gS = grid_for(k_hist_shared<false>, numSMs), gF = grid_for(k_hist_shared<true>, numSMs), gW = grid_for(k_hist_per_warp, numSMs, pw_smem);
    auto zero = [&]() { CUDA_CHECK(cudaMemsetAsync(d_hist, 0, NBINS * 4)); };
    auto batch = [&](int b) { return d_x + static_cast<size_t>(b) * PER_BATCH; };
    const std::vector<std::pair<const char*, std::function<void()>>> st = {
        {"1. Global atomics", [&]() { zero(); for (int b = 0; b < BATCHES; ++b) k_hist_global<<<g1, BLOCK>>>(batch(b), PER_BATCH, scale, d_hist); }},
        {"2. Shared privatized (8 KB)", [&]() { zero(); for (int b = 0; b < BATCHES; ++b) k_hist_shared<false><<<gS, BLOCK>>>(batch(b), PER_BATCH, scale, d_hist, d_ticket, d_pct, target); }},
        {"3. Per-warp copies (64 KB)", [&]() { zero(); for (int b = 0; b < BATCHES; ++b) k_hist_per_warp<<<gW, BLOCK, pw_smem>>>(batch(b), PER_BATCH, scale, d_hist); }},
        {"4. Shared + last-block percentile", [&]() { zero(); for (int b = 0; b < BATCHES; ++b) k_hist_shared<true><<<gF, BLOCK>>>(batch(b), PER_BATCH, scale, d_hist, d_ticket, d_pct, target); }},
    };
    std::printf("%-40s %10s %10s %8s\n", "Histogram strategy (16 batches)", "ms", "GB/s", "exact");
    std::printf("%s\n", std::string(72, '-').c_str());
    std::vector<unsigned> got(NBINS);
    for (const auto& [name, run] : st) {
        run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_hist, NBINS * 4, cudaMemcpyDeviceToHost));
        const bool ok = got == ref;
        all_ok = all_ok && ok;
        const float ms = benchmark(run);
        std::printf("%-40s %10.3f %10.1f %8s\n", name, ms, 4.0 * N / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
    }
    int pct_gpu = -1;
    CUDA_CHECK(cudaMemcpy(&pct_gpu, d_pct, 4, cudaMemcpyDeviceToHost));
    const bool okP = pct_gpu == ref_pct;
    all_ok = all_ok && okP;
    std::printf("   last-block percentile bin: GPU %d, CPU %d (%s)\n\n", pct_gpu, ref_pct, okP ? "match" : "MISMATCH");

    // ---------------- 6. KL search: CPU vs GPU ----------------
    std::vector<double> kl_cpu, kl_gpu(NCAND);
    const auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<unsigned> hcopy(NBINS);
    CUDA_CHECK(cudaMemcpy(hcopy.data(), d_hist, NBINS * 4, cudaMemcpyDeviceToHost));
    kl_search_cpu(hcopy, kl_cpu);
    const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    auto runKL = [&]() { k_kl_search<<<NCAND, BLOCK>>>(d_hist, d_kl); };
    runKL();
    CUDA_KERNEL_CHECK();
    CUDA_CHECK(cudaMemcpy(kl_gpu.data(), d_kl, NCAND * 8, cudaMemcpyDeviceToHost));
    const int best_cpu = static_cast<int>(std::min_element(kl_cpu.begin(), kl_cpu.end()) - kl_cpu.begin());
    const int best_gpu = static_cast<int>(std::min_element(kl_gpu.begin(), kl_gpu.end()) - kl_gpu.begin());
    double maxrel = 0;
    for (int c = 0; c < NCAND; ++c) maxrel = std::max(maxrel, std::fabs(kl_gpu[c] - kl_cpu[c]) / std::max(1e-30, std::fabs(kl_cpu[c])));
    const bool okK = kl_cpu[best_gpu] <= kl_cpu[best_cpu] * (1.0 + 1e-9) && maxrel < 1e-9;   // ties may pick either bin
    all_ok = all_ok && okK;
    std::printf("6. KL search over %d candidates: CPU loop %.2f ms (incl. copy), GPU block-per-candidate %.3f ms; best bin %d / %d (%s, max rel diff %.1e)\n\n",
                NCAND, cpu_ms, benchmark(runKL), FIRST_CAND + best_gpu, FIRST_CAND + best_cpu, okK ? "match" : "MISMATCH", maxrel);

    // ---------------- 7. thresholds -> int8 error ----------------
    const double width = absmax_ref / NBINS;
    const double T_abs = absmax_ref, T_pct = (ref_pct + 1) * width, T_kl = (FIRST_CAND + best_cpu + 0.5) * width;
    std::printf("7. Threshold comparison (int8 symmetric, MSE over all %zu activations)\n", N);
    std::printf("   %-22s %10s %14s\n", "method", "T", "MSE");
    std::printf("   %-22s %10.4f %14.4e\n", "absmax", T_abs, int8_mse(hx, T_abs));
    std::printf("   %-22s %10.4f %14.4e\n", "percentile 99.99%", T_pct, int8_mse(hx, T_pct));
    std::printf("   %-22s %10.4f %14.4e\n", "entropy (KL)", T_kl, int8_mse(hx, T_kl));

    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_hist), static_cast<void*>(d_ticket), static_cast<void*>(d_absmax),
                    static_cast<void*>(d_pct), static_cast<void*>(d_kl)})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — CALIBRATION HISTOGRAM
// ============================================================================
//
//  #  | Strategy                          | Private copy      | Extra work in launch      | Use when
//  ---+-----------------------------------+-------------------+---------------------------+---------------------------
//  1  | global atomics                    | none              | —                         | never (hot low bins)
//  2  | shared privatized                 | 8 KB / block      | —                         | DEFAULT
//  3  | per-warp copies                   | 64 KB / block     | 8x merge                  | very peaked activations
//  4  | shared + last-block percentile    | 8 KB / block      | 2048-bin scan, last block | percentile calibration
//  5  | absmax (shuffle + atomicMax bits) | —                 | —                         | always first pass
//  6  | KL search, block per candidate    | Q in shared (16 KB)| —                        | entropy calibration (vs CPU loop)
//
//  THE LESSONS:
//    1. Skewed (near-zero) data -> privatize; more copies for the hottest bins.
//    2. "Last block done" fuses a small dependent step into the same launch.
//    3. A search over candidates is embarrassingly parallel: keep it on the GPU.
//    4. Absmax is a poor threshold with outliers; percentile/KL keep resolution.
// ============================================================================
