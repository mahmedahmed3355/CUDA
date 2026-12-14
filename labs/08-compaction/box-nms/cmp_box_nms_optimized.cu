// ============================================================================
//  DETECTION POST-PROCESSING: SCORE FILTER + NON-MAXIMUM SUPPRESSION — STRATEGIES
// ============================================================================
//  An object detector outputs tens of thousands of candidate boxes. Before
//  they are usable:
//    1. FILTER: drop boxes with score < 0.05          (compaction)
//    2. SORT the survivors by score, descending
//    3. NMS: walk boxes in score order; keep a box unless it overlaps
//       (IoU > 0.5) an already KEPT box                 (dependent filtering)
//    4. COMPACT the kept boxes
//  NMS is a filter whose predicate depends on earlier DECISIONS: greedy and
//  sequential by definition. The GPU answer (torchvision, TensorRT): compute
//  all pairwise overlaps in parallel as BITMASKS, then run the short
//  sequential sweep over bits.
//  N = 20,000 boxes around 200 objects.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_box_nms_optimized.cu -o cmp_nms
//  Run:     ./cmp_nms
//
//  Strategy list:
//   FILTER + SORT
//     1a. Score filter with warp-aggregated atomics (unordered)
//     1b. Score filter with CUB DeviceSelect::Flagged on indices (ordered) + CUB SortPairsDescending
//   NMS
//     2. One GPU thread, greedy serial NMS (the definition)
//     3. Bitmask NMS: 64 x 64 tiles compute 64-bit overlap masks in parallel; one thread sweeps
//     4. Bitmask NMS with a WARP sweep: removed-bits array in shared memory, 32 lanes OR each kept
//        box's mask row in parallel
//     5. Fast-NMS (YOLACT): keep a box if NO higher-scored box overlaps it (parallel, approximate:
//        suppressed boxes still suppress) + ballot compaction
//   OUTPUT
//     6. Ordered compaction of kept boxes (CUB DeviceSelect::Flagged)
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
#include <numeric>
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

constexpr int NB = 20000;
constexpr float SCORE_T = 0.05f, IOU_T = 0.5f;
constexpr int TB = 64;                          // bitmask tile
constexpr int BLOCK = 256;
constexpr int MAX_COLS = (NB + TB - 1) / TB;    // 313 words per mask row
constexpr unsigned FULL_MASK = 0xffffffffu;

// no FMA contraction: identical rounding on CPU and GPU
#ifdef __CUDA_ARCH__
#define MUL(a, b) __fmul_rn((a), (b))
#define ADD(a, b) __fadd_rn((a), (b))
#define SUB(a, b) __fsub_rn((a), (b))
#else
#define MUL(a, b) ((a) * (b))
#define ADD(a, b) ((a) + (b))
#define SUB(a, b) ((a) - (b))
#endif

__host__ __device__ __forceinline__ bool overlaps(float4 a, float4 b)
{
    const float iw = fmaxf(0.0f, SUB(fminf(a.z, b.z), fmaxf(a.x, b.x)));
    const float ih = fmaxf(0.0f, SUB(fminf(a.w, b.w), fmaxf(a.y, b.y)));
    const float inter = MUL(iw, ih);
    const float ua = ADD(MUL(SUB(a.z, a.x), SUB(a.w, a.y)), MUL(SUB(b.z, b.x), SUB(b.w, b.y)));
    return inter / SUB(ua, inter) > IOU_T;
}


// ============================================================
// 1a. SCORE FILTER, WARP-AGGREGATED (unordered)
// ============================================================

__global__ void __launch_bounds__(BLOCK)
f_filter_atomic(const float* __restrict__ score, int* __restrict__ idx_out, int* __restrict__ count, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x, lane = threadIdx.x & 31;
    const bool keep = i < n && score[i] >= SCORE_T;
    const unsigned m = __ballot_sync(FULL_MASK, keep);
    int base = 0;
    if (lane == 0 && m) base = atomicAdd(count, __popc(m));
    base = __shfl_sync(FULL_MASK, base, 0);
    if (keep) idx_out[base + __popc(m & ((1u << lane) - 1u))] = i;
}

__global__ void __launch_bounds__(BLOCK)
f_flags(const float* __restrict__ score, uint8_t* __restrict__ flag, int n)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) flag[i] = score[i] >= SCORE_T;
}

// gather boxes/scores of the survivors in sorted order
__global__ void __launch_bounds__(BLOCK)
f_gather(const float4* __restrict__ box, const int* __restrict__ order, const int* __restrict__ count, float4* __restrict__ sbox)
{
    const int k = blockIdx.x * BLOCK + threadIdx.x;
    if (k < *count) sbox[k] = box[order[k]];
}


// ============================================================
// 2. GREEDY SERIAL NMS (one thread)
// ============================================================
// Definition: for i in score order, if keep[i]: suppress every later j
//   that overlaps i. Work ~ (#kept) x n.
// Disadvantages: one thread of one SM.

__global__ void n_serial(const float4* __restrict__ b, const int* __restrict__ count, uint8_t* __restrict__ keep)
{
    const int n = *count;
    for (int i = 0; i < n; ++i) keep[i] = 1;
    for (int i = 0; i < n; ++i) {
        if (!keep[i]) continue;
        for (int j = i + 1; j < n; ++j) if (keep[j] && overlaps(b[i], b[j])) keep[j] = 0;
    }
}


// ============================================================
// 3 / 4. BITMASK NMS
// ============================================================
// Mask kernel: block (rb, cb) loads 64 column boxes to shared memory;
//   thread t (row i = 64 rb + t) builds a 64-bit word: bit k set if box
//   64 cb + k (> i) overlaps box i. mask[i][cb] for cb >= rb.
//   All O(n^2 / 2) IoUs are computed in parallel.
// Sweep: remv[] = removed bits. For i in order: if bit i of remv is clear,
//   i is kept and its mask row is ORed into remv (words cb >= i / 64).
//   3: one thread does the sweep.
//   4: one warp: remv lives in shared memory; the 32 lanes OR the row's
//      words in parallel; a __syncwarp makes the update visible before the
//      next box tests its bit.
// Advantages: the quadratic part is parallel; the sequential part only
//   moves bits (8 bytes per 64 boxes). Disadvantages: n^2/8 bytes of masks.

__global__ void __launch_bounds__(TB)
n_mask(const float4* __restrict__ b, const int* __restrict__ count, unsigned long long* __restrict__ mask, int cols)
{
    const int n = *count;
    const int rb = blockIdx.y, cb = blockIdx.x;
    if (cb < rb || rb * TB >= n || cb * TB >= n) return;
    __shared__ float4 cbox[TB];
    const int t = threadIdx.x;
    if (cb * TB + t < n) cbox[t] = b[cb * TB + t];
    __syncthreads();
    const int i = rb * TB + t;
    if (i >= n) return;
    const float4 me = b[i];
    unsigned long long bits = 0;
    const int jn = min(TB, n - cb * TB);
    for (int k = 0; k < jn; ++k) {
        const int j = cb * TB + k;
        if (j > i && overlaps(me, cbox[k])) bits |= 1ull << k;
    }
    mask[static_cast<size_t>(i) * cols + cb] = bits;
}

__global__ void n_sweep_serial(const unsigned long long* __restrict__ mask, const int* __restrict__ count, uint8_t* __restrict__ keep, int cols)
{
    __shared__ unsigned long long remv[MAX_COLS];
    const int n = *count, nc = (n + TB - 1) / TB;
    for (int w = 0; w < nc; ++w) remv[w] = 0;
    for (int i = 0; i < n; ++i) {
        const int w = i / TB;
        const bool k = !((remv[w] >> (i % TB)) & 1ull);
        keep[i] = k;
        if (k) for (int c = w; c < nc; ++c) remv[c] |= mask[static_cast<size_t>(i) * cols + c];
    }
}

__global__ void n_sweep_warp(const unsigned long long* __restrict__ mask, const int* __restrict__ count, uint8_t* __restrict__ keep, int cols)
{
    __shared__ unsigned long long remv[MAX_COLS];
    const int n = *count, nc = (n + TB - 1) / TB, lane = threadIdx.x;
    for (int w = lane; w < nc; w += 32) remv[w] = 0;
    __syncwarp();
    for (int i = 0; i < n; ++i) {
        const int w = i / TB;
        const bool k = !((remv[w] >> (i % TB)) & 1ull);         // every lane reads the same word
        __syncwarp();                                             // all reads done before any lane updates remv[w]
        if (lane == 0) keep[i] = k;
        if (k) for (int c = w + lane; c < nc; c += 32) remv[c] |= __ldg(&mask[static_cast<size_t>(i) * cols + c]);
        __syncwarp();
    }
}


// ============================================================
// 5. FAST-NMS (parallel approximation)
// ============================================================
// Definition: keep[i] = no j < i with IoU(i, j) > threshold (warp per box,
//   lanes scan j, __any_sync).
// Idea: remove the sequential dependency by ignoring whether j itself was
//   suppressed -> can suppress MORE boxes than greedy NMS.
// Advantages: fully parallel, no masks. Disadvantages: different (more
//   aggressive) result; O(n^2 / 2) work without early exit.

__global__ void __launch_bounds__(BLOCK)
n_fast(const float4* __restrict__ b, const int* __restrict__ count, uint8_t* __restrict__ keep)
{
    const int i = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int n = *count;
    if (i >= n) return;
    const float4 me = b[i];
    bool hit = false;
    for (int j0 = 0; j0 < i && !hit; j0 += 32) {
        const int j = j0 + lane;
        const bool o = j < i && overlaps(me, b[j]);
        hit = __any_sync(FULL_MASK, o);
    }
    if (lane == 0) keep[i] = !hit;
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

    // ---- candidates: 200 objects, ~100 jittered boxes each, distinct scores ----
    uint32_t s = 12u;
    auto u01 = [&]() { s = s * 1664525u + 1013904223u; return ((s >> 8) + 0.5) / 16777216.0; };
    std::vector<float4> box(NB);
    std::vector<float> score(NB);
    for (int i = 0; i < NB; ++i) {
        const int obj = i % 200;
        uint32_t so = 1000u + obj;
        auto uo = [&]() { so = so * 1664525u + 1013904223u; return ((so >> 8) + 0.5) / 16777216.0; };
        const double cx = 1000 * uo(), cy = 1000 * uo(), w = 30 + 120 * uo(), hgt = 30 + 120 * uo();
        const double jx = (u01() - 0.5) * 0.4 * w, jy = (u01() - 0.5) * 0.4 * hgt, sw = 0.8 + 0.4 * u01(), sh = 0.8 + 0.4 * u01();
        box[i] = make_float4(static_cast<float>(cx + jx - 0.5 * w * sw), static_cast<float>(cy + jy - 0.5 * hgt * sh),
                             static_cast<float>(cx + jx + 0.5 * w * sw), static_cast<float>(cy + jy + 0.5 * hgt * sh));
        score[i] = static_cast<float>(u01() * u01());          // ties keep index order (stable sorts on both sides)
    }
    // ---- CPU reference: filter, stable sort by score desc, greedy NMS, fast NMS ----
    std::vector<int> ord;
    for (int i = 0; i < NB; ++i) if (score[i] >= SCORE_T) ord.push_back(i);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return score[a] > score[b]; });
    const int n = static_cast<int>(ord.size());
    std::vector<float4> sb(n);
    for (int k = 0; k < n; ++k) sb[k] = box[ord[k]];
    std::vector<uint8_t> greedy(n, 1), fastref(n, 1);
    for (int i = 0; i < n; ++i) if (greedy[i]) for (int j = i + 1; j < n; ++j) if (greedy[j] && overlaps(sb[i], sb[j])) greedy[j] = 0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < i; ++j) if (overlaps(sb[i], sb[j])) { fastref[i] = 0; break; }
    const int kept_g = static_cast<int>(std::count(greedy.begin(), greedy.end(), 1));
    const int kept_f = static_cast<int>(std::count(fastref.begin(), fastref.end(), 1));
    std::printf("GPU: %s. %d candidate boxes, %d pass the score filter, greedy NMS keeps %d, Fast-NMS keeps %d.\n\n",
                prop.name, NB, n, kept_g, kept_f);

    float4 *d_box, *d_sbox, *d_kbox;
    float *d_score, *d_skey;
    int *d_idx, *d_sidx, *d_count, *d_kcount, *d_iota;
    uint8_t *d_flag, *d_keep;
    unsigned long long* d_mask;
    const int cols = MAX_COLS;
    CUDA_CHECK(cudaMalloc(&d_box, NB * 16)); CUDA_CHECK(cudaMalloc(&d_sbox, NB * 16)); CUDA_CHECK(cudaMalloc(&d_kbox, NB * 16));
    CUDA_CHECK(cudaMalloc(&d_score, NB * 4)); CUDA_CHECK(cudaMalloc(&d_skey, NB * 4));
    for (int** p : {&d_idx, &d_sidx, &d_iota}) CUDA_CHECK(cudaMalloc(p, NB * 4));
    CUDA_CHECK(cudaMalloc(&d_count, 4)); CUDA_CHECK(cudaMalloc(&d_kcount, 4));
    CUDA_CHECK(cudaMalloc(&d_flag, NB)); CUDA_CHECK(cudaMalloc(&d_keep, NB));
    CUDA_CHECK(cudaMalloc(&d_mask, static_cast<size_t>(NB) * cols * 8));
    CUDA_CHECK(cudaMemcpy(d_box, box.data(), NB * 16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_score, score.data(), NB * 4, cudaMemcpyHostToDevice));
    std::vector<int> iota(NB);
    std::iota(iota.begin(), iota.end(), 0);
    CUDA_CHECK(cudaMemcpy(d_iota, iota.data(), NB * 4, cudaMemcpyHostToDevice));
    float* d_sel_score = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sel_score, NB * 4));
    size_t b1 = 0, b2 = 0, b3 = 0, b4 = 0;
    CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, b1, d_iota, d_flag, d_idx, d_count, NB));
    CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, b2, d_score, d_flag, d_sel_score, d_count, NB));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(nullptr, b3, d_sel_score, d_skey, d_idx, d_sidx, NB));
    CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, b4, d_sbox, d_keep, d_kbox, d_kcount, NB));
    const size_t tmp_bytes = std::max({b1, b2, b3, b4});
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    const unsigned g1 = (NB + BLOCK - 1) / BLOCK;
    bool all_ok = true;
    auto row = [&](const char* name, float ms, bool ok) {
        all_ok = all_ok && ok;
        std::printf("  %-56s %10.3f %8s\n", name, ms, ok ? "yes" : "NO");
    };
    std::printf("  %-56s %10s %8s\n", "Stage / strategy", "ms", "valid");
    std::printf("  %s\n", std::string(78, '-').c_str());

    // ---- 1a / 1b: filter (+ sort) ----
    {
        auto r1a = [&]() { CUDA_CHECK(cudaMemsetAsync(d_count, 0, 4)); f_filter_atomic<<<g1, BLOCK>>>(d_score, d_idx, d_count, NB); };
        r1a(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        int cnt = 0;
        CUDA_CHECK(cudaMemcpy(&cnt, d_count, 4, cudaMemcpyDeviceToHost));
        std::vector<int> got(std::max(cnt, 1));
        CUDA_CHECK(cudaMemcpy(got.data(), d_idx, cnt * 4ull, cudaMemcpyDeviceToHost));
        std::sort(got.begin(), got.begin() + cnt);
        std::vector<int> want(ord);
        std::sort(want.begin(), want.end());
        row("1a. Score filter, warp-aggregated atomics (unordered)", benchmark(r1a), cnt == n && std::equal(want.begin(), want.end(), got.begin()));
    }
    auto filter_sort = [&]() {
        f_flags<<<g1, BLOCK>>>(d_score, d_flag, NB);
        size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::Flagged(d_tmp, b, d_iota, d_flag, d_idx, d_count, NB));
        b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::Flagged(d_tmp, b, d_score, d_flag, d_sel_score, d_count, NB));
        b = tmp_bytes; CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(d_tmp, b, d_sel_score, d_skey, d_idx, d_sidx, n));
        f_gather<<<g1, BLOCK>>>(d_box, d_sidx, d_count, d_sbox);
    };
    {
        filter_sort(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int> got(n);
        CUDA_CHECK(cudaMemcpy(got.data(), d_sidx, n * 4ull, cudaMemcpyDeviceToHost));
        row("1b. Ordered filter (CUB Flagged) + sort by score", benchmark(filter_sort), got == ord);
    }

    // ---- NMS strategies (input: sorted survivors in d_sbox, count in d_count) ----
    std::vector<uint8_t> keep(n);
    auto check_keep = [&](const std::vector<uint8_t>& want) {
        CUDA_CHECK(cudaMemcpy(keep.data(), d_keep, n, cudaMemcpyDeviceToHost));
        return keep == want;
    };
    const dim3 gM(cols, cols);
    const std::vector<std::tuple<const char*, bool, std::function<void()>>> st = {
        {"2. Greedy serial NMS (one thread)", true, [&]() { n_serial<<<1, 1>>>(d_sbox, d_count, d_keep); }},
        {"3. Bitmask NMS, parallel masks + serial sweep", true, [&]() { n_mask<<<gM, TB>>>(d_sbox, d_count, d_mask, cols); n_sweep_serial<<<1, 1>>>(d_mask, d_count, d_keep, cols); }},
        {"4. Bitmask NMS, parallel masks + warp sweep", true, [&]() { n_mask<<<gM, TB>>>(d_sbox, d_count, d_mask, cols); n_sweep_warp<<<1, 32>>>(d_mask, d_count, d_keep, cols); }},
        {"5. Fast-NMS (parallel, approximate)", false, [&]() { n_fast<<<(n + 7) / 8, BLOCK>>>(d_sbox, d_count, d_keep); }},
    };
    for (const auto& [name, exact, run] : st) {
        CUDA_CHECK(cudaMemset(d_keep, 2, NB));
        run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        const bool ok = check_keep(exact ? greedy : fastref);
        row(name, benchmark(run), ok);
    }
    // ---- 6: compact kept boxes (after strategy 4) ----
    {
        n_mask<<<gM, TB>>>(d_sbox, d_count, d_mask, cols);
        n_sweep_warp<<<1, 32>>>(d_mask, d_count, d_keep, cols);
        auto r6 = [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::Flagged(d_tmp, b, d_sbox, d_keep, d_kbox, d_kcount, n)); };
        r6(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        int kc = 0;
        CUDA_CHECK(cudaMemcpy(&kc, d_kcount, 4, cudaMemcpyDeviceToHost));
        std::vector<float4> kb(std::max(kc, 1));
        CUDA_CHECK(cudaMemcpy(kb.data(), d_kbox, kc * 16ull, cudaMemcpyDeviceToHost));
        bool ok = kc == kept_g;
        for (int i = 0, k = 0; i < n && ok; ++i) if (greedy[i]) ok = std::memcmp(&kb[k++], &sb[i], 16) == 0;
        row("6. Ordered compaction of kept boxes (CUB Flagged)", benchmark(r6), ok);
    }
    std::printf("\n  Fast-NMS differs from greedy on %d boxes (it suppresses more).\n", kept_g - kept_f);
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_box), static_cast<void*>(d_sbox), static_cast<void*>(d_kbox), static_cast<void*>(d_score),
                    static_cast<void*>(d_skey), static_cast<void*>(d_idx), static_cast<void*>(d_sidx), static_cast<void*>(d_iota),
                    static_cast<void*>(d_count), static_cast<void*>(d_kcount), static_cast<void*>(d_flag), static_cast<void*>(d_keep),
                    static_cast<void*>(d_mask), static_cast<void*>(d_sel_score), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SCORE FILTER + NMS
// ============================================================================
//
//  #   | Strategy                       | Parallel part        | Sequential part        | Exact | Use when
//  ----+--------------------------------+----------------------+------------------------+-------+------------------------
//  1a  | filter, warp-aggregated        | all                  | —                      | set   | order not needed
//  1b  | ordered filter + sort          | all                  | —                      | yes   | DEFAULT before NMS
//  2   | greedy serial                  | none                 | all IoUs               | yes   | never
//  3   | bitmask + serial sweep         | n^2/2 IoUs           | bit ORs, 1 thread      | yes   | torchvision-style
//  4   | bitmask + warp sweep           | n^2/2 IoUs           | bit ORs, 32 lanes      | yes   | DEFAULT exact NMS
//  5   | Fast-NMS                       | all                  | none                   | no    | real-time, accuracy trade-off
//  6   | ordered compaction of kept     | all                  | —                      | yes   | final output
//
//  THE LESSONS:
//    1. A filter whose predicate depends on earlier decisions is sequential: parallelize the
//       expensive part (pairwise tests) and keep only a cheap bit sweep sequential.
//    2. Bitmasks compress the dependency information 32-64x.
//    3. Relaxing the semantics (Fast-NMS) removes the dependency entirely.
// ============================================================================
