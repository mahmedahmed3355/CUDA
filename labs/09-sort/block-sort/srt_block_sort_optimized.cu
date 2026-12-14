// ============================================================================
//  BLOCK-LEVEL SORT: MANY SMALL ARRAYS SORTED ON CHIP — OPTIMIZATION STRATEGIES
// ============================================================================
//  Problem: 16M uint32 keys = many independent arrays of N = 256 / 1,024 /
//  4,096 keys; sort each array. One thread block owns one array, so the
//  whole sort happens in shared memory and registers.
//  This is the building block of every device-wide sort (radix sort sorts
//  tiles locally before scattering, merge sort starts from sorted tiles),
//  and an application on its own: per-row sorts, small-batch top-k, sorting
//  the neighbours of each particle, sorting per-pixel fragments (OIT).
//
//  Sorting networks (odd-even transposition, bitonic) have a FIXED sequence
//  of compare-exchanges: no data-dependent branches, ideal for SIMT. The
//  optimizations move compare-exchanges from shared memory into registers
//  (strides inside a thread) and warp shuffles (strides inside a warp).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo srt_block_sort_optimized.cu -o srt_block
//  Run:     ./srt_block
//
//  Strategy list (block of 256 threads per array):
//   BASIC
//     1. Odd-even transposition sort in shared memory (N rounds, O(N^2) compares)
//     2. Bitonic sort in shared memory (log2(N)(log2(N)+1)/2 stages, one barrier each)
//   ADVANCED
//     3. Bitonic in registers + warp shuffles + shared memory: strides < ITEMS inside a thread,
//        strides < 32 x ITEMS with __shfl_xor_sync, only larger strides through shared memory
//     4. CUB BlockRadixSort (keys in registers, digit passes through shared memory)
//     5. CUB BlockMergeSort (register sort + merge-path merges)
//   COMBINED
//     6. Array-size sweep N = 256 / 1,024 / 4,096 (ITEMS = 1 / 4 / 16 keys per thread)
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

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

constexpr int BLOCK = 256;
constexpr int TOTAL = 1 << 24;
constexpr unsigned FULL_MASK = 0xffffffffu;

struct Less { __device__ bool operator()(const unsigned& a, const unsigned& b) const { return a < b; } };


// ============================================================
// 1. ODD-EVEN TRANSPOSITION SORT (shared memory)
// ============================================================
// Definition: N rounds; in even rounds compare-exchange pairs (0,1),(2,3)..,
//   in odd rounds (1,2),(3,4)...; a barrier after each round.
// Idea: the simplest sorting network.
// Advantages: trivial, branch-free. Disadvantages: N rounds and N^2/2
//   compares: 4,096 barriers for N = 4,096.

template <int N>
__global__ void __launch_bounds__(BLOCK)
b_odd_even(unsigned* __restrict__ data)
{
    __shared__ unsigned s[N];
    unsigned* a = data + static_cast<size_t>(blockIdx.x) * N;
    for (int i = threadIdx.x; i < N; i += BLOCK) s[i] = a[i];
    __syncthreads();
    for (int round = 0; round < N; ++round) {
        for (int p = threadIdx.x; p < N / 2; p += BLOCK) {
            const int i = 2 * p + (round & 1);
            if (i + 1 < N) { const unsigned x = s[i], y = s[i + 1]; if (x > y) { s[i] = y; s[i + 1] = x; } }
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < N; i += BLOCK) a[i] = s[i];
}


// ============================================================
// 2. BITONIC SORT IN SHARED MEMORY
// ============================================================
// Definition: for k = 2, 4, .., N (size of bitonic sequences) and
//   j = k/2, .., 1 (compare distance): element i is compared with i ^ j,
//   ascending if (i & k) == 0. Each (k, j) stage = N/2 independent
//   compare-exchanges + one barrier.
// Idea: O(N log^2 N) compares in O(log^2 N) parallel stages.
// Advantages: 78 stages for N = 4,096 instead of 4,096 rounds.
// Disadvantages: every stage goes through shared memory + a block barrier.

template <int N>
__global__ void __launch_bounds__(BLOCK)
b_bitonic_smem(unsigned* __restrict__ data)
{
    __shared__ unsigned s[N];
    unsigned* a = data + static_cast<size_t>(blockIdx.x) * N;
    for (int i = threadIdx.x; i < N; i += BLOCK) s[i] = a[i];
    __syncthreads();
    for (int k = 2; k <= N; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = threadIdx.x; p < N / 2; p += BLOCK) {
                const int i = 2 * j * (p / j) + (p % j);          // lower element of the p-th pair
                const int l = i + j;
                const bool asc = (i & k) == 0;
                const unsigned x = s[i], y = s[l];
                if ((x > y) == asc) { s[i] = y; s[l] = x; }
            }
            __syncthreads();
        }
    for (int i = threadIdx.x; i < N; i += BLOCK) a[i] = s[i];
}


// ============================================================
// 3. BITONIC: REGISTERS + SHUFFLES + SHARED MEMORY
// ============================================================
// Definition: thread t holds ITEMS consecutive keys (element e = t*ITEMS+q).
//   Every stage uses the "keep" form: new[e] = (e is the lower of the pair)
//   == ascending ? min(v[e], v[e^j]) : max(...). The partner e^j is
//     j < ITEMS            : another register of the same thread (static index)
//     j < 32 * ITEMS       : the same register of lane (lane ^ j/ITEMS) -> __shfl_xor_sync
//     j >= 32 * ITEMS      : another warp -> exchange through shared memory
// Idea: most stages of a bitonic network have small strides; those need no
//   shared memory and no block barrier at all.
// Advantages: far fewer barriers and shared-memory accesses than 2.
// Disadvantages: more code; register arrays must be indexed statically
//   (the register stages are unrolled over compile-time strides).

template <int ITEMS>
__device__ __forceinline__ unsigned keep(unsigned mine, unsigned other, int e, int j, int k)
{
    const bool lower = (e & j) == 0, asc = (e & k) == 0;
    return (lower == asc) ? min(mine, other) : max(mine, other);
}

template <int ITEMS>
__global__ void __launch_bounds__(BLOCK)
b_bitonic_regs(unsigned* __restrict__ data)
{
    constexpr int N = BLOCK * ITEMS;
    __shared__ unsigned s[N];
    const int t = threadIdx.x;
    unsigned* a = data + static_cast<size_t>(blockIdx.x) * N;
    unsigned r[ITEMS];
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) r[q] = a[t * ITEMS + q];
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j >= ITEMS; j >>= 1) {
            if (j >= 32 * ITEMS) {                                // cross-warp: shared memory
                #pragma unroll
                for (int q = 0; q < ITEMS; ++q) s[t * ITEMS + q] = r[q];
                __syncthreads();
                unsigned o[ITEMS];
                #pragma unroll
                for (int q = 0; q < ITEMS; ++q) o[q] = s[(t * ITEMS + q) ^ j];
                __syncthreads();
                #pragma unroll
                for (int q = 0; q < ITEMS; ++q) r[q] = keep<ITEMS>(r[q], o[q], t * ITEMS + q, j, k);
            } else {                                              // inside the warp: shuffles
                const int m = j / ITEMS;
                #pragma unroll
                for (int q = 0; q < ITEMS; ++q) {
                    const unsigned o = __shfl_xor_sync(FULL_MASK, r[q], m);
                    r[q] = keep<ITEMS>(r[q], o, t * ITEMS + q, j, k);
                }
            }
        }
        #pragma unroll
        for (int jj = ITEMS / 2; jj > 0; jj >>= 1) {              // inside the thread: registers
            if (jj < k) {
                unsigned nr[ITEMS];
                #pragma unroll
                for (int q = 0; q < ITEMS; ++q) nr[q] = keep<ITEMS>(r[q], r[q ^ jj], t * ITEMS + q, jj, k);
                #pragma unroll
                for (int q = 0; q < ITEMS; ++q) r[q] = nr[q];
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) a[t * ITEMS + q] = r[q];
}


// ============================================================
// 4 / 5. CUB BLOCK SORTS
// ============================================================
// 4: cub::BlockRadixSort: per 4-bit digit (8 passes for 32 bits), a block
//    histogram + scan + exchange through shared memory. Work O(N x passes),
//    independent of the order of the input; limited key types.
// 5: cub::BlockMergeSort: each thread sorts its ITEMS keys in registers,
//    then log2(BLOCK) merge rounds with merge-path partitioning; any
//    comparator, O(N log N).

template <int ITEMS>
__global__ void __launch_bounds__(BLOCK)
b_cub_radix(unsigned* __restrict__ data)
{
    using Sort = cub::BlockRadixSort<unsigned, BLOCK, ITEMS>;
    __shared__ typename Sort::TempStorage tmp;
    unsigned* a = data + static_cast<size_t>(blockIdx.x) * BLOCK * ITEMS;
    unsigned r[ITEMS];
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) r[q] = a[threadIdx.x * ITEMS + q];
    Sort(tmp).Sort(r);
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) a[threadIdx.x * ITEMS + q] = r[q];
}

template <int ITEMS>
__global__ void __launch_bounds__(BLOCK)
b_cub_merge(unsigned* __restrict__ data)
{
    using Sort = cub::BlockMergeSort<unsigned, BLOCK, ITEMS>;
    __shared__ typename Sort::TempStorage tmp;
    unsigned* a = data + static_cast<size_t>(blockIdx.x) * BLOCK * ITEMS;
    unsigned r[ITEMS];
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) r[q] = a[threadIdx.x * ITEMS + q];
    Sort(tmp).Sort(r, Less());
    #pragma unroll
    for (int q = 0; q < ITEMS; ++q) a[threadIdx.x * ITEMS + q] = r[q];
}


// ============================================================
// HOST
// ============================================================

template <typename Launcher>
static float benchmark(Launcher launch, const std::function<void()>& reset)
{
    // every run must start from unsorted data: time reset + sort, then subtract the reset alone
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    auto time_it = [&](const std::function<void()>& f) {
        f(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < 10; ++i) f();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaGetLastError());
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        return ms / 10;
    };
    const float both = time_it([&]() { reset(); launch(); });
    const float only_reset = time_it(reset);
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return std::max(0.0f, both - only_reset);
}

template <int ITEMS>
static bool run_size(unsigned* d_data, const unsigned* d_orig, const std::vector<unsigned>& h, bool& all_ok)
{
    constexpr int N = BLOCK * ITEMS;
    const int arrays = TOTAL / N;
    std::vector<unsigned> ref(h), got(TOTAL);
    for (int a = 0; a < arrays; ++a) std::sort(ref.begin() + static_cast<size_t>(a) * N, ref.begin() + static_cast<size_t>(a + 1) * N);
    auto reset = [&]() { CUDA_CHECK(cudaMemcpyAsync(d_data, d_orig, TOTAL * 4ull, cudaMemcpyDeviceToDevice)); };
    const std::vector<std::pair<const char*, std::function<void()>>> st = {
        {"1. Odd-even transposition (smem)",    [&]() { b_odd_even<N><<<arrays, BLOCK>>>(d_data); }},
        {"2. Bitonic, shared memory",           [&]() { b_bitonic_smem<N><<<arrays, BLOCK>>>(d_data); }},
        {"3. Bitonic, registers+shuffles+smem", [&]() { b_bitonic_regs<ITEMS><<<arrays, BLOCK>>>(d_data); }},
        {"4. CUB BlockRadixSort",               [&]() { b_cub_radix<ITEMS><<<arrays, BLOCK>>>(d_data); }},
        {"5. CUB BlockMergeSort",               [&]() { b_cub_merge<ITEMS><<<arrays, BLOCK>>>(d_data); }},
    };
    std::printf("N = %d keys per array (%d arrays, %d keys per thread)\n", N, arrays, ITEMS);
    std::printf("  %-40s %10s %12s %8s\n", "Strategy", "ms", "Mkeys/s", "sorted");
    std::printf("  %s\n", std::string(74, '-').c_str());
    for (const auto& [name, run] : st) {
        reset(); run(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_data, TOTAL * 4ull, cudaMemcpyDeviceToHost));
        const bool ok = got == ref;
        all_ok = all_ok && ok;
        const float ms = benchmark(run, reset);
        std::printf("  %-40s %10.3f %12.0f %8s\n", name, ms, TOTAL / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
    }
    std::printf("\n");
    return true;
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s. %d uint32 keys split into independent arrays; one block of %d threads per array.\n", prop.name, TOTAL, BLOCK);
    std::printf("Times exclude the copy that restores the unsorted input before each run.\n\n");
    std::vector<unsigned> h(TOTAL);
    uint32_t s = 1u;
    for (auto& x : h) { s = s * 1664525u + 1013904223u; x = s; }
    unsigned *d_data, *d_orig;
    CUDA_CHECK(cudaMalloc(&d_data, TOTAL * 4ull)); CUDA_CHECK(cudaMalloc(&d_orig, TOTAL * 4ull));
    CUDA_CHECK(cudaMemcpy(d_orig, h.data(), TOTAL * 4ull, cudaMemcpyHostToDevice));
    bool all_ok = true;
    run_size<1>(d_data, d_orig, h, all_ok);
    run_size<4>(d_data, d_orig, h, all_ok);
    run_size<16>(d_data, d_orig, h, all_ok);
    std::printf("6. Size sweep = the three tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUDA_CHECK(cudaFree(d_data)); CUDA_CHECK(cudaFree(d_orig));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — BLOCK-LEVEL SORT
// ============================================================================
//
//  #  | Strategy                       | Compares        | Barriers (N=4096) | Key types      | Use when
//  ---+--------------------------------+-----------------+-------------------+----------------+-----------------------
//  1  | odd-even transposition         | N^2 / 2         | 4,096             | any            | never (teaching)
//  2  | bitonic, shared memory         | N log^2 N / 4   | 78                | any            | simple + any comparator
//  3  | bitonic, regs + shuffles       | N log^2 N / 4   | ~ (stages >= 32x ITEMS) x 2 | any   | DEFAULT hand-written block sort
//  4  | CUB BlockRadixSort             | — (8 digit passes) | per pass       | ints / floats  | integer keys, large N
//  5  | CUB BlockMergeSort             | N log N         | log2(BLOCK)       | any comparator | custom comparators
//
//  THE LESSONS:
//    1. Sorting networks are branch-free: perfect for SIMT.
//    2. Put small strides in registers and warp shuffles; only big strides need shared memory.
//    3. Radix sort cost does not depend on the data; comparison sorts depend on N log N.
// ============================================================================
