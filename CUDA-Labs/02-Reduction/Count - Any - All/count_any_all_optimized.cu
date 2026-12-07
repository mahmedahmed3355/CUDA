// ============================================================================
//  COUNT / ANY / ALL — OPTIMIZATION STRATEGIES (Predicate reductions)
// ============================================================================
//  count = number of i with pred(x[i])
//  any   = exists i with pred(x[i])        all = for every i, pred(x[i])
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo count_any_all_optimized.cu -o count
//  Run:     ./count
//
//  Where it is used: number of non-zeros (sparsity), tokens that are not
//  padding, "is there a NaN/Inf anywhere?" (mixed-precision overflow check
//  before every optimizer step), early stopping checks, stream compaction
//  (filter: count + where to write), top-k thresholds, histogram-like tests.
//
//  What is NEW compared with Sum / Max:
//
//    1. THE VALUES ARE BITS. A predicate is 0 or 1. The hardware has
//       instructions that work on 32 predicates at once:
//         __ballot_sync(mask, p)    -> 32-bit word, bit k = predicate of lane k
//         __popc(word)              -> number of set bits (one instruction)
//         __any_sync / __all_sync   -> warp-wide OR / AND of a predicate
//         __syncthreads_count(p)    -> block-wide count, fused with a barrier
//         __syncthreads_or / _and   -> block-wide any / all
//
//    2. INTEGERS ARE EXACT. Integer addition is associative, so every strategy
//       (atomics included) returns the SAME count. Validation is exact (==).
//
//    3. EARLY EXIT. Any/All can stop as soon as the answer is known. Time then
//       depends on WHERE the first match is, not on N. Best case: tiny.
//       Worst case (no match): a full scan, like Count.
//
//    4. COUNT + POSITION = STREAM COMPACTION. When every matching thread needs
//       a SLOT in an output array, the count becomes a running atomic counter.
//       Warp-aggregated atomics turn 32 atomics into 1.
//
//    5. PACK BOOLEANS AS BITS. If the predicate is stored (masks), storing it
//       as bits instead of floats/bytes moves 32x / 8x fewer bytes.
//
//  Strategy list:
//     0. Bandwidth reference (cudaMemcpy D2D)
//     1. Naive: atomicAdd per matching element
//     2. Per-thread counter (float4) + block reduce + 1 atomic per block   (default)
//     3. __ballot_sync + __popc per warp
//     4. __syncthreads_count per block iteration
//     5. Stream compaction: (a) atomic per element, (b) warp-aggregated atomics
//     6. ANY with early exit (__any_sync + global flag): (a) match at 10%, (b) no match
//     7. ANY without early exit (full scan, benign-race flag write)
//     8. ALL with early exit (= NOT ANY(NOT pred))
//     9. Thrust count_if (returns the count to the host -> sync)
//    10. Bit-packed predicate mask + __popc (32 elements per 4 bytes)
// ============================================================================

#include <cuda_runtime.h>
#include <thrust/count.h>
#include <thrust/execution_policy.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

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

constexpr int BLOCK = 256;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr float THRESHOLD = 0.75f;      // count: x > 0.75  (~25% of uniform [0,1))
constexpr float RARE      = 2.0f;       // any/all: x > 2.0 happens only where planted

// NOTE on indices: int indices, valid for N well below 2^31.


// ============================================================
// SHARED HELPER: block sum of ints (exact)
// ============================================================

__device__ __forceinline__ int block_reduce_sum_int(int v)          // thread 0
{
    __shared__ int ws[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(FULL_MASK, v, o);
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    v = (threadIdx.x < BLOCK / 32) ? ws[lane] : 0;
    if (warp == 0) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(FULL_MASK, v, o);
    }
    return v;
}


// ============================================================
// 0. BANDWIDTH REFERENCE
// ============================================================
// A count reads 4N bytes. Early-exit versions may read far less, so their
// "effective GB/s" (computed on 4N) can exceed the hardware peak: that is the
// point of early exit, not a measuring error.


// ============================================================
// 1. NAIVE: atomicAdd PER MATCHING ELEMENT
// ============================================================
// How it works: one thread per element; if pred(x[i]) the thread does
//   atomicAdd(count, 1). ~N/4 atomics on ONE address.
// Memory optimization: coalesced reads; serialized atomics.
// Advantages:
//   - Trivial; exact; deterministic (integers).
// Disadvantages:
//   - Contention: time grows with the number of matches.
// Note: recent nvcc versions can AUTOMATICALLY warp-aggregate an atomicAdd of
//   a constant to a uniform address (it rewrites it like strategy 5b). If this
//   is surprisingly fast on your machine, that is why — check the SASS
//   (cuobjdump -sass) for a POPC before the RED/ATOM.

__global__ void count_atomic_naive(const float* __restrict__ x, int* __restrict__ count, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && x[i] > THRESHOLD) atomicAdd(count, 1);
}


// ============================================================
// 2. PER-THREAD COUNTER (float4) + BLOCK REDUCE + 1 ATOMIC / BLOCK — DEFAULT
// ============================================================
// How it works: occupancy-sized grid; each thread counts its matches in a
//   register (c += (x > t), a compare and an add, no branch) over a float4
//   grid-stride loop; one integer block reduction; thread 0 does ONE
//   atomicAdd. One kernel.
// Memory optimization: pure coalesced read stream (16-byte loads); G atomics.
// Advantages:
//   - Fastest general count; exact and deterministic even with atomics
//     (integer addition is associative) — unlike float Sum strategy 10.
// Disadvantages:
//   - Alignment + tail; counter must be zeroed (memset) before the launch.

__global__ void __launch_bounds__(BLOCK)
count_thread_counter(const float* __restrict__ x, int* __restrict__ count, int n)
{
    const float4* x4     = reinterpret_cast<const float4*>(x);
    const int     n4     = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    int c = 0;
    for (int v = tid; v < n4; v += stride) {
        const float4 a = x4[v];
        c += (a.x > THRESHOLD) + (a.y > THRESHOLD) + (a.z > THRESHOLD) + (a.w > THRESHOLD);
    }
    const int t = n4 * 4 + tid;
    if (t < n) c += (x[t] > THRESHOLD);

    c = block_reduce_sum_int(c);
    if (threadIdx.x == 0) atomicAdd(count, c);
}


// ============================================================
// 3. __ballot_sync + __popc PER WARP
// ============================================================
// How it works: the loop is WARP-UNIFORM (all 32 lanes iterate together over
//   32 consecutive elements). Each step: mask = __ballot_sync(FULL, pred);
//   the warp count grows by __popc(mask) — 32 predicates counted in 2
//   instructions. Lane 0 keeps the warp total; one atomic per warp.
// Memory optimization: same reads as 2 (scalar loads, coalesced).
// Advantages:
//   - Shows the warp-vote hardware; no shuffle tree needed for the count;
//     the ballot word also tells WHICH lanes matched (needed in 5b).
// Disadvantages:
//   - For a plain count it is NOT faster than 2: per-thread counters are
//     already free, and the extra warp-uniform loop logic costs a little.
//     One atomic per warp = 8x more atomics than per block.

__global__ void __launch_bounds__(BLOCK)
count_ballot(const float* __restrict__ x, int* __restrict__ count, int n)
{
    const int lane   = threadIdx.x & 31;
    const int warpId = (blockIdx.x * BLOCK + threadIdx.x) >> 5;
    const int warps  = (BLOCK * gridDim.x) >> 5;

    int c = 0;                                                     // meaningful in lane 0
    for (int base = warpId * 32; base < n; base += warps * 32) {   // warp-uniform
        const int  i    = base + lane;
        const bool p    = (i < n) && (x[i] > THRESHOLD);
        const unsigned m = __ballot_sync(FULL_MASK, p);
        c += __popc(m);
    }
    if (lane == 0) atomicAdd(count, c);
}


// ============================================================
// 4. __syncthreads_count PER BLOCK ITERATION
// ============================================================
// How it works: the loop is BLOCK-UNIFORM; each step every thread evaluates
//   its predicate and calls __syncthreads_count(p), which is a barrier that
//   ALSO returns the number of threads with p != 0 to every thread.
//   Thread 0 accumulates; one atomic per block.
// Memory optimization: same reads as 3.
// Advantages:
//   - Block-wide count in ONE hardware instruction, no shared memory, no
//     shuffles. Ideal when you need a barrier anyway (e.g. inside a tiled
//     algorithm) and a count for free with it.
// Disadvantages:
//   - A barrier EVERY iteration: the whole block waits for its slowest warp
//     each step -> fewer loads in flight -> usually the slowest of 2/3/4.

__global__ void __launch_bounds__(BLOCK)
count_syncthreads(const float* __restrict__ x, int* __restrict__ count, int n)
{
    int c = 0;                                                     // meaningful in thread 0
    for (int base = blockIdx.x * BLOCK; base < n; base += BLOCK * gridDim.x) {   // block-uniform
        const int  i = base + threadIdx.x;
        const bool p = (i < n) && (x[i] > THRESHOLD);
        c += __syncthreads_count(p);
    }
    if (threadIdx.x == 0) atomicAdd(count, c);
}


// ============================================================
// 5. STREAM COMPACTION: COUNT + WHERE TO WRITE
// ============================================================
// Task: write the INDICES of all matching elements into out[], packed.
//   Every matching thread needs a unique slot -> a shared running counter.
//
// (a) ATOMIC PER ELEMENT
// How it works: if pred: slot = atomicAdd(counter, 1); out[slot] = i.
// Advantages:
//   - Simplest compaction.
// Disadvantages:
//   - One atomic per match; scattered single-word writes.
//
// (b) WARP-AGGREGATED ATOMICS
// How it works (warp-uniform loop):
//   mask   = __ballot_sync(FULL, pred)               who matched in this warp
//   leader = __ffs(mask) - 1                         lowest matching lane
//   leader: base = atomicAdd(counter, __popc(mask))  ONE atomic for the warp
//   base   = __shfl_sync(FULL, base, leader)         broadcast the base slot
//   rank   = __popc(mask & ((1u << lane) - 1))       matches in lower lanes
//   if pred: out[base + rank] = i                    contiguous writes
// Memory optimization: up to 32x fewer atomics; a warp's matches land in
//   CONSECUTIVE slots -> the writes are (partially) coalesced.
// Advantages:
//   - The standard building block of filters, sparse construction, queues.
// Disadvantages:
//   - Output ORDER is not deterministic (warps reserve slots in random order);
//     the SET is. If order matters, use a scan-based compaction (Scan pattern).

__global__ void compact_atomic(const float* __restrict__ x, int* __restrict__ out,
                               int* __restrict__ counter, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && x[i] > THRESHOLD) {
        const int slot = atomicAdd(counter, 1);
        out[slot] = i;
    }
}

__global__ void __launch_bounds__(BLOCK)
compact_warp_aggregated(const float* __restrict__ x, int* __restrict__ out,
                        int* __restrict__ counter, int n)
{
    const int lane   = threadIdx.x & 31;
    const int warpId = (blockIdx.x * BLOCK + threadIdx.x) >> 5;
    const int warps  = (BLOCK * gridDim.x) >> 5;

    for (int base_i = warpId * 32; base_i < n; base_i += warps * 32) {
        const int      i    = base_i + lane;
        const bool     p    = (i < n) && (x[i] > THRESHOLD);
        const unsigned mask = __ballot_sync(FULL_MASK, p);
        if (mask == 0) continue;                                   // warp-uniform

        const int leader = __ffs(mask) - 1;
        int slot = 0;
        if (lane == leader) slot = atomicAdd(counter, __popc(mask));
        slot = __shfl_sync(FULL_MASK, slot, leader);
        if (p) out[slot + __popc(mask & ((1u << lane) - 1u))] = i;
    }
}


// ============================================================
// 6. ANY WITH EARLY EXIT (__any_sync + global flag)
// ============================================================
// How it works: warp-uniform grid-stride loop. Each step:
//   - lane 0 reads the global flag (volatile: always from L2, never stale L1)
//     and broadcasts it; if set, the whole warp returns.
//   - __any_sync(FULL, pred): if any lane matched, lane 0 sets the flag and
//     the warp returns.
//   The flag is 0 before the launch (memset). Other warps see it within one
//   iteration and stop.
// Memory optimization: reads only up to the first match (plus one stride).
//   With the match at 10% of the array: ~10% of the bytes.
// Advantages:
//   - Best case is far below a full scan; typical for "is there any NaN?",
//     "did anything change?" convergence flags.
// Disadvantages:
//   - Worst case (no match) is a full scan PLUS the flag checks (6b).
//   - Grid-stride order matters: the scan sweeps the array front to back, so a
//     match near the END is found late.

__global__ void __launch_bounds__(BLOCK)
any_early_exit(const float* __restrict__ x, int* __restrict__ flag, int n)
{
    const int lane   = threadIdx.x & 31;
    const int warpId = (blockIdx.x * BLOCK + threadIdx.x) >> 5;
    const int warps  = (BLOCK * gridDim.x) >> 5;
    volatile int* vflag = flag;

    for (int base = warpId * 32; base < n; base += warps * 32) {
        int stop = (lane == 0) ? *vflag : 0;
        stop = __shfl_sync(FULL_MASK, stop, 0);
        if (stop) return;                                          // someone found it

        const int  i = base + lane;
        const bool p = (i < n) && (x[i] > RARE);
        if (__any_sync(FULL_MASK, p)) {
            if (lane == 0) *vflag = 1;
            return;
        }
    }
}


// ============================================================
// 7. ANY WITHOUT EARLY EXIT (full scan, benign race)
// ============================================================
// How it works: every thread scans its part (float4 grid-stride); a thread
//   that sees a match writes flag = 1 with a PLAIN store.
// Why no atomic: all writers write the SAME value (1); whichever lands, the
//   result is 1. A "benign race" — no read-modify-write is involved.
//   (For a reduction of different values you would need an atomic.)
// Advantages:
//   - Simplest any; no per-iteration flag reads; constant time.
// Disadvantages:
//   - Always reads everything, even when the answer was known at element 0.

__global__ void __launch_bounds__(BLOCK)
any_full_scan(const float* __restrict__ x, int* __restrict__ flag, int n)
{
    const float4* x4     = reinterpret_cast<const float4*>(x);
    const int     n4     = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    bool found = false;
    for (int v = tid; v < n4; v += stride) {
        const float4 a = x4[v];
        found |= (a.x > RARE) | (a.y > RARE) | (a.z > RARE) | (a.w > RARE);
    }
    const int t = n4 * 4 + tid;
    if (t < n) found |= (x[t] > RARE);

    if (__syncthreads_or(found) && threadIdx.x == 0) *flag = 1;   // one store per block
}


// ============================================================
// 8. ALL WITH EARLY EXIT  (all(p) == !any(!p))
// ============================================================
// How it works: same kernel shape as 6, searching for a COUNTER-EXAMPLE
//   (an element with x >= RARE breaks "all x < RARE"). The flag means
//   "counter-example found"; all = (flag == 0).
// Advantages:
//   - Same early exit as Any; the identity all(p) = !any(!p) means one
//     kernel serves both.
// Disadvantages:
//   - When the answer is TRUE (no counter-example) it must read everything.

__global__ void __launch_bounds__(BLOCK)
all_early_exit(const float* __restrict__ x, int* __restrict__ violated, int n)
{
    const int lane   = threadIdx.x & 31;
    const int warpId = (blockIdx.x * BLOCK + threadIdx.x) >> 5;
    const int warps  = (BLOCK * gridDim.x) >> 5;
    volatile int* vflag = violated;

    for (int base = warpId * 32; base < n; base += warps * 32) {
        int stop = (lane == 0) ? *vflag : 0;
        stop = __shfl_sync(FULL_MASK, stop, 0);
        if (stop) return;

        const int  i  = base + lane;
        const bool ok = (i >= n) || (x[i] < RARE);                 // out of range counts as "ok"
        if (!__all_sync(FULL_MASK, ok)) {
            if (lane == 0) *vflag = 1;
            return;
        }
    }
}


// ============================================================
// 9. THRUST count_if
// ============================================================
// How it works: thrust::count_if(thrust::device, first, last, pred) — a
//   transform-reduce inside the library.
// The catch: it RETURNS AN int TO THE HOST, so every call synchronizes
//   (allocates temp storage, launches, copies the result back, waits).
// Advantages:
//   - One line; correct; any predicate (a functor).
// Disadvantages:
//   - Hidden sync + temp allocation per call; cannot be fused or captured in
//     a CUDA Graph. For a device-side result use cub::DeviceReduce with a
//     transform iterator, or your own kernel (2).

struct GreaterThan {
    float t;
    __host__ __device__ bool operator()(float v) const { return v > t; }
};


// ============================================================
// 10. BIT-PACKED PREDICATE MASK + __popc
// ============================================================
// How it works: the predicate is STORED as a bitmask (bit k of word w =
//   pred(x[32w + k])), built once with __ballot_sync. Counting = sum of
//   __popc(word) over N/32 words (uint4 loads: 128 elements per load).
// Memory optimization: N/8 bytes instead of 4N -> 32x fewer bytes than float
//   data, 8x fewer than a bool/byte mask.
// Advantages:
//   - The fastest possible count when masks are reused: attention / padding
//     masks, sparse-structure masks, bitmap indexes, visited-sets in BFS.
// Disadvantages:
//   - Only pays off if the mask is built once and used many times; building
//     it costs a full read of the data.

__global__ void __launch_bounds__(BLOCK)
build_bitmask(const float* __restrict__ x, unsigned* __restrict__ bits, int n)
{
    const int lane   = threadIdx.x & 31;
    const int warpId = (blockIdx.x * BLOCK + threadIdx.x) >> 5;
    const int warps  = (BLOCK * gridDim.x) >> 5;
    for (int w = warpId; w * 32 < n; w += warps) {
        const int      i = w * 32 + lane;
        const unsigned m = __ballot_sync(FULL_MASK, (i < n) && (x[i] > THRESHOLD));
        if (lane == 0) bits[w] = m;
    }
}

__global__ void __launch_bounds__(BLOCK)
count_bitmask(const unsigned* __restrict__ bits, int* __restrict__ count, int words)
{
    const uint4* b4     = reinterpret_cast<const uint4*>(bits);
    const int    w4     = words / 4;
    const int    tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int    stride = BLOCK * gridDim.x;

    int c = 0;
    for (int v = tid; v < w4; v += stride) {
        const uint4 q = b4[v];
        c += __popc(q.x) + __popc(q.y) + __popc(q.z) + __popc(q.w);
    }
    const int t = w4 * 4 + tid;
    if (t < words) c += __popc(bits[t]);

    c = block_reduce_sum_int(c);
    if (threadIdx.x == 0) atomicAdd(count, c);
}


// ============================================================
// HOST HELPERS
// ============================================================

static void initialize_data(std::vector<float>& x)
{
    uint32_t state = 12345u;
    for (float& v : x) {
        state = state * 1664525u + 1013904223u;
        v = (state >> 8) * (1.0f / 16777216.0f);              // [0, 1): never > RARE
    }
}

static bool is_aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

template <typename Launcher>
static float benchmark(Launcher launch, int iterations)
{
    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < 3; ++i) launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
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

static int read_int(const int* d)
{
    int h = 0;
    CUDA_CHECK(cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost));
    return h;
}

struct Result {
    std::string name;
    float       ms;
    double      bytes;          // logical bytes (4N for full-array work)
    std::string answer;
    bool        deterministic;
    bool        ok;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int N          = (1 << 24) + 3;
    const int ITERATIONS = 100;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    const int G_TC  = occupancy_grid(count_thread_counter,    numSMs);
    const int G_BAL = occupancy_grid(count_ballot,            numSMs);
    const int G_STC = occupancy_grid(count_syncthreads,       numSMs);
    const int G_WA  = occupancy_grid(compact_warp_aggregated, numSMs);
    const int G_ANY = occupancy_grid(any_early_exit,          numSMs);
    const int G_FS  = occupancy_grid(any_full_scan,           numSMs);
    const int G_ALL = occupancy_grid(all_early_exit,          numSMs);
    const int G_BM  = occupancy_grid(count_bitmask,           numSMs);

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d, count predicate x > %.2f (~25%%), any/all predicate x > %.1f (planted)\n\n",
                N, THRESHOLD, RARE);

    // ---------------- Data ----------------
    std::vector<float> h_x(N);
    initialize_data(h_x);                                   // no element > RARE
    std::vector<float> h_hit = h_x;
    h_hit[N / 10] = 5.0f;                                   // one rare match at 10% of the array

    int ref_count = 0;
    std::vector<int> ref_idx;
    for (int i = 0; i < N; ++i) if (h_x[i] > THRESHOLD) { ++ref_count; ref_idx.push_back(i); }

    float *d_x = nullptr, *d_hit = nullptr, *d_copy = nullptr;
    int *d_count = nullptr, *d_flag = nullptr, *d_out = nullptr;
    unsigned* d_bits = nullptr;
    const int words = (N + 31) / 32;
    CUDA_CHECK(cudaMalloc(&d_x,    N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hit,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_copy, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_flag,  sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out,   N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_bits,  words * sizeof(unsigned)));
    CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hit, h_hit.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    const bool aligned = is_aligned16(d_x) && is_aligned16(d_hit);

    std::vector<Result> results;
    const double B = 4.0 * N;

    results.push_back({"0. Bandwidth reference (memcpy D2D)",
                       benchmark([&]() { CUDA_CHECK(cudaMemcpyAsync(d_copy, d_x, N * sizeof(float),
                                                                    cudaMemcpyDeviceToDevice)); }, ITERATIONS),
                       8.0 * N, "-", true, true});

    // Helper for the COUNT variants: validate (exact), repeat 5x (determinism), time.
    auto add_count = [&](const char* name, const std::function<void()>& run, int iters) {
        CUDA_CHECK(cudaMemset(d_count, 0xFF, sizeof(int)));          // poison (run() zeroes it)
        run(); CUDA_KERNEL_CHECK();
        const int first = read_int(d_count);
        bool same = true;
        for (int r = 0; r < 5; ++r) { run(); same = same && (read_int(d_count) == first); }
        results.push_back({name, benchmark(run, iters), B, std::to_string(first), same, first == ref_count});
    };

    // ---------------- COUNT ----------------
    add_count("1. Naive atomicAdd per match", [&]() {
        CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(int)));
        count_atomic_naive<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(d_x, d_count, N); }, 10);
    if (aligned)
        add_count("2. Thread counter (float4) + 1 atomic", [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(int)));
            count_thread_counter<<<G_TC, BLOCK>>>(d_x, d_count, N); }, ITERATIONS);
    add_count("3. __ballot_sync + __popc", [&]() {
        CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(int)));
        count_ballot<<<G_BAL, BLOCK>>>(d_x, d_count, N); }, ITERATIONS);
    add_count("4. __syncthreads_count", [&]() {
        CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(int)));
        count_syncthreads<<<G_STC, BLOCK>>>(d_x, d_count, N); }, ITERATIONS);

    // ---------------- 5. COMPACTION ----------------
    {
        auto check_compaction = [&]() {
            const int c = read_int(d_count);
            if (c != ref_count) return false;
            std::vector<int> got(c);
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, c * sizeof(int), cudaMemcpyDeviceToHost));
            std::sort(got.begin(), got.end());               // order is not deterministic; the set is
            return got == ref_idx;
        };
        const double bytesC = B + 4.0 * ref_count;           // read x + write the indices

        auto run_a = [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(int)));
            compact_atomic<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(d_x, d_out, d_count, N); };
        run_a(); CUDA_KERNEL_CHECK();
        const bool okA = check_compaction();
        results.push_back({"5a. Compaction: atomic per element", benchmark(run_a, 10), bytesC,
                           std::to_string(read_int(d_count)) + " idx", true, okA});

        auto run_b = [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(int)));
            compact_warp_aggregated<<<G_WA, BLOCK>>>(d_x, d_out, d_count, N); };
        run_b(); CUDA_KERNEL_CHECK();
        const bool okB = check_compaction();
        results.push_back({"5b. Compaction: warp-aggregated", benchmark(run_b, ITERATIONS), bytesC,
                           std::to_string(read_int(d_count)) + " idx", true, okB});
    }

    // ---------------- 6-8. ANY / ALL ----------------
    {
        auto any_run = [&](const float* src) {
            return [&, src]() {
                CUDA_CHECK(cudaMemsetAsync(d_flag, 0, sizeof(int)));
                any_early_exit<<<G_ANY, BLOCK>>>(src, d_flag, N); };
        };
        auto r6a = any_run(d_hit);
        r6a(); CUDA_KERNEL_CHECK();
        const bool a6a = read_int(d_flag) == 1;
        results.push_back({"6a. Any, early exit (match at 10%)", benchmark(r6a, ITERATIONS), B,
                           a6a ? "true" : "false", true, a6a});

        auto r6b = any_run(d_x);
        r6b(); CUDA_KERNEL_CHECK();
        const bool a6b = read_int(d_flag) == 0;
        results.push_back({"6b. Any, early exit (no match)", benchmark(r6b, ITERATIONS), B,
                           a6b ? "false" : "true", true, a6b});

        if (aligned) {
            auto r7 = [&]() {
                CUDA_CHECK(cudaMemsetAsync(d_flag, 0, sizeof(int)));
                any_full_scan<<<G_FS, BLOCK>>>(d_hit, d_flag, N); };
            r7(); CUDA_KERNEL_CHECK();
            const bool a7 = read_int(d_flag) == 1;
            results.push_back({"7. Any, full scan (match at 10%)", benchmark(r7, ITERATIONS), B,
                               a7 ? "true" : "false", true, a7});
        }

        auto r8 = [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_flag, 0, sizeof(int)));
            all_early_exit<<<G_ALL, BLOCK>>>(d_hit, d_flag, N); };
        r8(); CUDA_KERNEL_CHECK();
        const bool all_true = read_int(d_flag) == 0;          // expected: FALSE (5.0 breaks x < 2)
        results.push_back({"8. All x<2, early exit (breaks at 10%)", benchmark(r8, ITERATIONS), B,
                           all_true ? "true" : "false", true, !all_true});
    }

    // ---------------- 9. Thrust count_if (host result) ----------------
    {
        int got = 0;
        auto run = [&]() { got = (int)thrust::count_if(thrust::device, d_x, d_x + N, GreaterThan{THRESHOLD}); };
        run(); CUDA_KERNEL_CHECK();
        results.push_back({"9. thrust::count_if (syncs to host)", benchmark(run, ITERATIONS), B,
                           std::to_string(got), true, got == ref_count});
    }

    // ---------------- 10. Bitmask + popc ----------------
    {
        build_bitmask<<<occupancy_grid(build_bitmask, numSMs), BLOCK>>>(d_x, d_bits, N);   // once, not timed
        CUDA_KERNEL_CHECK();
        add_count("10. Bit-packed mask + __popc", [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_count, 0, sizeof(int)));
            count_bitmask<<<G_BM, BLOCK>>>(d_bits, d_count, words); }, ITERATIONS);
        results.back().bytes = 4.0 * words;                    // N/8 bytes actually read
    }

    // ---------------- Results table ----------------
    float naive_ms = 0.0f;
    for (const Result& r : results) if (r.name.rfind("1. ", 0) == 0) naive_ms = r.ms;

    std::printf("%-42s %9s %9s %8s %9s %14s %5s  %s\n",
                "Strategy", "ms", "GB/s*", "%peak", "vs naive", "answer", "same", "check");
    std::printf("%s\n", std::string(110, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        const double pct = peakGBs > 0.0 ? 100.0 * gbs / peakGBs : 0.0;
        std::printf("%-42s %9.4f %9.1f %7.1f%% %8.1fx %14s %5s  %s\n",
                    r.name.c_str(), r.ms, gbs, pct, naive_ms > 0.0f ? naive_ms / r.ms : 0.0,
                    r.answer.c_str(), r.deterministic ? "yes" : "NO", r.ok ? "OK" : "FAIL");
        all_ok = all_ok && r.ok;
    }
    std::printf("\n* GB/s uses the LOGICAL bytes (4N for full-array work). Early-exit rows read less,\n"
                "  so they can exceed the peak: that is the gain, not an error. Row 10 uses N/8 bytes.\n");
    std::printf("CPU reference count = %d\n", ref_count);
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_hit)); CUDA_CHECK(cudaFree(d_copy));
    CUDA_CHECK(cudaFree(d_count)); CUDA_CHECK(cudaFree(d_flag)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_bits));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — COUNT / ANY / ALL
// ============================================================================
//
//  #  | Strategy                  | How it works                               | Memory optimization          | Atomics     | Best for
//  ---+---------------------------+--------------------------------------------+------------------------------+-------------+-------------------------------
//  0  | memcpy reference          | —                                          | GB/s ceiling                 | —           | the bar
//  1  | atomic per match          | if p: atomicAdd(count, 1)                  | coalesced, serialized atomics| ~N/4        | never (unless nvcc aggregates)
//  2  | thread counter + float4   | c += (x > t) in registers, 1 atomic/block  | pure 16-byte read stream     | G           | DEFAULT count
//  3  | ballot + popc             | 32 predicates -> 1 word -> 1 popc          | same reads                   | per warp    | warp-level info (who matched)
//  4  | __syncthreads_count       | barrier that also counts                   | same reads, barrier per step | G           | count during tiled algorithms
//  5a | compaction, atomic/elem   | slot = atomicAdd(c, 1)                     | scattered writes             | per match   | never for many matches
//  5b | compaction, warp-aggr.    | ballot, leader atomic, popc rank           | 32x fewer atomics, grouped   | per warp    | filters, queues, sparse build
//  6  | any, early exit           | __any_sync + volatile flag, stop early     | reads up to the first match  | 0 (store)   | NaN/Inf checks, convergence
//  7  | any, full scan            | OR in registers, __syncthreads_or, store   | full read, no flag polling   | 0           | match unknown / likely late
//  8  | all, early exit           | all(p) = !any(!p), __all_sync              | reads up to a counter-example| 0           | validity checks
//  9  | thrust::count_if          | library, int returned to host              | tuned, but SYNC + temp alloc | —           | prototypes, host logic
//  10 | bitmask + popc            | stored bits, uint4 + 4 popc = 128 elements | N/8 bytes (32x fewer)        | G           | reused masks (padding, sparse)
//
//  THE LESSONS (what predicate reductions add):
//    1. Warp vote instructions (ballot, any, all, popc) count/test 32 lanes at
//       once; __syncthreads_count/_or/_and do it for a block with a barrier.
//    2. Integer reductions are exact: atomics are deterministic, test with ==.
//    3. Any/All can stop early; their time depends on the data, not only N.
//    4. Count + position = compaction; warp-aggregated atomics cut atomics 32x.
//    5. Same-value writes need no atomic (benign race).
//    6. Store booleans as bits when they are reused: 32x fewer bytes.
// ============================================================================
