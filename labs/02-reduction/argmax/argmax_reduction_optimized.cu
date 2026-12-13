// ============================================================================
//  ARGMAX REDUCTION — OPTIMIZATION STRATEGIES (Reduction pattern)
// ============================================================================
//  out = (max value, index of the max)   — ArgMin is the mirror image
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo argmax_reduction_optimized.cu -o argmax
//  Run:     ./argmax
//
//  Where it is used: classification (predicted class), greedy decoding in LLMs
//  (next token = argmax over the vocabulary, one per row), top-1 accuracy,
//  pivot search in LU decomposition, nearest neighbour (argmin of distances).
//
//  What is NEW compared with Sum and Max:
//
//    1. THE REDUCED THING IS A PAIR (value, index), not one number. Every step
//       of the tree moves and compares TWO registers. Shuffles move both.
//
//    2. TIE-BREAKING. If the max value appears at several indices, which one
//       wins? numpy / PyTorch: the FIRST (smallest index). Without an explicit
//       rule, the answer depends on which block finished first -> a different
//       index on different runs. The rule makes the operator associative AND
//       commutative again, so every strategy (atomics included) returns the
//       same pair. The test data puts the max at THREE indices on purpose.
//
//          combine(a, b) = b  if  b.value > a.value
//                             or (b.value == a.value and b.index < a.index)
//                          a  otherwise
//          identity      = (-INFINITY, INT_MAX)
//
//    3. ONE 64-BIT KEY = ONE ATOMIC. There is no atomic for a pair, but a pair
//       can be PACKED into one unsigned 64-bit integer whose integer order is
//       the argmax order:
//          high 32 bits = ordered key of the value   (bigger value -> bigger)
//          low  32 bits = 0xFFFFFFFF - index          (smaller index -> bigger)
//       Then atomicMax(unsigned long long) IS argmax with the tie-break built in.
//       Packing early also halves the shuffle work (one 64-bit value per step).
//
//    4. ROW-WISE ARGMAX is the real AI workload (one answer per row). The
//       question becomes: one WARP per row or one BLOCK per row?
//
//  Strategy list:
//     0. Bandwidth reference (cudaMemcpy D2D)
//     1. Naive: packed 64-bit atomicMax per element      -> what NOT to do
//     2. Shared-memory tree of pairs (two arrays), multi-pass
//     3. Warp shuffle of pairs + grid-stride, 2 kernels   -> the default
//     4. float4 + grid-stride, 2 kernels
//     5. Single pass: pairs in registers, ONE packed atomicMax per block
//     6. Single pass: pack early, reduce the 64-bit key everywhere
//     7. Row-wise argmax: (a) one warp per row, (b) one block per row
//     8. CUB  cub::DeviceReduce::ArgMax                   -> library reference
//     9. FP16 input (half2)                               -> half the bytes, exact
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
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
typedef unsigned long long u64;

// NOTE on indices: int indices, valid for N well below 2^31.


// ============================================================
// THE COMBINE RULE (value, index) with tie-break
// ============================================================
// Keeps (v, i) unless (v2, i2) is strictly better.
// NaN: every comparison with NaN is false, so a NaN candidate never wins
// -> NaN is IGNORED by this rule (see the table for the packed versions).

__device__ __forceinline__ void argmax_combine(float& v, int& i, float v2, int i2)
{
    if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
}

// Warp: 32 pairs -> lane 0. Both registers travel with every shuffle.
__device__ __forceinline__ void warp_argmax(float& v, int& i)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float v2 = __shfl_down_sync(FULL_MASK, v, offset);
        const int   i2 = __shfl_down_sync(FULL_MASK, i, offset);
        argmax_combine(v, i, v2, i2);
    }
}

// Block: BLOCK pairs -> thread 0. Two small shared arrays (8 values, 8 indices).
__device__ __forceinline__ void block_argmax(float& v, int& i)
{
    __shared__ float warp_v[BLOCK / 32];
    __shared__ int   warp_i[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    warp_argmax(v, i);
    if (lane == 0) { warp_v[warp] = v; warp_i[warp] = i; }
    __syncthreads();

    if (threadIdx.x < BLOCK / 32) { v = warp_v[lane]; i = warp_i[lane]; }
    else                          { v = -INFINITY;    i = INT_MAX;      }   // identity
    if (warp == 0) warp_argmax(v, i);
}


// ============================================================
// THE PACKED 64-BIT KEY
// ============================================================
// ordered key (same trick as the Max file): float order == unsigned order.
//   key = 0 is below every float, so packed 0 is the identity (memset 0).
//   +NaN maps ABOVE +inf -> in the packed versions a NaN WINS (PyTorch-like).

__device__ __forceinline__ unsigned float_to_key(float f)
{
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ u64 pack(float v, int i)
{
    return (static_cast<u64>(float_to_key(v)) << 32) | (0xFFFFFFFFu - static_cast<unsigned>(i));
}

static std::pair<float, int> unpack_host(u64 p)
{
    const unsigned k = static_cast<unsigned>(p >> 32);
    const unsigned u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    float v;
    std::memcpy(&v, &u, sizeof(v));
    const int i = static_cast<int>(0xFFFFFFFFu - static_cast<unsigned>(p & 0xFFFFFFFFull));
    return {v, i};
}

__device__ __forceinline__ u64 max_u64(u64 a, u64 b) { return a > b ? a : b; }

__device__ __forceinline__ u64 block_max_u64(u64 p)
{
    __shared__ u64 warp_p[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        p = max_u64(p, __shfl_down_sync(FULL_MASK, p, offset));     // 64-bit shuffle
    if (lane == 0) warp_p[warp] = p;
    __syncthreads();
    p = (threadIdx.x < BLOCK / 32) ? warp_p[lane] : 0ull;
    if (warp == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            p = max_u64(p, __shfl_down_sync(FULL_MASK, p, offset));
    }
    return p;
}


// ============================================================
// 0. BANDWIDTH REFERENCE
// ============================================================
// An argmax READS 4N bytes and writes 8. Compare GB/s with the copy.


// ============================================================
// 1. NAIVE: PACKED 64-BIT atomicMax PER ELEMENT
// ============================================================
// What:   every thread does atomicMax(&packed_out, pack(in[i], i)).
// Memory optimization: coalesced reads; N serialized 64-bit atomics.
// Use when: never for big N. It is here to show that ONE 64-bit atomic is a
//   complete, tie-broken, deterministic argmax.
//
// Advantages:
//   - 1 kernel, exact, deterministic (tie-break is inside the key).
// Disadvantages:
//   - N atomics on one address; 64-bit atomics are slower than 32-bit.

__global__ void argmax_atomic_naive(const float* __restrict__ in, u64* __restrict__ out, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicMax(out, pack(in[i], i));
}


// ============================================================
// 2. SHARED-MEMORY TREE OF PAIRS (multi-pass)
// ============================================================
// What:   Sum strategy 5 with pairs: two shared arrays sv[] and si[], first
//   combine during the load, sequential-addressing tree. Pass 1 reads values
//   and uses the element position as the index (idx_in == nullptr); later
//   passes read (value, index) partials.
// Memory optimization: conflict-free shared tree; but TWICE the shared traffic
//   of Max (value + index at every step) and partials are 8 bytes each.
// Use when: learning; the shape of any "reduce a struct" in shared memory.
//
// Advantages:
//   - Exact; deterministic; works for any struct you can split into arrays.
// Disadvantages:
//   - 3 launches; one barrier per level; 2x shared-memory traffic.

__global__ void __launch_bounds__(BLOCK)
argmax_tree(const float* __restrict__ val_in, const int* __restrict__ idx_in,
            float* __restrict__ val_out, int* __restrict__ idx_out, int n)
{
    __shared__ float sv[BLOCK];
    __shared__ int   si[BLOCK];
    const int tid = threadIdx.x;
    const int i   = blockIdx.x * (2 * BLOCK) + tid;

    float v = -INFINITY; int ix = INT_MAX;
    if (i < n)         argmax_combine(v, ix, val_in[i],         idx_in ? idx_in[i]         : i);
    if (i + BLOCK < n) argmax_combine(v, ix, val_in[i + BLOCK], idx_in ? idx_in[i + BLOCK] : i + BLOCK);
    sv[tid] = v; si[tid] = ix;
    __syncthreads();

    for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float a = sv[tid]; int ai = si[tid];
            argmax_combine(a, ai, sv[tid + stride], si[tid + stride]);
            sv[tid] = a; si[tid] = ai;
        }
        __syncthreads();
    }
    if (tid == 0) { val_out[blockIdx.x] = sv[0]; idx_out[blockIdx.x] = si[0]; }
}


// ============================================================
// 3. WARP SHUFFLE OF PAIRS + GRID-STRIDE (2 kernels) — THE DEFAULT
// ============================================================
// What:   occupancy-sized grid; each thread keeps its best (v, i) over hundreds
//   of elements in two registers; block_argmax per block -> G partial pairs;
//   the same kernel with ONE block finishes (idx_in = the partial indices).
// Memory optimization: pure coalesced read stream; 2 shuffles per tree step.
// Use when: the default full-array argmax.
// Why: same as Sum and Max: sequential in registers, tree only at the end.
//   Inside one thread the indices grow, so '>' alone keeps the first; the
//   tie-break matters when partial results from different threads meet.
//
// Advantages:
//   - Near bandwidth limit; exact; deterministic; no atomics.
// Disadvantages:
//   - Two launches; NaN ignored.

__global__ void __launch_bounds__(BLOCK)
argmax_grid_stride(const float* __restrict__ val_in, const int* __restrict__ idx_in,
                   float* __restrict__ val_out, int* __restrict__ idx_out, int n)
{
    const int stride = BLOCK * gridDim.x;
    float v = -INFINITY; int ix = INT_MAX;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride)
        argmax_combine(v, ix, val_in[i], idx_in ? idx_in[i] : i);

    block_argmax(v, ix);
    if (threadIdx.x == 0) { val_out[blockIdx.x] = v; idx_out[blockIdx.x] = ix; }
}


// ============================================================
// 4. float4 + GRID-STRIDE (2 kernels)
// ============================================================
// What:   like 3, with 16-byte loads; the 4 lanes of a float4 have indices
//   4v .. 4v+3 and are compared in index order; scalar tail for N % 4.
// Memory optimization: 4x fewer load instructions; more bytes in flight.
// Use when: 16-byte-aligned FP32 input on big GPUs.
//
// Advantages:
//   - Fewer instructions; exact; deterministic.
// Disadvantages:
//   - Alignment + tail; the compare chain is serial (argmax has more ALU
//     work than max, but still far below the memory time).

__global__ void __launch_bounds__(BLOCK)
argmax_float4(const float* __restrict__ in, float* __restrict__ val_out, int* __restrict__ idx_out, int n)
{
    const float4* in4    = reinterpret_cast<const float4*>(in);
    const int     count  = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    float v = -INFINITY; int ix = INT_MAX;
    for (int q = tid; q < count; q += stride) {
        const float4 x = in4[q];
        const int    b = 4 * q;
        argmax_combine(v, ix, x.x, b);
        argmax_combine(v, ix, x.y, b + 1);
        argmax_combine(v, ix, x.z, b + 2);
        argmax_combine(v, ix, x.w, b + 3);
    }
    const int t = count * 4 + tid;
    if (t < n) argmax_combine(v, ix, in[t], t);

    block_argmax(v, ix);
    if (threadIdx.x == 0) { val_out[blockIdx.x] = v; idx_out[blockIdx.x] = ix; }
}


// ============================================================
// 5. SINGLE PASS: PAIRS IN REGISTERS, ONE PACKED atomicMax PER BLOCK
// ============================================================
// What:   the float4 kernel of 4; at the end thread 0 packs its (v, i) and does
//   ONE atomicMax(u64). One kernel; *out = 0 first (memset).
// Memory optimization: G atomics instead of N; no partial arrays.
// Use when: one launch is wanted (fused kernels, many small argmaxes).
// Why deterministic: the tie-break lives inside the key, and integer max does
//   not care about order. Same pair on every run.
//
// Advantages:
//   - One kernel, exact, deterministic, identity = memset(0).
// Disadvantages:
//   - 64-bit atomics need sm_35+; result must be unpacked.

__global__ void __launch_bounds__(BLOCK)
argmax_atomic_block(const float* __restrict__ in, u64* __restrict__ out, int n)
{
    const float4* in4    = reinterpret_cast<const float4*>(in);
    const int     count  = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    float v = -INFINITY; int ix = INT_MAX;
    for (int q = tid; q < count; q += stride) {
        const float4 x = in4[q];
        const int    b = 4 * q;
        argmax_combine(v, ix, x.x, b);
        argmax_combine(v, ix, x.y, b + 1);
        argmax_combine(v, ix, x.z, b + 2);
        argmax_combine(v, ix, x.w, b + 3);
    }
    const int t = count * 4 + tid;
    if (t < n) argmax_combine(v, ix, in[t], t);

    block_argmax(v, ix);
    if (threadIdx.x == 0 && ix != INT_MAX) atomicMax(out, pack(v, ix));
}


// ============================================================
// 6. SINGLE PASS: PACK EARLY (the 64-bit key everywhere)
// ============================================================
// What:   each element is packed on load; the thread, warp and block all reduce
//   ONE u64 with a plain integer max; one atomicMax per block.
// Memory optimization: same reads; the tree moves ONE 64-bit register per step
//   instead of two 32-bit ones, and the compare is a single integer compare.
// Use when: the operator can be encoded as an integer order (argmax, argmin,
//   max with a payload, "latest timestamp wins"...). It is a general trick.
// Why: turns a struct reduction back into a scalar reduction.
//
// Advantages:
//   - Simplest combine (no branches); one atomic; deterministic.
// Disadvantages:
//   - Extra ALU to pack every element (free when memory-bound);
//     NaN WINS (+NaN key is the biggest) — PyTorch semantics, for free.

__global__ void __launch_bounds__(BLOCK)
argmax_pack_early(const float* __restrict__ in, u64* __restrict__ out, int n)
{
    const float4* in4    = reinterpret_cast<const float4*>(in);
    const int     count  = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    u64 p = 0ull;                                            // identity
    for (int q = tid; q < count; q += stride) {
        const float4 x = in4[q];
        const int    b = 4 * q;
        p = max_u64(p, max_u64(max_u64(pack(x.x, b),     pack(x.y, b + 1)),
                               max_u64(pack(x.z, b + 2), pack(x.w, b + 3))));
    }
    const int t = count * 4 + tid;
    if (t < n) p = max_u64(p, pack(in[t], t));

    p = block_max_u64(p);
    if (threadIdx.x == 0) atomicMax(out, p);
}


// ============================================================
// 7. ROW-WISE ARGMAX (one answer per row)
// ============================================================
// What:   matrix [rows x cols], row-major; out[r] = argmax of row r.
//   (a) ONE WARP PER ROW: 8 rows per block; lane k reads cols k, k+32, ...
//       then warp_argmax. No shared memory, no __syncthreads.
//   (b) ONE BLOCK PER ROW: 256 threads stride over the row, then block_argmax.
// Memory optimization: both read every row with coalesced 128-byte warp
//   accesses; each row is read once; output is 4 bytes per row.
// Use when:
//   (a) short rows (up to a few thousand columns): classification logits,
//       attention rows. Many rows -> plenty of warps to fill the GPU.
//   (b) long rows (an LLM vocabulary: 32k-256k columns) or few rows: one warp
//       would loop too long and few warps would not fill the GPU.
// Why: the work per answer decides the team size. Same decision will come
//   back in Softmax and LayerNorm.
//
// Advantages:
//   (a) no barriers, cheap; (b) many loads in flight for one long row.
// Disadvantages:
//   (a) slow for very long rows; (b) wastes threads on short rows and pays a
//       __syncthreads per row.

__global__ void __launch_bounds__(BLOCK)
argmax_rows_warp(const float* __restrict__ m, int* __restrict__ out, int rows, int cols)
{
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5);
    if (row >= rows) return;                                 // whole warp leaves together

    const float* r = m + static_cast<size_t>(row) * cols;
    float v = -INFINITY; int ix = INT_MAX;
    for (int c = lane; c < cols; c += 32)
        argmax_combine(v, ix, r[c], c);
    warp_argmax(v, ix);
    if (lane == 0) out[row] = ix;
}

__global__ void __launch_bounds__(BLOCK)
argmax_rows_block(const float* __restrict__ m, int* __restrict__ out, int rows, int cols)
{
    const float* r = m + static_cast<size_t>(blockIdx.x) * cols;
    float v = -INFINITY; int ix = INT_MAX;
    for (int c = threadIdx.x; c < cols; c += BLOCK)
        argmax_combine(v, ix, r[c], c);
    block_argmax(v, ix);
    if (threadIdx.x == 0) out[blockIdx.x] = ix;
    (void)rows;
}


// ============================================================
// 8. CUB  cub::DeviceReduce::ArgMax
// ============================================================
// What:   library argmax; output is a KeyValuePair {key = index, value = max}.
// Use when: real code for a whole array. Inside your own kernels (e.g. fused
//   with sampling or row-wise) use cub::WarpReduce / cub::BlockReduce with
//   your combine rule.
// Note: newer CCCL versions also offer an overload with separate value and
//   index outputs; the KeyValuePair form is used here for compatibility.


// ============================================================
// 9. FP16 INPUT (half2)
// ============================================================
// What:   input stored as FP16; each thread loads half2 (indices 2q, 2q+1),
//   converts to float (exact) and uses the same combine rule.
// Memory optimization: HALF THE BYTES -> ~2x faster.
// Use when: logits are FP16/BF16 (inference). argmax of FP16 logits is the
//   greedy-decoding step of every LLM server.
// Why exact: argmax SELECTS; no accumulator. But FP16 creates MORE TIES
//   (only 11 bits of precision), so the tie-break rule matters even more.
//
// Advantages:
//   - 2x fewer bytes; exact; deterministic.
// Disadvantages:
//   - Odd-N tail; more ties (the "first index" rule is not optional).

__global__ void __launch_bounds__(BLOCK)
argmax_half2(const __half* __restrict__ in, float* __restrict__ val_out, int* __restrict__ idx_out, int n)
{
    const __half2* in2    = reinterpret_cast<const __half2*>(in);
    const int      pairs  = n / 2;
    const int      tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int      stride = BLOCK * gridDim.x;

    float v = -INFINITY; int ix = INT_MAX;
    for (int q = tid; q < pairs; q += stride) {
        const float2 f = __half22float2(in2[q]);
        argmax_combine(v, ix, f.x, 2 * q);
        argmax_combine(v, ix, f.y, 2 * q + 1);
    }
    if (tid == 0 && (n & 1)) argmax_combine(v, ix, __half2float(in[n - 1]), n - 1);

    block_argmax(v, ix);
    if (threadIdx.x == 0) { val_out[blockIdx.x] = v; idx_out[blockIdx.x] = ix; }
}


// ============================================================
// HOST HELPERS
// ============================================================

// All values in [-1000, -1); the max value 5.0 is planted at THREE indices:
// 1000, N/2 and N-1 (the scalar tail). The correct answer is (5.0, 1000).
static void initialize_data(std::vector<float>& x)
{
    uint32_t state = 12345u;
    for (float& v : x) {
        state = state * 1664525u + 1013904223u;
        v = -1.0f - 999.0f * ((state >> 8) * (1.0f / 16777216.0f));
    }
    const size_t n = x.size();
    x[1000] = 5.0f;  x[n / 2] = 5.0f;  x[n - 1] = 5.0f;
}

static std::pair<float, int> cpu_argmax(const float* x, int n)
{
    float v = -INFINITY; int ix = INT_MAX;
    for (int i = 0; i < n; ++i)
        if (x[i] > v) { v = x[i]; ix = i; }                // strict '>' keeps the first
    return {v, ix};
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

static void fill_poison(void* p, size_t bytes) { CUDA_CHECK(cudaMemset(p, 0xFF, bytes)); }

struct Result {
    std::string name;
    float       ms;
    double      bytes;
    bool        exact;
    bool        deterministic;
    std::string nan_behaviour;
    bool        ok;
};

typedef std::pair<float, int> VI;

struct Variant {
    const char* name;
    bool        needs_align16;
    int         iterations;
    std::function<void()> run;
    std::function<VI()>   read;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int N          = (1 << 24) + 3;
    const int ROWS       = 4096, COLS = 4096;          // row-wise test reuses the same data
    const int ITERATIONS = 100;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    const int G_GS   = occupancy_grid(argmax_grid_stride,  numSMs);
    const int G_F4   = occupancy_grid(argmax_float4,       numSMs);
    const int G_AB   = occupancy_grid(argmax_atomic_block, numSMs);
    const int G_PE   = occupancy_grid(argmax_pack_early,   numSMs);
    const int G_HALF = occupancy_grid(argmax_half2,        numSMs);

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d floats; max 5.0 planted at indices 1000, N/2, N-1 -> expected index 1000\n\n", N);

    // ---------------- Data ----------------
    std::vector<float> h_in(N);
    initialize_data(h_in);
    const VI ref = cpu_argmax(h_in.data(), N);

    std::vector<float> h_nan = h_in;
    h_nan[N / 4] = std::nanf("");                      // NaN probe: does it win or is it ignored?

    const int maxPartials = std::max({(N + 2 * BLOCK - 1) / (2 * BLOCK), G_GS, G_F4, G_HALF});

    float *d_in = nullptr, *d_nan = nullptr, *d_copy = nullptr;
    float *d_vA = nullptr, *d_vB = nullptr, *d_vout = nullptr;
    int   *d_iA = nullptr, *d_iB = nullptr, *d_iout = nullptr, *d_rows = nullptr;
    u64   *d_packed = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in,   N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nan,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_copy, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vA, maxPartials * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vB, maxPartials * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iA, maxPartials * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_iB, maxPartials * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_vout, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iout, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_packed, sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&d_rows, ROWS * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in,  h_in.data(),  N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nan, h_nan.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    const bool aligned = is_aligned16(d_in) && is_aligned16(d_nan);

    typedef cub::KeyValuePair<int, float> KV;
    KV* d_kv = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kv, sizeof(KV)));
    void*  d_cub_temp = nullptr;
    size_t cub_bytes  = 0;
    CUDA_CHECK(cub::DeviceReduce::ArgMax(d_cub_temp, cub_bytes, d_in, d_kv, N));
    CUDA_CHECK(cudaMalloc(&d_cub_temp, cub_bytes));

    const float* src = d_in;
    const float* res_v = nullptr;
    const int*   res_i = nullptr;

    auto read_pair = [&]() -> VI {
        VI r;
        CUDA_CHECK(cudaMemcpy(&r.first,  res_v, sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&r.second, res_i, sizeof(int),   cudaMemcpyDeviceToHost));
        return r;
    };
    auto read_packed = [&]() -> VI {
        u64 p = 0;
        CUDA_CHECK(cudaMemcpy(&p, d_packed, sizeof(u64), cudaMemcpyDeviceToHost));
        return unpack_host(p);
    };

    // Multi-pass driver for the tree (pass 1: values only; later: pairs).
    auto run_tree = [&]() {
        const float* sv = src; const int* si = nullptr;
        float* vb[2] = {d_vA, d_vB}; int* ib[2] = {d_iA, d_iB};
        int n = N, w = 0;
        do {
            const int blocks = (n + 2 * BLOCK - 1) / (2 * BLOCK);
            argmax_tree<<<blocks, BLOCK>>>(sv, si, vb[w], ib[w], n);
            sv = vb[w]; si = ib[w]; w ^= 1; n = blocks;
        } while (n > 1);
        res_v = sv; res_i = si;
    };

    std::vector<Variant> variants = {
        {"1. Naive packed atomicMax / element", false, 3,
            [&]() { CUDA_CHECK(cudaMemsetAsync(d_packed, 0, sizeof(u64)));
                    argmax_atomic_naive<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(src, d_packed, N); },
            read_packed},
        {"2. Shared tree of pairs, multi-pass", false, ITERATIONS, run_tree, read_pair},
        {"3. Shuffle pairs + grid-stride", false, ITERATIONS,
            [&]() { argmax_grid_stride<<<G_GS, BLOCK>>>(src, nullptr, d_vA, d_iA, N);
                    argmax_grid_stride<<<1, BLOCK>>>(d_vA, d_iA, d_vout, d_iout, G_GS);
                    res_v = d_vout; res_i = d_iout; },
            read_pair},
        {"4. float4 + grid-stride", true, ITERATIONS,
            [&]() { argmax_float4<<<G_F4, BLOCK>>>(src, d_vA, d_iA, N);
                    argmax_grid_stride<<<1, BLOCK>>>(d_vA, d_iA, d_vout, d_iout, G_F4);
                    res_v = d_vout; res_i = d_iout; },
            read_pair},
        {"5. Single pass, packed atomic / block", true, ITERATIONS,
            [&]() { CUDA_CHECK(cudaMemsetAsync(d_packed, 0, sizeof(u64)));
                    argmax_atomic_block<<<G_AB, BLOCK>>>(src, d_packed, N); },
            read_packed},
        {"6. Single pass, pack early", true, ITERATIONS,
            [&]() { CUDA_CHECK(cudaMemsetAsync(d_packed, 0, sizeof(u64)));
                    argmax_pack_early<<<G_PE, BLOCK>>>(src, d_packed, N); },
            read_packed},
        {"8. CUB DeviceReduce::ArgMax", false, ITERATIONS,
            [&]() { CUDA_CHECK(cub::DeviceReduce::ArgMax(d_cub_temp, cub_bytes, src, d_kv, N)); },
            [&]() -> VI { KV kv; CUDA_CHECK(cudaMemcpy(&kv, d_kv, sizeof(KV), cudaMemcpyDeviceToHost));
                          return {kv.value, kv.key}; }},
    };

    std::vector<Result> results;
    const double fp32Bytes = 4.0 * N;

    results.push_back({"0. Bandwidth reference (memcpy D2D)",
                       benchmark([&]() { CUDA_CHECK(cudaMemcpyAsync(d_copy, d_in, N * sizeof(float),
                                                                    cudaMemcpyDeviceToDevice)); }, ITERATIONS),
                       8.0 * N, true, true, "-", true});

    // ---------------- Full-array variants ----------------
    for (const Variant& v : variants) {
        if (v.needs_align16 && !aligned) { std::printf("skip %s: not 16-byte aligned\n", v.name); continue; }
        src = d_in;
        fill_poison(d_vA, maxPartials * sizeof(float)); fill_poison(d_iA, maxPartials * sizeof(int));
        fill_poison(d_vB, maxPartials * sizeof(float)); fill_poison(d_iB, maxPartials * sizeof(int));
        fill_poison(d_vout, sizeof(float)); fill_poison(d_iout, sizeof(int));
        v.run();
        CUDA_KERNEL_CHECK();
        const VI first = v.read();

        bool same = true;
        for (int r = 0; r < 5; ++r) { v.run(); same = same && (v.read() == first); }

        const bool  exact = (first.second == ref.second) && (first.first == ref.first);
        const float ms    = benchmark(v.run, v.iterations);

        src = d_nan;                                       // NaN probe
        v.run();
        CUDA_KERNEL_CHECK();
        const VI with_nan = v.read();
        src = d_in;
        const std::string nan_b = (with_nan.second == N / 4) ? "NaN wins (torch)" :
                                  (with_nan.second == ref.second) ? "ignored" : "other";
        results.push_back({v.name, ms, fp32Bytes, exact, same, nan_b, exact});
    }

    // ---------------- 7. Row-wise argmax ----------------
    {
        std::vector<int> ref_rows(ROWS), got(ROWS);
        for (int r = 0; r < ROWS; ++r) ref_rows[r] = cpu_argmax(h_in.data() + (size_t)r * COLS, COLS).second;

        auto check_rows = [&]() {
            CUDA_CHECK(cudaMemcpy(got.data(), d_rows, ROWS * sizeof(int), cudaMemcpyDeviceToHost));
            return got == ref_rows;
        };
        const double rowBytes = 4.0 * ROWS * COLS;

        auto run_w = [&]() { argmax_rows_warp<<<(ROWS + BLOCK / 32 - 1) / (BLOCK / 32), BLOCK>>>(d_in, d_rows, ROWS, COLS); };
        fill_poison(d_rows, ROWS * sizeof(int));
        run_w(); CUDA_KERNEL_CHECK();
        const bool okW = check_rows();
        results.push_back({"7a. Rows: one warp per row", benchmark(run_w, ITERATIONS), rowBytes, okW, true, "-", okW});

        auto run_b = [&]() { argmax_rows_block<<<ROWS, BLOCK>>>(d_in, d_rows, ROWS, COLS); };
        fill_poison(d_rows, ROWS * sizeof(int));
        run_b(); CUDA_KERNEL_CHECK();
        const bool okB = check_rows();
        results.push_back({"7b. Rows: one block per row", benchmark(run_b, ITERATIONS), rowBytes, okB, true, "-", okB});
    }

    // ---------------- 9. FP16 input ----------------
    {
        std::vector<__half> h_half(N);
        std::vector<float>  h_back(N);
        for (int i = 0; i < N; ++i) { h_half[i] = __float2half(h_in[i]); h_back[i] = __half2float(h_half[i]); }
        const VI ref_h = cpu_argmax(h_back.data(), N);
        __half* d_half = nullptr;
        CUDA_CHECK(cudaMalloc(&d_half, N * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(d_half, h_half.data(), N * sizeof(__half), cudaMemcpyHostToDevice));

        auto run = [&]() {
            argmax_half2<<<G_HALF, BLOCK>>>(d_half, d_vA, d_iA, N);
            argmax_grid_stride<<<1, BLOCK>>>(d_vA, d_iA, d_vout, d_iout, G_HALF);
        };
        res_v = d_vout; res_i = d_iout;
        fill_poison(d_vout, sizeof(float)); fill_poison(d_iout, sizeof(int));
        run(); CUDA_KERNEL_CHECK();
        const VI first = read_pair();
        bool same = true;
        for (int r = 0; r < 5; ++r) { run(); same = same && (read_pair() == first); }
        const bool exact = (first == ref_h);
        results.push_back({"9. FP16 input (half2)", benchmark(run, ITERATIONS), 2.0 * N, exact, same, "-", exact});
        CUDA_CHECK(cudaFree(d_half));
    }

    // ---------------- Results table ----------------
    float naive_ms = 0.0f;
    for (const Result& r : results) if (r.name.rfind("1. ", 0) == 0) naive_ms = r.ms;

    std::printf("%-40s %9s %8s %7s %9s %6s %5s  %-17s %s\n",
                "Strategy", "ms", "GB/s", "%peak", "vs naive", "exact", "same", "NaN in input", "check");
    std::printf("%s\n", std::string(114, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        const double pct = peakGBs > 0.0 ? 100.0 * gbs / peakGBs : 0.0;
        std::printf("%-40s %9.4f %8.1f %6.1f%% %8.1fx %6s %5s  %-17s %s\n",
                    r.name.c_str(), r.ms, gbs, pct, naive_ms > 0.0f ? naive_ms / r.ms : 0.0,
                    r.exact ? "yes" : "NO", r.deterministic ? "yes" : "NO",
                    r.nan_behaviour.c_str(), r.ok ? "OK" : "FAIL");
        all_ok = all_ok && r.ok;
    }
    std::printf("\nCPU reference: value = %.1f at index %d\n", ref.first, ref.second);
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_cub_temp)); CUDA_CHECK(cudaFree(d_kv));
    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_nan)); CUDA_CHECK(cudaFree(d_copy));
    CUDA_CHECK(cudaFree(d_vA)); CUDA_CHECK(cudaFree(d_vB)); CUDA_CHECK(cudaFree(d_iA)); CUDA_CHECK(cudaFree(d_iB));
    CUDA_CHECK(cudaFree(d_vout)); CUDA_CHECK(cudaFree(d_iout)); CUDA_CHECK(cudaFree(d_packed));
    CUDA_CHECK(cudaFree(d_rows));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — ARGMAX
// ============================================================================
//
//  #  | Strategy                  | Key idea                               | Memory optimization             | Launches | Determ. | NaN      | Use when
//  ---+---------------------------+----------------------------------------+---------------------------------+----------+---------+----------+---------------------------
//  0  | memcpy reference          | —                                      | GB/s ceiling                    | 1        | —       | —        | always, as the bar
//  1  | packed atomicMax/element  | (key<<32 | ~index) = argmax in 1 atomic| coalesced, N serial 64b atomics | 1        | yes     | wins     | never (shows the packing)
//  2  | shared tree of pairs      | two shared arrays, tie-break rule      | conflict-free, 2x shared traffic| 3        | yes     | ignored  | learning; struct reductions
//  3  | shuffle pairs + grid-str. | 2 shuffles per step, registers         | pure read stream                | 2        | yes     | ignored  | DEFAULT
//  4  | float4 + grid-stride      | 16-byte loads, ordered compares        | more bytes in flight            | 2        | yes     | ignored  | aligned FP32, big GPUs
//  5  | packed atomic per block   | pairs in regs, 1 u64 atomic per block  | no partials, no 2nd launch      | 1        | YES     | ignored  | DEFAULT single launch
//  6  | pack early                | reduce one u64 with integer max        | 1 shuffle per step, no branches | 1        | YES     | wins     | int-encodable orders
//  7a | rows: warp per row        | 32 lanes per answer, no barriers       | coalesced rows, read once       | 1        | yes     | —        | short rows, many rows
//  7b | rows: block per row       | 256 threads per answer                 | many loads in flight per row    | 1        | yes     | —        | long rows (vocab), few rows
//  8  | CUB ArgMax                | library                                | all of the above                | 2        | yes     | see table| real code, whole array
//  9  | FP16 input                | exact compare, more ties               | 2 bytes per element             | 2        | yes     | —        | FP16 logits (greedy decode)
//
//  THE LESSONS (what ArgMax adds):
//    1. You can reduce a STRUCT: carry (value, index) through every step.
//    2. A TIE-BREAK RULE makes the operator commutative -> deterministic
//       results with any order, atomics included. Write it down explicitly.
//    3. PACKING into one 64-bit integer turns a struct reduction into a scalar
//       one: one atomic, one shuffle, one compare. Order of fields = priority.
//    4. NaN semantics differ between versions: decide which one you want.
//    5. Row-wise: team size per answer = warp for short rows, block for long rows.
// ============================================================================
