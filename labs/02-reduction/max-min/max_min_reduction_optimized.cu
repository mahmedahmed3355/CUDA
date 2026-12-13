// ============================================================================
//  MAX / MIN REDUCTION — OPTIMIZATION STRATEGIES (Reduction pattern)
// ============================================================================
//  out = max(in[0], in[1], ..., in[N-1])        (min is the mirror image)
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo max_min_reduction_optimized.cu -o maxmin
//  Run:     ./maxmin
//
//  Same skeleton as SUM (read with a grid-stride stream, combine with a tree),
//  so the fast strategies are the Sum ones with "+" replaced by fmaxf.
//  What is DIFFERENT, and why this file exists:
//
//    1. THE IDENTITY. Sum starts from 0. Max must start from -INFINITY.
//       Two classic bugs:
//         - starting from 0       -> wrong when every value is negative;
//         - starting from FLT_MIN -> FLT_MIN is the smallest POSITIVE float
//                                    (1.17e-38), not the most negative one.
//       The test data here is ALL NEGATIVE on purpose, to catch both.
//
//    2. MAX IS EXACT. max(a, b) never rounds, and it is truly associative and
//       commutative. So EVERY strategy returns the SAME BITS, in ANY order,
//       even with atomics. Validation is exact (==), and atomics are
//       deterministic here — unlike Sum.
//
//    3. NO atomicMax FOR FLOAT. CUDA has atomicMax for int / unsigned only.
//       Two ways around it:
//         a) ORDERED-INT KEY: map the float to an unsigned int whose integer
//            order equals the float order, then use atomicMax(unsigned).
//         b) atomicCAS LOOP: the generic way for ANY operator.
//
//    4. NaN. fmaxf(NaN, x) returns x (NaN is IGNORED). PyTorch's max returns
//       NaN if any input is NaN (NaN PROPAGATES). Different strategies here
//       behave differently; the table shows it. Pick the semantics you need.
//
//    5. PRECISION DOES NOT MATTER FOR THE RESULT. Max picks an input value,
//       it does not create a new one. So FP16 data can be compared directly
//       in FP16 (no FP32 accumulator needed, unlike Sum).
//
//  Strategy list:
//     0. Bandwidth reference (cudaMemcpy D2D)
//     1. Naive: atomicMax per element (ordered-int key)    -> what NOT to do
//     2. Shared-memory tree (sequential + first op on load), multi-pass
//     3. Warp shuffle + grid-stride, 2 kernels              -> the default
//     4. float4 + grid-stride, 2 kernels
//     5. Single pass: per-block atomicMax on ordered key    -> 1 kernel, DETERMINISTIC
//     6. Single pass: per-block atomicCAS loop              -> generic atomic for any op
//     7. Fused MIN + MAX in one pass                        -> 2 results, 1 read
//     8. NaN-propagating max                                -> PyTorch semantics
//     9. CUB  cub::DeviceReduce::Max                        -> library reference
//    10. FP16 input, compared in FP16 (__hmax2)             -> half the bytes, exact
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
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

constexpr int BLOCK = 256;                     // every block has exactly BLOCK threads
constexpr unsigned FULL_MASK = 0xffffffffu;

// NOTE on indices: int indices, valid for N well below 2^31.


// ============================================================
// THE ORDERED-INT KEY (for atomicMax on floats)
// ============================================================
// IEEE floats are sign + magnitude. As raw unsigned bits:
//   - positive floats: bigger float  -> bigger bits    (good)
//   - negative floats: bigger float  -> SMALLER bits   (reversed), and all
//     negatives have the top bit set, so they look BIGGER than positives.
// The fix:
//   positive (top bit 0): set the top bit       -> above all negatives
//   negative (top bit 1): flip ALL the bits     -> top bit 0, order reversed back
// Now  a < b  as floats  <=>  key(a) < key(b)  as unsigned.  So:
//   atomicMax(&key_out, key(x))  is a correct float max.
// Bonus: key 0 is below every real float, so cudaMemset(0) is the identity.
//   (-0.0 < +0.0 in key order; +NaN sorts above +inf, -NaN below -inf.)

__device__ __forceinline__ unsigned float_to_key(float f)
{
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static float key_to_float_host(unsigned k)
{
    const unsigned u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}


// ============================================================
// SHARED HELPERS: warp / block max and min with shuffles
// ============================================================
// Same structure as block_reduce_sum in the Sum file; only the operator and
// the identity change. Results are valid in thread 0.

__device__ __forceinline__ float warp_reduce_max(float v)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_down_sync(FULL_MASK, v, offset));
    return v;
}

__device__ __forceinline__ float warp_reduce_min(float v)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fminf(v, __shfl_down_sync(FULL_MASK, v, offset));
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v)
{
    __shared__ float warp_vals[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) warp_vals[warp] = v;
    __syncthreads();
    v = (threadIdx.x < BLOCK / 32) ? warp_vals[lane] : -INFINITY;   // identity, not 0
    if (warp == 0) v = warp_reduce_max(v);
    return v;
}

__device__ __forceinline__ float block_reduce_min(float v)
{
    __shared__ float warp_vals[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_reduce_min(v);
    if (lane == 0) warp_vals[warp] = v;
    __syncthreads();
    v = (threadIdx.x < BLOCK / 32) ? warp_vals[lane] : INFINITY;
    if (warp == 0) v = warp_reduce_min(v);
    return v;
}


// ============================================================
// 0. BANDWIDTH REFERENCE (cudaMemcpy device -> device)
// ============================================================
// What:   a plain copy (reads 4N, writes 4N). A max only READS 4N bytes.
// Use when: always, as the GB/s ceiling.


// ============================================================
// 1. NAIVE: atomicMax PER ELEMENT (ordered-int key)
// ============================================================
// What:   every thread does atomicMax(&key_out, key(in[i])).
// Memory optimization: coalesced reads; N atomics on ONE address.
// Use when: never for big N.
// Why it is here: shows the ordered-key trick in its simplest form, and that
//   it is correct and deterministic — just serialized and slow.
//   (It is a bit less terrible than Sum's naive version: an atomicMax that
//   does not change the value still has to be processed, but there is no
//   rounding error at all.)
//
// Advantages:
//   - 1 kernel, exact, deterministic, identity = memset(0).
// Disadvantages:
//   - N serialized atomics on one address.

__global__ void max_atomic_naive(const float* __restrict__ in, unsigned* __restrict__ key_out, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicMax(key_out, float_to_key(in[i]));
}


// ============================================================
// 2. SHARED-MEMORY TREE (sequential addressing + first max on load)
// ============================================================
// What:   Sum strategy 5 with "+" -> fmaxf and 0 -> -INFINITY. Each block
//   covers 2*BLOCK elements; multi-pass until one value is left.
// Memory optimization: conflict-free, divergence-free shared-memory tree.
// Use when: learning; or the operator has no shuffle-friendly form.
// Why: proves that the whole Sum ladder transfers to any associative op.
//   Out-of-range threads load -INFINITY (the identity), never 0.
//
// Advantages:
//   - Exact; deterministic; familiar code.
// Disadvantages:
//   - 3 launches for N = 16M, one __syncthreads per tree level.

__global__ void __launch_bounds__(BLOCK)
max_tree(const float* __restrict__ in, float* __restrict__ out, int n)
{
    __shared__ float s[BLOCK];
    const int tid = threadIdx.x;
    const int i   = blockIdx.x * (2 * BLOCK) + tid;

    float v = (i < n) ? in[i] : -INFINITY;
    if (i + BLOCK < n) v = fmaxf(v, in[i + BLOCK]);
    s[tid] = v;
    __syncthreads();

    for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            s[tid] = fmaxf(s[tid], s[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}


// ============================================================
// 3. WARP SHUFFLE + GRID-STRIDE (2 kernels) — THE DEFAULT
// ============================================================
// What:   occupancy-sized grid; each thread keeps a running max of hundreds of
//   elements in one register; one block_reduce_max per block -> G partials;
//   a second launch with ONE block finishes.
// Memory optimization: a pure coalesced read stream; G trees instead of N/512.
// Use when: the default full-array max/min.
// Why: same reason as Sum: sequential work in registers is free, the tree is
//   only for the last levels.
//
// Advantages:
//   - Near bandwidth limit; exact; deterministic; same kernel for both passes.
// Disadvantages:
//   - Two launches; fmaxf ignores NaN (see strategy 8).

__global__ void __launch_bounds__(BLOCK)
max_grid_stride(const float* __restrict__ in, float* __restrict__ out, int n)
{
    const int stride = BLOCK * gridDim.x;
    float m = -INFINITY;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride)
        m = fmaxf(m, in[i]);

    m = block_reduce_max(m);
    if (threadIdx.x == 0) out[blockIdx.x] = m;
}


// ============================================================
// 4. float4 + GRID-STRIDE (2 kernels)
// ============================================================
// What:   like 3, with 16-byte loads and a scalar tail (0..3 elements).
//   Two running maxima (m0, m1) shorten the dependency chain.
// Memory optimization: 4x fewer load instructions, more bytes in flight.
// Use when: 16-byte-aligned FP32 input; big GPUs where 3 is not yet at the limit.
//
// Advantages:
//   - Fewer instructions; exact; deterministic.
// Disadvantages:
//   - Alignment check + tail; often equal to 3 on small GPUs.

__global__ void __launch_bounds__(BLOCK)
max_float4(const float* __restrict__ in, float* __restrict__ out, int n)
{
    const float4* in4    = reinterpret_cast<const float4*>(in);
    const int     count  = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    float m0 = -INFINITY, m1 = -INFINITY;
    for (int v = tid; v < count; v += stride) {
        const float4 x = in4[v];
        m0 = fmaxf(m0, fmaxf(x.x, x.y));
        m1 = fmaxf(m1, fmaxf(x.z, x.w));
    }
    const int t = count * 4 + tid;                       // scalar tail
    if (t < n) m0 = fmaxf(m0, in[t]);

    const float m = block_reduce_max(fmaxf(m0, m1));
    if (threadIdx.x == 0) out[blockIdx.x] = m;
}


// ============================================================
// 5. SINGLE PASS: PER-BLOCK atomicMax ON THE ORDERED KEY
// ============================================================
// What:   the float4 kernel of 4, but each block does ONE atomicMax(key) at the
//   end. One kernel. key_out must be 0 before the launch (memset).
// Memory optimization: G atomics instead of N; no partials, no second launch.
// Use when: the default single-launch max. Inside fused kernels too.
// Why it is DETERMINISTIC here (and was not for Sum): max does not round and
//   does not care about order, so the random order of the blocks cannot
//   change the result. Same bits every run.
//
// Advantages:
//   - One kernel, exact, deterministic, identity = memset(0).
// Disadvantages:
//   - The result is a key: convert back on the host (or in the consumer).
//   - NaN: the key itself would keep a NaN (a +NaN key is the biggest key),
//     but the in-block fmaxf already dropped it -> NaN ignored. Only strategy 1
//     (raw key per element) propagates NaN.

__global__ void __launch_bounds__(BLOCK)
max_atomic_key(const float* __restrict__ in, unsigned* __restrict__ key_out, int n)
{
    const float4* in4    = reinterpret_cast<const float4*>(in);
    const int     count  = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    float m0 = -INFINITY, m1 = -INFINITY;
    for (int v = tid; v < count; v += stride) {
        const float4 x = in4[v];
        m0 = fmaxf(m0, fmaxf(x.x, x.y));
        m1 = fmaxf(m1, fmaxf(x.z, x.w));
    }
    const int t = count * 4 + tid;
    if (t < n) m0 = fmaxf(m0, in[t]);

    const float m = block_reduce_max(fmaxf(m0, m1));
    if (threadIdx.x == 0) atomicMax(key_out, float_to_key(m));
}


// ============================================================
// 6. SINGLE PASS: PER-BLOCK atomicCAS LOOP (generic atomic)
// ============================================================
// What:   instead of the key trick, a compare-and-swap loop on the float bits:
//     read old; while (val > old) try CAS(old -> val); if someone else changed
//     it first, CAS returns the new old and we check again.
//   *out must be -INFINITY before the launch.
// Memory optimization: same as 5 (G atomics).
// Use when: you need an atomic for an operator CUDA does not have (max of
//   doubles before sm_90, argmax pairs, custom structs, ...). It is the
//   universal pattern: atomicAdd itself was a CAS loop on old GPUs.
// Why compare it with 5: same speed at G atomics; under heavy contention the
//   CAS loop retries, the native atomicMax never does.
//
// Advantages:
//   - Works for any operator and any 32/64-bit type; result stays a float.
// Disadvantages:
//   - Retries under contention; init needs -INFINITY (not a memset value);
//     a NaN 'val' never wins 'val > old', so NaN is ignored.

__device__ __forceinline__ void atomic_max_float_cas(float* addr, float val)
{
    int* a   = reinterpret_cast<int*>(addr);
    int  old = *a;
    while (val > __int_as_float(old)) {
        const int assumed = old;
        old = atomicCAS(a, assumed, __float_as_int(val));
        if (old == assumed) break;                     // our value went in
    }
}

__global__ void __launch_bounds__(BLOCK)
max_atomic_cas(const float* __restrict__ in, float* __restrict__ out, int n)
{
    const float4* in4    = reinterpret_cast<const float4*>(in);
    const int     count  = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    float m0 = -INFINITY, m1 = -INFINITY;
    for (int v = tid; v < count; v += stride) {
        const float4 x = in4[v];
        m0 = fmaxf(m0, fmaxf(x.x, x.y));
        m1 = fmaxf(m1, fmaxf(x.z, x.w));
    }
    const int t = count * 4 + tid;
    if (t < n) m0 = fmaxf(m0, in[t]);

    const float m = block_reduce_max(fmaxf(m0, m1));
    if (threadIdx.x == 0) atomic_max_float_cas(out, m);
}


// ============================================================
// 7. FUSED MIN + MAX IN ONE PASS
// ============================================================
// What:   one read of the data, two running values per thread (min and max),
//   two block reductions, output float2 {min, max}. 2 kernels.
// Memory optimization: FUSION of two reductions: 4N bytes instead of 8N
//   (two separate kernels would read the input twice).
// Use when: you need the RANGE: min-max normalization, asymmetric
//   quantization (scale and zero-point need both), histogram bin limits,
//   image auto-contrast.
// Why: the extra fminf per element is free; the read is the cost.
//
// Advantages:
//   - ~2x faster than min kernel + max kernel.
// Disadvantages:
//   - Two block reductions (two barriers); float2 output.

__global__ void __launch_bounds__(BLOCK)
minmax_fused(const float* __restrict__ in, float2* __restrict__ out, int n)
{
    const float4* in4    = reinterpret_cast<const float4*>(in);
    const int     count  = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    float lo = INFINITY, hi = -INFINITY;
    for (int v = tid; v < count; v += stride) {
        const float4 x = in4[v];
        lo = fminf(lo, fminf(fminf(x.x, x.y), fminf(x.z, x.w)));
        hi = fmaxf(hi, fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w)));
    }
    const int t = count * 4 + tid;
    if (t < n) { lo = fminf(lo, in[t]); hi = fmaxf(hi, in[t]); }

    lo = block_reduce_min(lo);
    hi = block_reduce_max(hi);
    if (threadIdx.x == 0) out[blockIdx.x] = make_float2(lo, hi);
}

// Second pass for the float2 partials (one block).
__global__ void __launch_bounds__(BLOCK)
minmax_finish(const float2* __restrict__ partial, float2* __restrict__ out, int g)
{
    float lo = INFINITY, hi = -INFINITY;
    for (int i = threadIdx.x; i < g; i += BLOCK) {
        lo = fminf(lo, partial[i].x);
        hi = fmaxf(hi, partial[i].y);
    }
    lo = block_reduce_min(lo);
    hi = block_reduce_max(hi);
    if (threadIdx.x == 0) out[0] = make_float2(lo, hi);
}


// ============================================================
// 8. NaN-PROPAGATING MAX (PyTorch semantics)
// ============================================================
// What:   replace fmaxf with max_nan(a, b): if either input is NaN, the result
//   is NaN. Same grid-stride + shuffle structure as 3.
// Memory optimization: same as 3.
// Use when: you must DETECT bad data (a NaN in activations or gradients must
//   not be silently hidden), or match torch.max / numpy.max semantics.
// Why: fmaxf follows IEEE maxNum and quietly drops NaN. That is right for
//   "ignore missing values" and wrong for "tell me something broke".
//
// Advantages:
//   - A single NaN anywhere shows up in the result.
// Disadvantages:
//   - One extra compare per element (free in a memory-bound kernel).

__device__ __forceinline__ float max_nan(float a, float b)
{
    return (isnan(a) || a > b) ? a : b;          // b NaN: a > NaN is false -> returns b
}

__global__ void __launch_bounds__(BLOCK)
max_nan_propagate(const float* __restrict__ in, float* __restrict__ out, int n)
{
    const int stride = BLOCK * gridDim.x;
    float m = -INFINITY;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride)
        m = max_nan(m, in[i]);

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        m = max_nan(m, __shfl_down_sync(FULL_MASK, m, offset));

    __shared__ float warp_vals[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_vals[warp] = m;
    __syncthreads();
    m = (threadIdx.x < BLOCK / 32) ? warp_vals[lane] : -INFINITY;
    if (warp == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            m = max_nan(m, __shfl_down_sync(FULL_MASK, m, offset));
        if (lane == 0) out[blockIdx.x] = m;
    }
}


// ============================================================
// 9. CUB  cub::DeviceReduce::Max
// ============================================================
// What:   the library version. Query temp size, allocate once, call.
// Use when: real code, unless you need to fuse the max with other work
//   (softmax row max, absmax for quantization) — then cub::BlockReduce
//   inside your own kernel.
// Note: its NaN behaviour is whatever its comparison does — check the table.


// ============================================================
// 10. FP16 INPUT, COMPARED IN FP16 (__hmax2)
// ============================================================
// What:   input stored as FP16; each thread loads half2 and keeps a half2
//   running max with __hmax2 (two maxima per instruction). At the end the two
//   halves are converted to float for the block reduction.
// Memory optimization: HALF THE BYTES -> ~2x faster than FP32.
// Use when: data already lives in FP16/BF16 (activations, logits).
// Why no FP32 accumulator (unlike Sum): max SELECTS an existing value; it
//   cannot overflow or lose precision. The answer is exact in FP16.
//
// Advantages:
//   - 2x fewer bytes; 2 compares per instruction; exact.
// Disadvantages:
//   - Odd-N tail; __hmax2 ignores NaN like fmaxf.

__global__ void __launch_bounds__(BLOCK)
max_half2(const __half* __restrict__ in, float* __restrict__ out, int n)
{
    const __half2* in2    = reinterpret_cast<const __half2*>(in);
    const int      pairs  = n / 2;
    const int      tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int      stride = BLOCK * gridDim.x;

    __half2 m2 = __float2half2_rn(-INFINITY);
    for (int v = tid; v < pairs; v += stride)
        m2 = __hmax2(m2, in2[v]);

    float m = fmaxf(__low2float(m2), __high2float(m2));
    if (tid == 0 && (n & 1)) m = fmaxf(m, __half2float(in[n - 1]));   // odd tail

    m = block_reduce_max(m);
    if (threadIdx.x == 0) out[blockIdx.x] = m;
}


// ============================================================
// HOST HELPERS
// ============================================================

// ALL NEGATIVE data in [-1000, -1): catches "identity = 0" and "identity = FLT_MIN".
// The max (-0.5) and the min (-2000) are planted in the scalar tail
// (N % 4 == 3, so the last 3 elements are the tail) to test tail handling.
static void initialize_data(std::vector<float>& x)
{
    uint32_t state = 12345u;
    for (float& v : x) {
        state = state * 1664525u + 1013904223u;
        v = -1.0f - 999.0f * ((state >> 8) * (1.0f / 16777216.0f));
    }
    x[x.size() - 1] = -0.5f;          // the maximum
    x[x.size() - 2] = -2000.0f;       // the minimum
}

static bool is_aligned16(const void* p)
{
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

static uint32_t float_bits(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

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

static void fill_nan(void* p, size_t bytes) { CUDA_CHECK(cudaMemset(p, 0xFF, bytes)); }

typedef void (*TreeKernel)(const float*, float*, int);

static const float* reduce_multipass(TreeKernel kernel, int elemsPerBlock,
                                     const float* in, int n, float* bufA, float* bufB)
{
    const float* src = in;
    float* bufs[2] = {bufA, bufB};
    int w = 0;
    do {
        const int blocks = (n + elemsPerBlock - 1) / elemsPerBlock;
        kernel<<<blocks, BLOCK>>>(src, bufs[w], n);
        src = bufs[w];
        w ^= 1;
        n = blocks;
    } while (n > 1);
    return src;
}

static float read_float(const float* d)
{
    float h = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h, d, sizeof(float), cudaMemcpyDeviceToHost));
    return h;
}

struct Result {
    std::string name;
    float       ms;
    double      bytes;
    bool        exact;          // bit-identical to the CPU max
    bool        deterministic;
    std::string nan_behaviour;  // what it returns when the input contains a NaN
    bool        ok;
};

// run(): launches one full reduction on *src. read(): returns the max on the host.
struct Variant {
    const char* name;
    bool        needs_align16;
    int         iterations;
    std::function<void()>  run;
    std::function<float()> read;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int N          = (1 << 24) + 3;       // N % 4 == 3: the last 3 elements are the tail
    const int ITERATIONS = 100;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    const int G_GS   = occupancy_grid(max_grid_stride,   numSMs);
    const int G_F4   = occupancy_grid(max_float4,        numSMs);
    const int G_KEY  = occupancy_grid(max_atomic_key,    numSMs);
    const int G_CAS  = occupancy_grid(max_atomic_cas,    numSMs);
    const int G_MM   = occupancy_grid(minmax_fused,      numSMs);
    const int G_NAN  = occupancy_grid(max_nan_propagate, numSMs);
    const int G_HALF = occupancy_grid(max_half2,         numSMs);

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d floats (all negative; max and min planted in the tail)\n\n", N);

    // ---------------- Data ----------------
    std::vector<float> h_in(N);
    initialize_data(h_in);
    const float ref_max = *std::max_element(h_in.begin(), h_in.end());
    const float ref_min = *std::min_element(h_in.begin(), h_in.end());

    std::vector<float> h_nan = h_in;                 // same data with one NaN in the middle
    h_nan[N / 2] = std::nanf("");

    const int maxPartials = std::max({(N + 2 * BLOCK - 1) / (2 * BLOCK), G_GS, G_F4, G_MM, G_NAN, G_HALF});

    float *d_in = nullptr, *d_nan = nullptr, *d_copy = nullptr, *d_bufA = nullptr, *d_bufB = nullptr, *d_out = nullptr;
    unsigned* d_key = nullptr;
    float2 *d_mm_part = nullptr, *d_mm_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in,   N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nan,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_copy, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bufA, maxPartials * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bufB, maxPartials * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out,  sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_key,  sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&d_mm_part, maxPartials * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_mm_out,  sizeof(float2)));
    CUDA_CHECK(cudaMemcpy(d_in,  h_in.data(),  N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nan, h_nan.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    const bool aligned = is_aligned16(d_in) && is_aligned16(d_nan);

    void*  d_cub_temp = nullptr;
    size_t cub_bytes  = 0;
    CUDA_CHECK(cub::DeviceReduce::Max(d_cub_temp, cub_bytes, d_in, d_out, N));
    CUDA_CHECK(cudaMalloc(&d_cub_temp, cub_bytes));

    static const float NEG_INF = -INFINITY;
    const float* src = d_in;                         // the variants read from *src
    const float* tree_res = nullptr;

    auto read_key = [&]() {
        unsigned k = 0;
        CUDA_CHECK(cudaMemcpy(&k, d_key, sizeof(unsigned), cudaMemcpyDeviceToHost));
        return key_to_float_host(k);
    };

    std::vector<Variant> variants = {
        {"1. Naive atomicMax per element", false, 5,
            [&]() { CUDA_CHECK(cudaMemsetAsync(d_key, 0, sizeof(unsigned)));
                    max_atomic_naive<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(src, d_key, N); },
            read_key},
        {"2. Shared tree, multi-pass", false, ITERATIONS,
            [&]() { tree_res = reduce_multipass(max_tree, 2 * BLOCK, src, N, d_bufA, d_bufB); },
            [&]() { return read_float(tree_res); }},
        {"3. Shuffle + grid-stride, 2 kernels", false, ITERATIONS,
            [&]() { max_grid_stride<<<G_GS, BLOCK>>>(src, d_bufA, N);
                    max_grid_stride<<<1, BLOCK>>>(d_bufA, d_out, G_GS); },
            [&]() { return read_float(d_out); }},
        {"4. float4 + grid-stride, 2 kernels", true, ITERATIONS,
            [&]() { max_float4<<<G_F4, BLOCK>>>(src, d_bufA, N);
                    max_grid_stride<<<1, BLOCK>>>(d_bufA, d_out, G_F4); },
            [&]() { return read_float(d_out); }},
        {"5. Single pass, atomicMax key", true, ITERATIONS,
            [&]() { CUDA_CHECK(cudaMemsetAsync(d_key, 0, sizeof(unsigned)));
                    max_atomic_key<<<G_KEY, BLOCK>>>(src, d_key, N); },
            read_key},
        {"6. Single pass, atomicCAS loop", true, ITERATIONS,
            [&]() { CUDA_CHECK(cudaMemcpyAsync(d_out, &NEG_INF, sizeof(float), cudaMemcpyHostToDevice));
                    max_atomic_cas<<<G_CAS, BLOCK>>>(src, d_out, N); },
            [&]() { return read_float(d_out); }},
        {"8. NaN-propagating max", false, ITERATIONS,
            [&]() { max_nan_propagate<<<G_NAN, BLOCK>>>(src, d_bufA, N);
                    max_nan_propagate<<<1, BLOCK>>>(d_bufA, d_out, G_NAN); },
            [&]() { return read_float(d_out); }},
        {"9. CUB DeviceReduce::Max", false, ITERATIONS,
            [&]() { CUDA_CHECK(cub::DeviceReduce::Max(d_cub_temp, cub_bytes, src, d_out, N)); },
            [&]() { return read_float(d_out); }},
    };

    std::vector<Result> results;
    const double fp32Bytes = 4.0 * N;

    // ---------------- 0. Bandwidth reference ----------------
    results.push_back({"0. Bandwidth reference (memcpy D2D)",
                       benchmark([&]() { CUDA_CHECK(cudaMemcpyAsync(d_copy, d_in, N * sizeof(float),
                                                                    cudaMemcpyDeviceToDevice)); }, ITERATIONS),
                       8.0 * N, true, true, "-", true});

    // ---------------- FP32 max variants ----------------
    for (const Variant& v : variants) {
        if (v.needs_align16 && !aligned) {
            std::printf("skip %s: input not 16-byte aligned\n", v.name);
            continue;
        }
        src = d_in;
        fill_nan(d_out, sizeof(float));
        fill_nan(d_bufA, maxPartials * sizeof(float));
        fill_nan(d_bufB, maxPartials * sizeof(float));
        v.run();
        CUDA_KERNEL_CHECK();
        const float first = v.read();

        bool same = true;
        for (int r = 0; r < 5; ++r) { v.run(); same = same && (float_bits(v.read()) == float_bits(first)); }

        const bool  exact = (float_bits(first) == float_bits(ref_max));
        const float ms    = benchmark(v.run, v.iterations);

        src = d_nan;                                   // NaN probe
        v.run();
        CUDA_KERNEL_CHECK();
        const float with_nan = v.read();
        src = d_in;

        results.push_back({v.name, ms, fp32Bytes, exact, same,
                           std::isnan(with_nan) ? "NaN (propagates)" : "ignored", exact});
    }

    // ---------------- 7. Fused min + max ----------------
    {
        auto run = [&]() {
            minmax_fused<<<G_MM, BLOCK>>>(d_in, d_mm_part, N);
            minmax_finish<<<1, BLOCK>>>(d_mm_part, d_mm_out, G_MM);
        };
        if (aligned) {
            fill_nan(d_mm_out, sizeof(float2));
            run();
            CUDA_KERNEL_CHECK();
            float2 r{};
            CUDA_CHECK(cudaMemcpy(&r, d_mm_out, sizeof(float2), cudaMemcpyDeviceToHost));
            bool same = true;
            for (int k = 0; k < 5; ++k) {
                run();
                float2 r2{};
                CUDA_CHECK(cudaMemcpy(&r2, d_mm_out, sizeof(float2), cudaMemcpyDeviceToHost));
                same = same && float_bits(r2.x) == float_bits(r.x) && float_bits(r2.y) == float_bits(r.y);
            }
            const bool exact = float_bits(r.x) == float_bits(ref_min) && float_bits(r.y) == float_bits(ref_max);
            results.push_back({"7. Fused min + max (1 read)", benchmark(run, ITERATIONS),
                               fp32Bytes, exact, same, "ignored", exact});
        }
    }

    // ---------------- 10. FP16 input, __hmax2 ----------------
    {
        std::vector<__half> h_half(N);
        float ref_half = -INFINITY;
        for (int i = 0; i < N; ++i) {
            h_half[i] = __float2half(h_in[i]);
            ref_half  = std::max(ref_half, __half2float(h_half[i]));
        }
        __half* d_half = nullptr;
        CUDA_CHECK(cudaMalloc(&d_half, N * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(d_half, h_half.data(), N * sizeof(__half), cudaMemcpyHostToDevice));

        auto run = [&]() {
            max_half2<<<G_HALF, BLOCK>>>(d_half, d_bufA, N);
            max_grid_stride<<<1, BLOCK>>>(d_bufA, d_out, G_HALF);
        };
        fill_nan(d_out, sizeof(float));
        run();
        CUDA_KERNEL_CHECK();
        const float first = read_float(d_out);
        bool same = true;
        for (int k = 0; k < 5; ++k) { run(); same = same && float_bits(read_float(d_out)) == float_bits(first); }
        const bool exact = float_bits(first) == float_bits(ref_half);
        results.push_back({"10. FP16 input, __hmax2", benchmark(run, ITERATIONS),
                           2.0 * N, exact, same, "-", exact});
        CUDA_CHECK(cudaFree(d_half));
    }

    // ---------------- Results table ----------------
    float naive_ms = 0.0f;
    for (const Result& r : results) if (r.name.rfind("1. ", 0) == 0) naive_ms = r.ms;

    std::printf("%-38s %9s %8s %7s %9s %6s %5s  %-17s %s\n",
                "Strategy", "ms", "GB/s", "%peak", "vs naive", "exact", "same", "NaN in input", "check");
    std::printf("%s\n", std::string(112, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        const double pct = peakGBs > 0.0 ? 100.0 * gbs / peakGBs : 0.0;
        std::printf("%-38s %9.4f %8.1f %6.1f%% %8.1fx %6s %5s  %-17s %s\n",
                    r.name.c_str(), r.ms, gbs, pct, naive_ms > 0.0f ? naive_ms / r.ms : 0.0,
                    r.exact ? "yes" : "NO", r.deterministic ? "yes" : "NO",
                    r.nan_behaviour.c_str(), r.ok ? "OK" : "FAIL");
        all_ok = all_ok && r.ok;
    }
    std::printf("\nCPU reference: max = %.4f, min = %.4f\n", ref_max, ref_min);
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_cub_temp));
    CUDA_CHECK(cudaFree(d_in));   CUDA_CHECK(cudaFree(d_nan));  CUDA_CHECK(cudaFree(d_copy));
    CUDA_CHECK(cudaFree(d_bufA)); CUDA_CHECK(cudaFree(d_bufB)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_key));  CUDA_CHECK(cudaFree(d_mm_part)); CUDA_CHECK(cudaFree(d_mm_out));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — MAX / MIN REDUCTION
// ============================================================================
//
//  #  | Strategy               | Key idea                              | Memory optimization          | Launches | Determ. | NaN       | Use when
//  ---+------------------------+---------------------------------------+------------------------------+----------+---------+-----------+------------------------------
//  0  | memcpy reference       | —                                     | GB/s ceiling                 | 1        | —       | —         | always, as the bar
//  1  | atomicMax per element  | ordered-int key                       | coalesced, N serial atomics  | 1        | yes     | propagates| never (shows the key trick)
//  2  | shared tree            | Sum ladder with fmaxf, -INF identity  | conflict-free shared tree    | 3        | yes     | ignored   | learning
//  3  | shuffle + grid-stride  | registers + 1 tree per block          | pure read stream             | 2        | yes     | ignored   | DEFAULT
//  4  | float4 + grid-stride   | 16-byte loads, 2 running maxima       | more bytes in flight         | 2        | yes     | ignored   | aligned FP32, big GPUs
//  5  | atomicMax key / block  | G atomics, order cannot matter        | no partials, no 2nd launch   | 1        | YES     | ignored   | DEFAULT single launch
//  6  | atomicCAS loop / block | generic atomic for any operator       | same as 5                    | 1        | yes     | ignored   | ops with no native atomic
//  7  | fused min + max        | 2 reductions, 1 read                  | 4N bytes instead of 8N       | 2        | yes     | ignored   | ranges: normalize, quantize
//  8  | NaN-propagating        | max_nan instead of fmaxf              | same as 3                    | 2        | yes     | propagates| detect bad data, torch.max
//  9  | CUB Max                | library                               | all of the above             | 2        | yes     | see table | real code
//  10 | FP16 + __hmax2         | compare in FP16, exact                | 2 bytes per element          | 2        | yes     | ignored   | FP16/BF16 data
//
//  THE LESSONS (what Max adds on top of Sum):
//    1. Every reduction needs the right IDENTITY: 0 for sum, -INF for max,
//       +INF for min, 1 for product. Out-of-range threads load the identity.
//    2. Max/min are EXACT and ORDER-FREE: atomics are deterministic, test with ==.
//    3. No float atomicMax: use the ordered-int key (fast) or a CAS loop (generic).
//    4. Decide the NaN semantics on purpose: fmaxf hides NaN, max_nan shows it.
//    5. Fuse reductions that read the same data (min + max -> one pass).
//    6. Selection needs no wider accumulator: FP16 max stays in FP16.
// ============================================================================
