// ============================================================================
//  SCAN WITH OTHER OPERATORS — OPTIMIZATION STRATEGIES (Scan pattern)
// ============================================================================
//  Inclusive scan with ANY associative operator (+) and identity e:
//      out[i] = x[0] (+) x[1] (+) ... (+) x[i]
//  running max, running min, running product, running argmax, several at once.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo scan_operators_optimized.cu -o scanop
//  Run:     ./scanop
//
//  Where it is used: running max for drawdown / prefix maxima, cumulative
//  product (cumprod of probabilities, discount factors), running argmax
//  ("best so far" with its position), segmented ops, and — with an operator on
//  PAIRS — linear recurrences (Mamba, file 12). torch.cummax / cummin / cumprod.
//
//  What is NEW compared with Prefix Sum:
//
//    1. THE OPERATOR IS A TEMPLATE. One engine, many scans. An operator is a
//       struct with: a value type T, an identity e, a combine (a, b), and a
//       make(x, i) that turns an input float (and its index) into a T.
//
//    2. ORDER OF ARGUMENTS. Associative does NOT mean commutative. Always
//       combine EARLIER on the left:  op(prefix_of_earlier, later). Every
//       kernel here respects that, so non-commutative operators work too
//       (e.g. the affine pairs of a linear recurrence).
//
//    3. NO SUBTRACTION. For sum, exclusive = inclusive - x. For max there is
//       no inverse: you cannot "un-max". Exclusive values must be produced by
//       SHIFTING (shfl_up by 1, identity in lane 0) — see block_excl_scan.
//
//    4. THE IDENTITY MATTERS. Blelloch's down-sweep needs it, padding with it
//       must not change results: 0 for sum, -inf for max, +inf for min, 1 for
//       product, (-inf, INT_MAX) for argmax.
//
//    5. VALUES WIDER THAN 32 BITS. Argmax (8 bytes) and fused max+min+sum
//       (12 bytes) cannot use the single-64-bit-word {flag, value} trick of the
//       Prefix Sum file. The decoupled look-back here keeps FLAGS and VALUES in
//       separate arrays and orders them with __threadfence().
//
//  Strategy list (inclusive scans; table 1 uses running MAX of floats):
//   BASIC (block algorithm; grid level = scan-then-propagate)
//     1. One thread, sequential
//     2. Hillis-Steele, generic operator
//     3. Blelloch, generic operator (needs the identity)
//     4. Warp-shuffle block scan, generic (any type shuffled as 32-bit words)
//     5. Coarsened 8/thread + shared-memory transpose (coalesced load/store)
//   ADVANCED (grid level)
//     6. Reduce-then-scan, generic
//     7. Decoupled look-back, generic (separate flag / value arrays)
//     8. CUB DeviceScan::InclusiveScan with a custom operator
//   COMBINED
//     9. Fused multi-operator scan: running max + min + sum in ONE pass
//        (vs three separate scans)
//    10. Struct operator: running ARGMAX (value, index) with tie-break
//    11. Operator sweep: the same engine (7) on MIN and PRODUCT, vs CUB
// ============================================================================

#include <cuda_runtime.h>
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
#include <type_traits>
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
constexpr int WARPS = BLOCK / 32;
constexpr int ITEMS = 8;                                 // strategies 5-11: elements per thread
constexpr int TILE  = BLOCK * ITEMS;                     // 2048 elements per tile
constexpr unsigned FULL_MASK = 0xffffffffu;

// int indices: valid for N well below 2^31.


// ============================================================
// THE OPERATORS
// ============================================================
// Every operator provides:
//   T                      the value type that is scanned
//   identity()             e with op(e, a) == op(a, e) == a
//   operator()(a, b)       the associative combine; 'a' is EARLIER than 'b'
//   make(x, i)             input float x at index i -> T

struct MaxOp {
    typedef float T;
    __host__ __device__ static T identity() { return -INFINITY; }
    __host__ __device__ T operator()(T a, T b) const { return fmaxf(a, b); }
    __host__ __device__ static T make(float x, int) { return x; }
};

struct MinOp {
    typedef float T;
    __host__ __device__ static T identity() { return INFINITY; }
    __host__ __device__ T operator()(T a, T b) const { return fminf(a, b); }
    __host__ __device__ static T make(float x, int) { return x; }
};

struct ProdOp {
    typedef float T;
    __host__ __device__ static T identity() { return 1.0f; }
    __host__ __device__ T operator()(T a, T b) const { return a * b; }
    __host__ __device__ static T make(float x, int) { return x; }
};

// Running argmax: best value so far and its FIRST index (tie -> smaller index).
struct VI { float v; int i; };
struct ArgMaxOp {
    typedef VI T;
    __host__ __device__ static T identity() { T r; r.v = -INFINITY; r.i = INT_MAX; return r; }
    __host__ __device__ T operator()(T a, T b) const {
        return (b.v > a.v || (b.v == a.v && b.i < a.i)) ? b : a;
    }
    __host__ __device__ static T make(float x, int i) { T r; r.v = x; r.i = i; return r; }
};

// Three scans in one: running max, running min, running sum.
struct MMS { float mx, mn, s; };
struct MaxMinSumOp {
    typedef MMS T;
    __host__ __device__ static T identity() { T r; r.mx = -INFINITY; r.mn = INFINITY; r.s = 0.0f; return r; }
    __host__ __device__ T operator()(T a, T b) const {
        T r; r.mx = fmaxf(a.mx, b.mx); r.mn = fminf(a.mn, b.mn); r.s = a.s + b.s; return r;
    }
    __host__ __device__ static T make(float x, int) { T r; r.mx = x; r.mn = x; r.s = x; return r; }
};


// ============================================================
// SHARED HELPERS (generic over the operator)
// ============================================================

// Shuffle ANY plain type by moving it as 32-bit words (a float = 1 word,
// VI = 2 words, MMS = 3 words). The hardware only shuffles 32-bit registers.
template <class T>
__device__ __forceinline__ T shfl_up_T(T v, int d)
{
    static_assert(sizeof(T) % 4 == 0, "T must be a multiple of 4 bytes");
    T r;
    const unsigned* s = reinterpret_cast<const unsigned*>(&v);
    unsigned*       o = reinterpret_cast<unsigned*>(&r);
    #pragma unroll
    for (int k = 0; k < (int)(sizeof(T) / 4); ++k) o[k] = __shfl_up_sync(FULL_MASK, s[k], d);
    return r;
}

// Load from global memory bypassing L1 (L1 is not coherent between SMs):
// word by word through a volatile pointer. Used by the look-back.
template <class T>
__device__ __forceinline__ T load_volatile(const T* p)
{
    T r;
    const volatile unsigned* s = reinterpret_cast<const volatile unsigned*>(p);
    unsigned* o = reinterpret_cast<unsigned*>(&r);
    #pragma unroll
    for (int k = 0; k < (int)(sizeof(T) / 4); ++k) o[k] = s[k];
    return r;
}

// Inclusive warp scan: lane k gets x0 (+) ... (+) xk.
//   The value from the lower lane is EARLIER, so it goes on the LEFT.
template <class Op>
__device__ __forceinline__ typename Op::T warp_incl_scan(typename Op::T v)
{
    const Op op;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const typename Op::T t = shfl_up_T(v, d);
        if (lane >= d) v = op(t, v);
    }
    return v;
}

// Exclusive block scan of one value per thread (generic). Returns the
// combination of everything BEFORE this thread; 'total' = whole block.
//   No subtraction is possible for max/min/argmax, so the exclusive value
//   inside a warp is produced by SHIFTING the inclusive result up by one lane
//   (lane 0 gets the identity).
template <class Op>
__device__ __forceinline__ typename Op::T block_excl_scan(typename Op::T v, typename Op::T& total)
{
    typedef typename Op::T T;
    const Op op;
    __shared__ T ws[WARPS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    const T incl = warp_incl_scan<Op>(v);
    if (lane == 31) ws[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        T w = (lane < WARPS) ? ws[lane] : Op::identity();
        w = warp_incl_scan<Op>(w);
        if (lane < WARPS) ws[lane] = w;
    }
    __syncthreads();
    const T warp_prefix = (warp > 0) ? ws[warp - 1] : Op::identity();
    T excl_in_warp = shfl_up_T(incl, 1);                       // shift, not subtract
    if (lane == 0) excl_in_warp = Op::identity();
    total = ws[WARPS - 1];
    __syncthreads();                                           // ws reused by the caller
    return op(warp_prefix, excl_in_warp);
}

// Element loader: RAW = the input is the original float array (needs make),
// otherwise the input is already an array of T (upper levels of the recursion).
template <class Op, class InT, bool RAW>
__device__ __forceinline__ typename Op::T load_elem(const InT* in, int g, int n)
{
    if (g >= n) return Op::identity();
    if constexpr (RAW) return Op::make(in[g], g);
    else               return in[g];
}

__device__ __forceinline__ int pad(int i) { return i + (i >> 5); }    // 1 spare word every 32

// Load a tile of TILE elements, STRIPED from global memory (thread t reads
// t, t+256, t+512, ...: perfectly coalesced), through shared memory, into a
// BLOCKED arrangement in registers (thread t holds t*8 .. t*8+7, consecutive).
// The padding removes the bank conflicts of the blocked read (stride 8 words).
template <class Op, class InT, bool RAW>
__device__ __forceinline__ void load_tile(const InT* __restrict__ in, int base, int n,
                                          typename Op::T (&t)[ITEMS], typename Op::T* sh)
{
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const int idx = k * BLOCK + threadIdx.x;
        sh[pad(idx)] = load_elem<Op, InT, RAW>(in, base + idx, n);
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) t[k] = sh[pad(threadIdx.x * ITEMS + k)];
    __syncthreads();
}

// The reverse: blocked registers -> shared -> striped, coalesced global stores.
template <class Op>
__device__ __forceinline__ void store_tile(typename Op::T* __restrict__ out, int base, int n,
                                           const typename Op::T (&t)[ITEMS], typename Op::T* sh)
{
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) sh[pad(threadIdx.x * ITEMS + k)] = t[k];
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const int idx = k * BLOCK + threadIdx.x;
        if (base + idx < n) out[base + idx] = sh[pad(idx)];
    }
    __syncthreads();
}

// Inclusive scan of a whole blocked tile in registers. Returns the tile total.
//   1) sequential inclusive scan of the thread's 8 values (registers)
//   2) exclusive block scan of the 256 thread totals (shuffles)
//   3) combine: prefix of earlier threads on the LEFT
template <class Op>
__device__ __forceinline__ typename Op::T tile_incl_scan(typename Op::T (&t)[ITEMS])
{
    typedef typename Op::T T;
    const Op op;
    T run = Op::identity();
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) { run = op(run, t[k]); t[k] = run; }
    T total;
    const T prefix = block_excl_scan<Op>(run, total);
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) t[k] = op(prefix, t[k]);
    return total;
}


// ============================================================
// 0. BANDWIDTH REFERENCE
// ============================================================
// A float scan reads 4 B and writes 4 B per element: like a copy.


// ============================================================
// 1. ONE THREAD, SEQUENTIAL
// ============================================================
// How it works: <<<1,1>>>: run = op(run, x[i]); out[i] = run.
// Advantages:
//   - The definition of the result; works for any operator, even
//     non-associative ones (the parallel strategies below need associativity).
// Disadvantages:
//   - One thread out of tens of thousands.

template <class Op>
__global__ void scan_sequential(const float* __restrict__ in, typename Op::T* __restrict__ out, int n)
{
    const Op op;
    typename Op::T run = Op::identity();
    for (int i = 0; i < n; ++i) { run = op(run, Op::make(in[i], i)); out[i] = run; }
}


// ============================================================
// GRID LEVEL FOR 2-5: SCAN-THEN-PROPAGATE (generic)
// ============================================================
// Each tile writes its local inclusive scan and its total; the totals are
// scanned recursively (inclusive); then every element of tile t > 0 becomes
// op(scanned_totals[t - 1], value)  — the earlier tiles on the LEFT.

template <class Op>
__global__ void __launch_bounds__(BLOCK)
propagate(typename Op::T* __restrict__ out, const typename Op::T* __restrict__ incl_totals, int n, int tile)
{
    const Op op;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += BLOCK * gridDim.x) {
        const int t = i / tile;
        if (t > 0) out[i] = op(incl_totals[t - 1], out[i]);
    }
}


// ============================================================
// 2. HILLIS-STEELE, GENERIC OPERATOR
// ============================================================
// How it works: 8 steps; at step d each thread combines the value d places to
//   its left: x[i] = op(x[i-d], x[i]) (earlier on the left). Double buffer.
// Optimization: one global read/write per element; steps in shared memory.
// Advantages:
//   - Simplest; inclusive scan WITHOUT needing an identity inside the tree
//     (out-of-range slots still use it as padding).
// Disadvantages:
//   - N log B operator calls (wasteful; costly when op is expensive, e.g.
//     argmax compares); 8 barriers; 1 element/thread -> tiny tiles.

template <class Op, class InT, bool RAW>
__global__ void __launch_bounds__(BLOCK)
tile_hillis(const InT* __restrict__ in, typename Op::T* __restrict__ out, typename Op::T* __restrict__ totals, int n)
{
    typedef typename Op::T T;
    const Op op;
    __shared__ T buf[2][BLOCK];
    const int tid = threadIdx.x, i = blockIdx.x * BLOCK + tid;
    int p = 0;
    buf[0][tid] = load_elem<Op, InT, RAW>(in, i, n);
    __syncthreads();
    for (int d = 1; d < BLOCK; d <<= 1) {
        T t = buf[p][tid];
        if (tid >= d) t = op(buf[p][tid - d], t);
        buf[1 - p][tid] = t;
        p = 1 - p;
        __syncthreads();
    }
    if (i < n) out[i] = buf[p][tid];
    if (tid == BLOCK - 1) totals[blockIdx.x] = buf[p][tid];
}


// ============================================================
// 3. BLELLOCH, GENERIC OPERATOR (needs the identity)
// ============================================================
// How it works: up-sweep  s[b] = op(s[a], s[b])          (a = left child)
//               root     := identity
//               down-sweep t = s[a]; s[a] = s[b]; s[b] = op(s[b], t)
//   (s[b] holds the prefix coming from the parent = EARLIER; t = the left
//   subtree = LATER -> op(prefix, left)). The result is EXCLUSIVE; each
//   thread combines it with its own input to get the inclusive value.
// Advantages:
//   - ~2N operator calls (work-efficient): matters when op is expensive.
// Disadvantages:
//   - Requires a true identity (the root reset); 18 barriers per tile; the
//     argument order in the down-sweep is easy to get wrong for
//     non-commutative operators.

template <class Op, class InT, bool RAW>
__global__ void __launch_bounds__(BLOCK)
tile_blelloch(const InT* __restrict__ in, typename Op::T* __restrict__ out, typename Op::T* __restrict__ totals, int n)
{
    typedef typename Op::T T;
    const Op op;
    constexpr int TB = 2 * BLOCK;
    __shared__ T s[TB];
    const int tid = threadIdx.x, base = blockIdx.x * TB;
    const T xa = load_elem<Op, InT, RAW>(in, base + tid, n);
    const T xb = load_elem<Op, InT, RAW>(in, base + tid + BLOCK, n);
    s[tid] = xa; s[tid + BLOCK] = xb;

    int offset = 1;
    for (int d = TB >> 1; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            const int a = offset * (2 * tid + 1) - 1, b = offset * (2 * tid + 2) - 1;
            s[b] = op(s[a], s[b]);
        }
        offset <<= 1;
    }
    if (tid == 0) { totals[blockIdx.x] = s[TB - 1]; s[TB - 1] = Op::identity(); }
    for (int d = 1; d < TB; d <<= 1) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            const int a = offset * (2 * tid + 1) - 1, b = offset * (2 * tid + 2) - 1;
            const T t = s[a];
            s[a] = s[b];
            s[b] = op(s[b], t);
        }
    }
    __syncthreads();
    if (base + tid < n)         out[base + tid]         = op(s[tid], xa);           // exclusive -> inclusive
    if (base + tid + BLOCK < n) out[base + tid + BLOCK] = op(s[tid + BLOCK], xb);
}


// ============================================================
// 4. WARP-SHUFFLE BLOCK SCAN, GENERIC
// ============================================================
// How it works: block_excl_scan(): warp scans with shfl_up (any type, word by
//   word), warp totals through shared memory once, exclusive via a SHIFT
//   (no subtraction), then inclusive = op(exclusive, own value).
// Advantages:
//   - 3 barriers; registers only; works for 4-, 8-, 12-byte types.
// Disadvantages:
//   - 1 element per thread -> tiny tiles -> the grid level dominates;
//     wide types cost one shuffle per 32-bit word.

template <class Op, class InT, bool RAW>
__global__ void __launch_bounds__(BLOCK)
tile_warp(const InT* __restrict__ in, typename Op::T* __restrict__ out, typename Op::T* __restrict__ totals, int n)
{
    typedef typename Op::T T;
    const Op op;
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    const T v = load_elem<Op, InT, RAW>(in, i, n);
    T total;
    const T ex = block_excl_scan<Op>(v, total);
    if (i < n) out[i] = op(ex, v);
    if (threadIdx.x == 0) totals[blockIdx.x] = total;
}


// ============================================================
// 5. COARSENED 8/THREAD + SHARED-MEMORY TRANSPOSE
// ============================================================
// How it works: load_tile() reads the tile STRIPED (coalesced) and transposes
//   it through padded shared memory into BLOCKED registers; tile_incl_scan()
//   scans sequentially in registers + one shuffle block scan; store_tile()
//   transposes back and writes striped (coalesced).
// Optimization (vs the Prefix Sum file): there each thread loaded 8
//   consecutive ints directly (lanes 32 B apart: half-efficient loads). Here
//   every global access is a perfect 128-byte-per-warp transaction, for ANY
//   element type — the trick CUB calls BLOCK_LOAD_TRANSPOSE.
// Advantages:
//   - Work-efficient, barrier-light, fully coalesced, type-generic.
// Disadvantages:
//   - Shared memory: TILE x sizeof(T) (8 KB float, 24 KB for MMS); two extra
//     barriers per load/store.

template <class Op, class InT, bool RAW>
__global__ void __launch_bounds__(BLOCK)
tile_coarse(const InT* __restrict__ in, typename Op::T* __restrict__ out, typename Op::T* __restrict__ totals, int n)
{
    typedef typename Op::T T;
    __shared__ T sh[TILE + TILE / 32];
    const int base = blockIdx.x * TILE;
    T t[ITEMS];
    load_tile<Op, InT, RAW>(in, base, n, t, sh);
    const T total = tile_incl_scan<Op>(t);
    store_tile<Op>(out, base, n, t, sh);
    if (threadIdx.x == 0) totals[blockIdx.x] = total;
}


// ============================================================
// 6. REDUCE-THEN-SCAN, GENERIC
// ============================================================
// How it works: (A) every tile reduces itself IN ORDER -> totals; (B) scan the
//   totals (recursive, strategy 5); (C) every tile scans again starting from
//   prefix = scanned_totals[t - 1] and writes the final values once.
//   The reduction keeps the element ORDER (blocked layout + ordered block
//   scan), so it is correct for non-commutative operators too.
// Optimization: output written once: 12 B/element (FP32) instead of 16.
// Advantages:
//   - No inter-block communication; deterministic; simple.
// Disadvantages:
//   - Reads the input twice; 3+ launches.

template <class Op>
__global__ void __launch_bounds__(BLOCK)
tile_reduce(const float* __restrict__ in, typename Op::T* __restrict__ totals, int n)
{
    typedef typename Op::T T;
    const Op op;
    __shared__ T sh[TILE + TILE / 32];
    const int base = blockIdx.x * TILE;
    T t[ITEMS];
    load_tile<Op, float, true>(in, base, n, t, sh);
    T run = Op::identity();
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) run = op(run, t[k]);
    T total;
    block_excl_scan<Op>(run, total);                           // ordered combination of the thread totals
    if (threadIdx.x == 0) totals[blockIdx.x] = total;
}

template <class Op>
__global__ void __launch_bounds__(BLOCK)
tile_scan_with_prefix(const float* __restrict__ in, typename Op::T* __restrict__ out,
                      const typename Op::T* __restrict__ incl_totals, int n)
{
    typedef typename Op::T T;
    const Op op;
    __shared__ T sh[TILE + TILE / 32];
    const int base = blockIdx.x * TILE;
    T t[ITEMS];
    load_tile<Op, float, true>(in, base, n, t, sh);
    tile_incl_scan<Op>(t);
    const T prefix = (blockIdx.x > 0) ? incl_totals[blockIdx.x - 1] : Op::identity();
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) t[k] = op(prefix, t[k]);
    store_tile<Op>(out, base, n, t, sh);
}


// ============================================================
// 7. DECOUPLED LOOK-BACK, GENERIC (separate flag / value arrays)
// ============================================================
// How it works: one kernel; dynamic tile ids (atomic counter: no deadlock);
//   local tile scan (strategy 5); then thread 0:
//     publish:  agg[t] = total;  __threadfence();  flag[t] = AGG
//     look back from j = t-1: spin until flag[j] != 0;
//        PREFIX -> prefix = op(incl[j], prefix); stop
//        AGG    -> prefix = op(agg[j],  prefix); j--      (earlier on the LEFT)
//     publish:  incl[t] = op(prefix, total);  __threadfence();  flag[t] = PREFIX
//   then every element: op(prefix, local).
// Why separate arrays: the Prefix Sum file packed {flag, 32-bit value} in ONE
//   64-bit atomic word. An 8- or 12-byte value does not fit, so:
//     - the VALUE is written first, then __threadfence() makes it visible to
//       the whole GPU, THEN the flag is set (atomicExch);
//     - the reader sees the flag, fences, and reads the value through a
//       volatile pointer (bypassing the non-coherent L1);
//     - aggregate and inclusive prefix live in DIFFERENT arrays, so a flag
//       changing from AGG to PREFIX can never mix the two values.
// Advantages:
//   - Single pass (8 B/element for floats), any operator, any value size.
// Disadvantages:
//   - Memory-ordering code; flag/agg/incl arrays + counter reset per launch.

constexpr int FLAG_AGG = 1, FLAG_PREFIX = 2;
__device__ unsigned int g_tile_counter = 0;

template <class Op>
__global__ void __launch_bounds__(BLOCK)
scan_lookback(const float* __restrict__ in, typename Op::T* __restrict__ out,
              int* __restrict__ flags, typename Op::T* __restrict__ agg, typename Op::T* __restrict__ incl, int n)
{
    typedef typename Op::T T;
    const Op op;
    __shared__ T sh[TILE + TILE / 32];
    __shared__ int s_tile;
    __shared__ T s_prefix;
    if (threadIdx.x == 0) s_tile = static_cast<int>(atomicAdd(&g_tile_counter, 1u));
    __syncthreads();
    const int tile = s_tile, base = tile * TILE;

    T t[ITEMS];
    load_tile<Op, float, true>(in, base, n, t, sh);
    const T total = tile_incl_scan<Op>(t);

    if (threadIdx.x == 0) {
        T prefix = Op::identity();
        if (tile > 0) {
            agg[tile] = total;
            __threadfence();                                   // value visible BEFORE the flag
            atomicExch(&flags[tile], FLAG_AGG);
            const volatile int* vf = flags;
            int j = tile - 1;
            while (true) {
                int f;
                do { f = vf[j]; } while (f == 0);              // predecessor not ready yet
                __threadfence();
                if (f == FLAG_PREFIX) { prefix = op(load_volatile(&incl[j]), prefix); break; }
                prefix = op(load_volatile(&agg[j]), prefix);
                --j;
            }
        }
        incl[tile] = op(prefix, total);
        __threadfence();
        atomicExch(&flags[tile], FLAG_PREFIX);
        s_prefix = prefix;
    }
    __syncthreads();
    const T prefix = s_prefix;
    #pragma unroll
    for (int k = 0; k < ITEMS; ++k) t[k] = op(prefix, t[k]);
    store_tile<Op>(out, base, n, t, sh);
}


// ============================================================
// 8. CUB DeviceScan::InclusiveScan WITH A CUSTOM OPERATOR
// ============================================================
// How it works: pass the operator object; CUB instantiates its single-pass
//   decoupled look-back scan for it (cub::DeviceScan::InclusiveScan(temp,
//   bytes, in, out, op, n)).
// Advantages:
//   - Tuned; any associative functor with a __device__ operator().
// Disadvantages:
//   - The input must already be of type T (a transform iterator or a
//     pre-pass is needed for argmax / multi-op); no fusion with your kernels
//     (use cub::BlockScan inside your own kernel for that).


// ============================================================
// 9-11: COMBINED — see the host code (they reuse the generic engine)
// ============================================================
//  9.  Fused multi-operator: MaxMinSumOp through scan_lookback — one read,
//      one 12-byte write per element, vs three separate float scans
//      (3 reads + 3 writes). Bytes: 16 vs 24 per element.
//  10. Running argmax: ArgMaxOp (8-byte pairs) through scan_lookback;
//      the tie-break (smaller index wins) keeps it associative AND
//      commutative, so the result is deterministic.
//  11. Operator sweep: the same scan_lookback<Op> for MinOp and ProdOp,
//      compared with CUB. Product: values near 1; the check uses a relative
//      tolerance (rounding grows along the scan). A long product over/under-
//      flows quickly in FP32: real code scans LOG values with + instead.


// ============================================================
// HOST HELPERS
// ============================================================

static void fill_uniform(std::vector<float>& x, uint32_t seed, float lo, float hi)
{
    uint32_t state = seed;
    for (float& v : x) {
        state = state * 1664525u + 1013904223u;
        v = lo + (hi - lo) * ((state >> 8) * (1.0f / 16777216.0f));
    }
}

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
    const int iterations = one_ms > 20.0f ? 2 : (one_ms > 2.0f ? 10 : 100);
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

// ---- generic grid-level drivers (host) ----
constexpr int LEVELS = 4;
static void* g_lv_tot[LEVELS];
static void* g_lv_scan[LEVELS];
static int   g_launches = 0;
static int   g_grid_prop = 1;

enum Kind { K_HILLIS, K_BLELLOCH, K_WARP, K_COARSE };
static int tile_of(Kind k) { return k == K_HILLIS || k == K_WARP ? BLOCK : (k == K_BLELLOCH ? 2 * BLOCK : TILE); }

// Scan-then-propagate, recursive on the tile totals.
template <class Op, class InT, bool RAW>
static void stp(Kind kind, const InT* in, typename Op::T* out, int n, int level)
{
    typedef typename Op::T T;
    const int tile  = tile_of(kind);
    const int tiles = (n + tile - 1) / tile;
    T* totals = static_cast<T*>(g_lv_tot[level]);
    switch (kind) {
        case K_HILLIS:   tile_hillis  <Op, InT, RAW><<<tiles, BLOCK>>>(in, out, totals, n); break;
        case K_BLELLOCH: tile_blelloch<Op, InT, RAW><<<tiles, BLOCK>>>(in, out, totals, n); break;
        case K_WARP:     tile_warp    <Op, InT, RAW><<<tiles, BLOCK>>>(in, out, totals, n); break;
        case K_COARSE:   tile_coarse  <Op, InT, RAW><<<tiles, BLOCK>>>(in, out, totals, n); break;
    }
    ++g_launches;
    if (tiles > 1) {
        T* scanned = static_cast<T*>(g_lv_scan[level]);
        stp<Op, T, false>(kind, totals, scanned, tiles, level + 1);
        propagate<Op><<<g_grid_prop, BLOCK>>>(out, scanned, n, tile);
        ++g_launches;
    }
}

template <class Op>
static void reduce_then_scan(const float* in, typename Op::T* out, int n)
{
    typedef typename Op::T T;
    const int tiles = (n + TILE - 1) / TILE;
    T* totals  = static_cast<T*>(g_lv_tot[0]);
    T* scanned = static_cast<T*>(g_lv_scan[0]);
    tile_reduce<Op><<<tiles, BLOCK>>>(in, totals, n);                ++g_launches;
    stp<Op, T, false>(K_COARSE, totals, scanned, tiles, 1);
    tile_scan_with_prefix<Op><<<tiles, BLOCK>>>(in, out, scanned, n); ++g_launches;
}

static int*      g_flags = nullptr;
static void*     g_agg   = nullptr;
static void*     g_incl  = nullptr;
static unsigned* g_counter = nullptr;

template <class Op>
static void lookback(const float* in, typename Op::T* out, int n)
{
    typedef typename Op::T T;
    const int tiles = (n + TILE - 1) / TILE;
    CUDA_CHECK(cudaMemsetAsync(g_flags, 0, tiles * sizeof(int)));
    CUDA_CHECK(cudaMemsetAsync(g_counter, 0, sizeof(unsigned)));
    scan_lookback<Op><<<tiles, BLOCK>>>(in, out, g_flags, static_cast<T*>(g_agg), static_cast<T*>(g_incl), n);
    ++g_launches;
}

struct Result {
    std::string name;
    float       ms;
    double      bytes_per_elem;     // actual DRAM bytes per element
    int         launches;
    std::string check;              // "OK", "FAIL", or an error figure
    bool        ok;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int N = (1 << 24) + 3;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d. Table 1: running MAX of floats in [0, 1).\n\n", N);

    // ---------------- Data + CPU references ----------------
    std::vector<float> h_x(N), h_p(N);
    fill_uniform(h_x, 12345u, 0.0f, 1.0f);
    fill_uniform(h_p, 777u, 0.999f, 1.001f);                  // product data: near 1

    std::vector<float>  ref_max(N), ref_min(N);
    std::vector<double> ref_sum(N), ref_prod(N);
    std::vector<int>    ref_arg(N);
    {
        float mx = -INFINITY, mn = INFINITY; double s = 0.0, p = 1.0; int arg = INT_MAX; float best = -INFINITY;
        for (int i = 0; i < N; ++i) {
            mx = std::max(mx, h_x[i]); mn = std::min(mn, h_x[i]); s += h_x[i]; p *= h_p[i];
            if (h_x[i] > best) { best = h_x[i]; arg = i; }
            ref_max[i] = mx; ref_min[i] = mn; ref_sum[i] = s; ref_prod[i] = p; ref_arg[i] = arg;
        }
    }

    // ---------------- Buffers ----------------
    float *d_x = nullptr, *d_p = nullptr, *d_copy = nullptr;
    void* d_out = nullptr;                                     // big enough for N x 12 bytes
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_p, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_copy, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(N) * sizeof(MMS)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_p, h_p.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    const int lvl_elems = (N + BLOCK - 1) / BLOCK + 1;
    for (int l = 0; l < LEVELS; ++l) {
        CUDA_CHECK(cudaMalloc(&g_lv_tot[l],  lvl_elems * sizeof(MMS)));
        CUDA_CHECK(cudaMalloc(&g_lv_scan[l], lvl_elems * sizeof(MMS)));
    }
    const int tilesLB = (N + TILE - 1) / TILE;
    CUDA_CHECK(cudaMalloc(&g_flags, tilesLB * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&g_agg,   tilesLB * sizeof(MMS)));
    CUDA_CHECK(cudaMalloc(&g_incl,  tilesLB * sizeof(MMS)));
    CUDA_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&g_counter), g_tile_counter));
    {
        int perSM = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, propagate<MaxOp>, BLOCK, 0));
        g_grid_prop = std::max(1, numSMs * perSM);
    }

    float* out_f = static_cast<float*>(d_out);

    // CUB temp storage (sized for the largest request).
    void* d_cub = nullptr; size_t cub_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::InclusiveScan(d_cub, cub_bytes, d_x, out_f, MaxOp(), N));
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    std::vector<Result> results;
    results.push_back({"0. Bandwidth reference (memcpy D2D)",
                       benchmark([&]() { CUDA_CHECK(cudaMemcpyAsync(d_copy, d_x, N * sizeof(float), cudaMemcpyDeviceToDevice)); }),
                       8, 1, "-", true});

    // Generic runner: poison output, run, validate, time.
    auto run_case = [&](const std::string& name, double bpe, size_t out_bytes,
                        const std::function<void()>& run, const std::function<std::string(bool&)>& validate) {
        CUDA_CHECK(cudaMemset(d_out, 0xFF, out_bytes));
        g_launches = 0;
        run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        const int nl = g_launches;
        bool ok = false;
        const std::string check = validate(ok);
        results.push_back({name, benchmark(run), bpe, nl, check, ok});
    };

    // Validators.
    std::vector<float> hf(N);
    auto check_floats = [&](const std::vector<float>& ref) {
        return [&](bool& ok) {
            CUDA_CHECK(cudaMemcpy(hf.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
            long long bad = 0;
            for (int i = 0; i < N; ++i) if (std::memcmp(&hf[i], &ref[i], 4) != 0) ++bad;
            ok = (bad == 0);
            return ok ? std::string("OK") : ("FAIL " + std::to_string(bad));
        };
    };
    auto check_prod = [&](bool& ok) {
        CUDA_CHECK(cudaMemcpy(hf.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
        double worst = 0.0;
        for (int i = 0; i < N; ++i) {
            const double e = std::fabs(hf[i] - ref_prod[i]) / std::fabs(ref_prod[i]);
            if (!(e <= worst)) worst = e;
        }
        ok = std::isfinite(worst) && worst < 1e-3;
        char buf[48]; std::snprintf(buf, sizeof(buf), "%s rel %.1e", ok ? "OK" : "FAIL", worst);
        return std::string(buf);
    };

    const size_t FB = static_cast<size_t>(N) * sizeof(float);

    // ---------------- Table 1: running MAX, strategies 1-8 ----------------
    run_case("1. One thread, sequential", 8, FB,
             [&]() { scan_sequential<MaxOp><<<1, 1>>>(d_x, out_f, N); ++g_launches; }, check_floats(ref_max));
    run_case("2. Hillis-Steele (generic)", 16, FB,
             [&]() { stp<MaxOp, float, true>(K_HILLIS, d_x, out_f, N, 0); }, check_floats(ref_max));
    run_case("3. Blelloch (generic, identity)", 16, FB,
             [&]() { stp<MaxOp, float, true>(K_BLELLOCH, d_x, out_f, N, 0); }, check_floats(ref_max));
    run_case("4. Warp shuffle (generic)", 16, FB,
             [&]() { stp<MaxOp, float, true>(K_WARP, d_x, out_f, N, 0); }, check_floats(ref_max));
    run_case("5. Coarsened 8/thread + transpose", 16, FB,
             [&]() { stp<MaxOp, float, true>(K_COARSE, d_x, out_f, N, 0); }, check_floats(ref_max));
    run_case("6. Reduce-then-scan (generic)", 12, FB,
             [&]() { reduce_then_scan<MaxOp>(d_x, out_f, N); }, check_floats(ref_max));
    run_case("7. Decoupled look-back (generic)", 8, FB,
             [&]() { lookback<MaxOp>(d_x, out_f, N); }, check_floats(ref_max));
    run_case("8. CUB InclusiveScan (MaxOp)", 8, FB,
             [&]() { CUDA_CHECK(cub::DeviceScan::InclusiveScan(d_cub, cub_bytes, d_x, out_f, MaxOp(), N)); ++g_launches; },
             check_floats(ref_max));

    // ---------------- 9. Fused max + min + sum vs three separate scans ----------------
    {
        float* o_max = out_f;
        float* o_min = out_f + N;
        float* o_sum = out_f + 2 * static_cast<size_t>(N);
        void* d_cub_sum = nullptr; size_t sum_bytes = 0;
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(d_cub_sum, sum_bytes, d_x, o_sum, N));
        CUDA_CHECK(cudaMalloc(&d_cub_sum, sum_bytes));

        auto check_three = [&](bool& ok, bool aos) {
            std::vector<MMS> hm;
            std::vector<float> a(N), b(N), c(N);
            if (aos) {
                hm.resize(N);
                CUDA_CHECK(cudaMemcpy(hm.data(), d_out, N * sizeof(MMS), cudaMemcpyDeviceToHost));
                for (int i = 0; i < N; ++i) { a[i] = hm[i].mx; b[i] = hm[i].mn; c[i] = hm[i].s; }
            } else {
                CUDA_CHECK(cudaMemcpy(a.data(), o_max, FB, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b.data(), o_min, FB, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(c.data(), o_sum, FB, cudaMemcpyDeviceToHost));
            }
            long long bad = 0; double worst = 0.0;
            for (int i = 0; i < N; ++i) {
                if (a[i] != ref_max[i] || b[i] != ref_min[i]) ++bad;
                const double e = std::fabs(c[i] - ref_sum[i]) / std::max(1.0, ref_sum[i]);
                if (!(e <= worst)) worst = e;
            }
            ok = (bad == 0) && worst < 1e-4;
            char buf[64]; std::snprintf(buf, sizeof(buf), "%s (sum rel %.0e)", ok ? "OK" : "FAIL", worst);
            return std::string(buf);
        };

        run_case("9a. Three separate scans (max|min|sum)", 24, 3 * FB,
                 [&]() { lookback<MaxOp>(d_x, o_max, N);
                         lookback<MinOp>(d_x, o_min, N);
                         CUDA_CHECK(cub::DeviceScan::InclusiveSum(d_cub_sum, sum_bytes, d_x, o_sum, N)); ++g_launches; },
                 [&](bool& ok) { return check_three(ok, false); });
        run_case("9b. Fused max+min+sum, one pass", 16, N * sizeof(MMS),
                 [&]() { lookback<MaxMinSumOp>(d_x, static_cast<MMS*>(d_out), N); },
                 [&](bool& ok) { return check_three(ok, true); });
        CUDA_CHECK(cudaFree(d_cub_sum));
    }

    // ---------------- 10. Running argmax (struct operator) ----------------
    run_case("10. Running ARGMAX (value, index)", 12, N * sizeof(VI),
             [&]() { lookback<ArgMaxOp>(d_x, static_cast<VI*>(d_out), N); },
             [&](bool& ok) {
                 std::vector<VI> hv(N);
                 CUDA_CHECK(cudaMemcpy(hv.data(), d_out, N * sizeof(VI), cudaMemcpyDeviceToHost));
                 long long bad = 0;
                 for (int i = 0; i < N; ++i) if (hv[i].i != ref_arg[i] || hv[i].v != ref_max[i]) ++bad;
                 ok = (bad == 0);
                 return ok ? std::string("OK") : ("FAIL " + std::to_string(bad));
             });

    // ---------------- 11. Operator sweep: MIN and PRODUCT, engine vs CUB ----------------
    run_case("11. Look-back engine: MIN", 8, FB,
             [&]() { lookback<MinOp>(d_x, out_f, N); }, check_floats(ref_min));
    run_case("11. CUB: MIN", 8, FB,
             [&]() { CUDA_CHECK(cub::DeviceScan::InclusiveScan(d_cub, cub_bytes, d_x, out_f, MinOp(), N)); ++g_launches; },
             check_floats(ref_min));
    run_case("11. Look-back engine: PRODUCT", 8, FB,
             [&]() { lookback<ProdOp>(d_p, out_f, N); }, check_prod);
    run_case("11. CUB: PRODUCT", 8, FB,
             [&]() { CUDA_CHECK(cub::DeviceScan::InclusiveScan(d_cub, cub_bytes, d_p, out_f, ProdOp(), N)); ++g_launches; },
             check_prod);

    // ---------------- Results table ----------------
    const float copy_ms = results[0].ms;
    std::printf("%-42s %10s %9s %7s %8s %7s %9s  %s\n",
                "Strategy", "ms", "GB/s*", "%peak", "vs copy", "B/elem", "launches", "check");
    std::printf("%s\n", std::string(118, '-').c_str());
    bool all_ok = true;
    for (size_t k = 0; k < results.size(); ++k) {
        const Result& r = results[k];
        const double gbs = r.bytes_per_elem * N / (r.ms * 1e-3) / 1e9;
        const double pct = peakGBs > 0.0 ? 100.0 * gbs / peakGBs : 0.0;
        std::printf("%-42s %10.4f %9.1f %6.1f%% %7.2fx %7.0f %9d  %s\n",
                    r.name.c_str(), r.ms, gbs, pct, copy_ms / r.ms, r.bytes_per_elem, r.launches, r.check.c_str());
        if (r.name.rfind("8.", 0) == 0 || r.name.rfind("9b.", 0) == 0 || r.name.rfind("10.", 0) == 0)
            std::printf("%s\n", std::string(118, '-').c_str());
        all_ok = all_ok && r.ok;
    }
    std::printf("\n* GB/s = the bytes in the B/elem column / time. Copy moves 8 B/element.\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_p)); CUDA_CHECK(cudaFree(d_copy));
    CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_cub));
    CUDA_CHECK(cudaFree(g_flags)); CUDA_CHECK(cudaFree(g_agg)); CUDA_CHECK(cudaFree(g_incl));
    for (int l = 0; l < LEVELS; ++l) { CUDA_CHECK(cudaFree(g_lv_tot[l])); CUDA_CHECK(cudaFree(g_lv_scan[l])); }
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SCAN WITH OTHER OPERATORS
// ============================================================================
//
//  #   | Strategy                | How it works                                   | B/elem | Launch | Needs identity | Note
//  ----+-------------------------+------------------------------------------------+--------+--------+----------------+-------------------------------
//  1   | sequential              | run = op(run, x)                               | 8      | 1      | yes            | definition; any operator
//  2   | Hillis-Steele           | x[i] = op(x[i-d], x[i]), log B steps           | 16     | ~7     | padding only   | N log B operator calls
//  3   | Blelloch                | up-sweep, root := e, down-sweep                | 16     | ~5     | YES (root)     | ~2N calls; order in down-sweep
//  4   | warp shuffle            | shfl_up any type by words, shift for excl.     | 16     | ~7     | yes            | no subtraction possible
//  5   | coarsened + transpose   | striped load, smem transpose, blocked scan     | 16     | ~5     | yes            | fully coalesced for any T
//  6   | reduce-then-scan        | ordered tile reduce, scan totals, rescan       | 12     | ~5     | yes            | no inter-block communication
//  7   | decoupled look-back     | separate flag/agg/incl arrays + threadfence    | 8      | 1      | yes            | single pass, any value size
//  8   | CUB InclusiveScan       | library, custom functor                        | 8      | 1-2    | —              | input must be of type T
//  9a  | three separate scans    | max, min, sum one after another                | 24     | 3      | —              | 3 reads + 3 writes
//  9b  | fused max+min+sum       | one MMS operator, one pass                     | 16     | 1      | yes            | one read: fusion of scans
//  10  | running argmax          | (value, index) with tie-break, 8-byte values   | 12     | 1      | yes            | deterministic thanks to tie-break
//  11  | operator sweep          | same engine for MIN / PRODUCT vs CUB           | 8      | 1      | yes            | product: use logs in practice
//
//  THE LESSONS (what other operators add to Scan):
//    1. Write the scan ONCE as a template over the operator (T, identity,
//       combine, make). Every strategy of the Prefix Sum file carries over.
//    2. Combine EARLIER on the LEFT everywhere: then non-commutative
//       operators (affine maps, matrices) also work.
//    3. No inverse for max/min/argmax: exclusive results come from a SHIFT,
//       not a subtraction.
//    4. The identity is part of the operator: padding and Blelloch need it.
//    5. Values wider than 32 bits: shuffle them word by word; in a single-pass
//       scan publish VALUE, fence, then FLAG, and read flag, fence, then value.
//    6. Several scans of the same data = one scan with a tuple operator
//       (one read instead of several).
// ============================================================================
