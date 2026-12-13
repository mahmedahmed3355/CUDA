// ============================================================================
//  SUM REDUCTION — OPTIMIZATION STRATEGIES (Reduction pattern)
// ============================================================================
//  out = in[0] + in[1] + ... + in[N-1]
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo sum_reduction_optimized.cu -o reduce
//  Run:     ./reduce
//
//  THE FACTS THAT DECIDE EVERYTHING FOR A REDUCTION:
//    1. Per element (FP32): read 4 bytes, ONE add, write ~nothing (one float at
//       the end). Arithmetic intensity ~0.25 FLOP/byte -> MEMORY-BOUND, like Map.
//       The speed limit is still DRAM bandwidth: time ~ 4 * N bytes / bandwidth.
//    2. BUT, unlike Map, the threads must COOPERATE: N values become 1 value.
//       Every thread's result depends on other threads' results. So the work
//       is no longer "just read fast"; it is "read fast AND combine cheaply".
//    3. Combining costs: __syncthreads (barriers), shared memory traffic,
//       warp divergence, bank conflicts, atomics, and extra kernel launches.
//       Strategies 2-7 remove these costs one by one (Mark Harris's sequence).
//       Strategies 8-11 make the READ fast (the part that really matters).
//    4. Float addition is NOT associative: (a + b) + c != a + (b + c) in FP32.
//       Every strategy adds in a different order, so every strategy gives a
//       slightly different answer. Validation therefore uses a TOLERANCE against
//       a double-precision CPU sum, and the table also reports DETERMINISM
//       (same bits on every run?), which atomic-based versions do not have.
//
//  The tree idea (used by strategies 2-11):
//      level 0:  x0  x1  x2  x3  x4  x5  x6  x7      (8 values)
//      level 1:  x0+x1   x2+x3   x4+x5   x6+x7       (4 values)
//      level 2:  (x0..x3)        (x4..x7)            (2 values)
//      level 3:  (x0..x7)                            (1 value)
//    N values -> log2(N) levels instead of N sequential steps.
//
//  Strategy list:
//     0. Bandwidth reference (cudaMemcpy D2D)          -> the GB/s ceiling
//     1. Naive: atomicAdd per element                  -> what NOT to do
//     2. Shared-memory tree, interleaved (tid % 2s)    -> warp divergence
//     3. Interleaved, strided index (2 * s * tid)      -> bank conflicts
//     4. Sequential addressing (s = B/2 ... 1)         -> no divergence, no conflicts
//     5. First add during load (2 elements per thread) -> half the idle threads
//     6. Unroll the last warp (Volta-safe, __syncwarp) -> fewer barriers
//     7. Warp shuffle (__shfl_down_sync)               -> no shared memory per step
//     8. Grid-stride: many elements per thread, 2 kernels (deterministic)
//     9. float4 loads + grid-stride, 2 kernels
//    10. Single pass: block result + atomicAdd         -> 1 kernel, NOT deterministic
//    11. Single pass: last-block-done (__threadfence)  -> 1 kernel, deterministic
//    12. CUB  cub::DeviceReduce::Sum                   -> the library reference
//    13. FP16 input (half2), FP32 accumulation         -> half the bytes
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

// Every block in this file has exactly BLOCK threads (a power of two, >= 64).
// The kernels rely on it: shared arrays are sized with it, and the tree loops
// start from BLOCK / 2.
constexpr int BLOCK = 256;
constexpr unsigned FULL_MASK = 0xffffffffu;

// NOTE on indices: int indices, valid for N well below 2^31.


// ============================================================
// SHARED HELPERS: warp and block reduction with shuffles
// ============================================================
// warp_reduce_sum: 32 lanes -> lane 0 holds the warp's sum (5 steps: 16,8,4,2,1).
//   __shfl_down_sync reads a register of another lane directly: no shared
//   memory, no __syncthreads, all 32 lanes are always in lock-step.
__device__ __forceinline__ float warp_reduce_sum(float v)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(FULL_MASK, v, offset);
    return v;
}

// block_reduce_sum: BLOCK threads -> thread 0 holds the block's sum.
//   step 1: each warp reduces itself with shuffles        (8 warp sums)
//   step 2: lane 0 of each warp writes its sum to shared  (8 floats)
//   step 3: warp 0 reads the 8 sums and shuffles again    (1 sum)
//   Only ONE __syncthreads for the whole block.
//   Must be called by ALL threads of the block (it contains a barrier).
__device__ __forceinline__ float block_reduce_sum(float v)
{
    __shared__ float warp_sums[BLOCK / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    v = warp_reduce_sum(v);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();

    v = (threadIdx.x < BLOCK / 32) ? warp_sums[lane] : 0.0f;
    if (warp == 0) v = warp_reduce_sum(v);
    return v;                                   // valid in thread 0 only
}


// ============================================================
// 0. BANDWIDTH REFERENCE (cudaMemcpy device -> device)
// ============================================================
// What:   a plain copy of N floats (reads 4N bytes, writes 4N bytes).
// Memory optimization: none — it shows the GB/s the memory system delivers.
// Why it is here: a reduction only READS 4N bytes. Compare GB/s, not time:
//   a reduction near the memcpy GB/s is at the hardware limit.
//   (Reads alone can go a little faster than a copy, so >100% of the copy
//   is possible; % of theoretical peak is the honest number.)
// Use when: always, as the ceiling line of every memory-bound benchmark.


// ============================================================
// 1. NAIVE: ONE atomicAdd PER ELEMENT
// ============================================================
// What:   every thread does atomicAdd(out, in[i]). One kernel, 3 lines.
// Memory optimization: reads are coalesced, but all N atomics hit the SAME
//   address. The L2 atomic unit serializes them: N one-at-a-time updates.
// Use when: never for big N. Fine when only a few threads add (e.g. one
//   atomic per BLOCK, see strategy 10).
// Why it is here: it is the "obvious" parallel version, and it is often
//   SLOWER than a single CPU core. It shows why reductions need a tree.
//
// Advantages:
//   - Simplest possible code; works for any N; single kernel.
// Disadvantages:
//   - Serialized: time grows with N regardless of how many SMs you have.
//   - Not deterministic: atomic order changes every run -> different bits.
//   - Long sequential FP32 sum -> the worst rounding error of all strategies.
//   - Needs *out = 0 before every launch (an extra memset).

__global__ void reduce_atomic_naive(const float* __restrict__ in, float* __restrict__ out, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, in[i]);
}


// ============================================================
// 2. SHARED-MEMORY TREE, INTERLEAVED ADDRESSING (divergent)
// ============================================================
// What:   each block loads BLOCK elements into shared memory, then reduces them
//   with a tree: at step s, thread tid adds s[tid + s] if tid % (2s) == 0.
//   The block writes its sum to partial[blockIdx.x]; the host launches the
//   same kernel again on the partials until one value is left (multi-pass).
// Memory optimization: global reads coalesced and read ONCE; all combining
//   happens in shared memory (~100x lower latency than DRAM).
// Use when: never in production — it is the first step of the learning ladder.
// Why slow: tid % (2s) == 0 selects threads 0,2,4,... then 0,4,8,...
//   Inside every warp, active and idle lanes are mixed -> WARP DIVERGENCE:
//   all 8 warps stay busy at every step even when most lanes do nothing.
//   The % operator is also expensive.
//
// Advantages:
//   - Correct tree; deterministic (fixed order); ~log2(256) = 8 steps per block.
// Disadvantages:
//   - Divergence + modulo; half the threads idle from the first step.
//   - Multi-pass: 3 kernel launches for N = 16M (16M -> 65536 -> 256 -> 1).

__global__ void __launch_bounds__(BLOCK)reduce_interleaved_divergent(const float* __restrict__ in, float* __restrict__ out, int n)
{
    __shared__ float s[BLOCK];
    const int tid = threadIdx.x;                    // number if threads inside block
    const int i   = blockIdx.x * BLOCK + tid;       // global index (wgich element the threead will read)

    s[tid] = (i < n) ? in[i] : 0.0f;
    __syncthreads();

    for (int stride = 1; stride < BLOCK; stride *= 2) {
        if (tid % (2 * stride) == 0)
            s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}


// ============================================================
// 3. INTERLEAVED, STRIDED INDEX (no divergence, bank conflicts)
// ============================================================
// What:   same tree, but thread tid works on index = 2 * stride * tid.
//   Now the ACTIVE threads are contiguous (0,1,2,...), so whole warps are
//   either fully active or fully idle -> no divergence inside a warp.
// Memory optimization: same as 2, plus no divergence.
// Use when: never — it trades one problem for another.
// Why still slow: at stride s, thread tid touches s[2*s*tid]. For s = 16 the
//   32 lanes of a warp hit addresses 0, 32, 64, ... -> ALL IN BANK 0.
//   Shared memory has 32 banks; same bank = serialized -> BANK CONFLICTS
//   (up to 32-way), and they get worse as stride grows.
//
// Advantages:
//   - No divergence, no modulo; deterministic.
// Disadvantages:
//   - Heavy shared-memory bank conflicts.
//   - Still multi-pass; still half the threads idle at step 1.

__global__ void __launch_bounds__(BLOCK)
reduce_interleaved_strided(const float* __restrict__ in, float* __restrict__ out, int n)
{
    __shared__ float s[BLOCK];
    const int tid = threadIdx.x;
    const int i   = blockIdx.x * BLOCK + tid;

    s[tid] = (i < n) ? in[i] : 0.0f;
    __syncthreads();

    for (int stride = 1; stride < BLOCK; stride *= 2) {
        const int index = 2 * stride * tid;
        if (index < BLOCK)
            s[index] += s[index + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}


// ============================================================
// 4. SEQUENTIAL ADDRESSING
// ============================================================
// What:   reverse the loop: stride starts at BLOCK/2 and halves each step.
//   Thread tid adds s[tid + stride] into s[tid] if tid < stride.
//      step 1: threads 0..127 add s[128..255]
//      step 2: threads 0..63  add s[64..127]   ... and so on.
// Memory optimization: consecutive lanes touch consecutive words -> every lane
//   in a different bank -> NO BANK CONFLICTS. Active threads are contiguous
//   -> NO DIVERGENCE (until the last warp, which is unavoidable).
// Use when: this is the correct basic shared-memory tree; the shape every
//   later strategy keeps.
// Why: fixes both problems of 2 and 3 with a one-line change of the loop.
//
// Advantages:
//   - Conflict-free and divergence-free; deterministic; easy to read.
// Disadvantages:
//   - Half the threads are idle on the FIRST step (they only loaded).
//   - One __syncthreads per step, even when only one warp is still working.
//   - Still multi-pass.

__global__ void __launch_bounds__(BLOCK)
reduce_sequential(const float* __restrict__ in, float* __restrict__ out, int n)
{
    __shared__ float s[BLOCK];
    const int tid = threadIdx.x;
    const int i   = blockIdx.x * BLOCK + tid;

    s[tid] = (i < n) ? in[i] : 0.0f;
    __syncthreads();

    for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}


// ============================================================
// 5. FIRST ADD DURING LOAD (2 elements per thread)
// ============================================================
// What:   each block covers 2 * BLOCK elements: every thread loads in[i] and
//   in[i + BLOCK] and adds them BEFORE writing to shared memory.
// Memory optimization: both loads are coalesced (two contiguous BLOCK-wide
//   chunks); half as many blocks -> half the shared-memory tree work per
//   element; two independent loads in flight per thread (more MLP).
// Use when: the step between "tree" and "many elements per thread" (8).
// Why: in strategy 4, half the threads did nothing after loading. Now every
//   thread does useful work before the tree starts.
//
// Advantages:
//   - ~2x less tree overhead per element; half the blocks; deterministic.
// Disadvantages:
//   - Still one __syncthreads per tree step; still multi-pass.

__global__ void __launch_bounds__(BLOCK)
reduce_first_add(const float* __restrict__ in, float* __restrict__ out, int n)
{
    __shared__ float s[BLOCK];
    const int tid = threadIdx.x;
    const int i   = blockIdx.x * (2 * BLOCK) + tid;

    float v = (i < n) ? in[i] : 0.0f;
    if (i + BLOCK < n) v += in[i + BLOCK];
    s[tid] = v;
    __syncthreads();

    for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}


// ============================================================
// 6. UNROLL THE LAST WARP (Volta-safe)
// ============================================================
// What:   run the __syncthreads loop only while stride > 32. When 64 values are
//   left, ONE warp finishes them alone: 6 steps (32,16,8,4,2,1) with no
//   block-wide barrier.
// Memory optimization: same traffic as 5, but 6 fewer __syncthreads per block
//   and the 7 idle warps can leave early.
// Use when: you must use shared memory for the last steps (old code, or a
//   data type that has no shuffle). Otherwise prefer shuffles (strategy 7).
// Why __syncwarp: the classic version (Harris 2007) used a `volatile` pointer
//   and NO synchronization, assuming the 32 lanes always run in lock-step.
//   Since Volta (independent thread scheduling) that assumption is FALSE and
//   the old code is a race. The correct form reads, __syncwarp(), writes,
//   __syncwarp() at every step.
//
// Advantages:
//   - Fewer block barriers; deterministic.
// Disadvantages:
//   - Easy to get wrong (the famous volatile bug); needs BLOCK >= 64.
//   - Still goes through shared memory at every step; still multi-pass.

__global__ void __launch_bounds__(BLOCK)
reduce_unroll_last_warp(const float* __restrict__ in, float* __restrict__ out, int n)
{
    __shared__ float s[BLOCK];
    const int tid = threadIdx.x;
    const int i   = blockIdx.x * (2 * BLOCK) + tid;

    float v = (i < n) ? in[i] : 0.0f;
    if (i + BLOCK < n) v += in[i + BLOCK];
    s[tid] = v;
    __syncthreads();

    for (int stride = BLOCK / 2; stride > 32; stride >>= 1) {
        if (tid < stride)
            s[tid] += s[tid + stride];
        __syncthreads();
    }

    if (tid < 32) {                        // the last warp: 64 values -> 1
        float x = s[tid];
        #pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) {
            x += s[tid + offset];
            __syncwarp();                  // everyone has READ before anyone WRITES
            s[tid] = x;
            __syncwarp();                  // everyone has WRITTEN before the next read
        }
        if (tid == 0) out[blockIdx.x] = x;
    }
}


// ============================================================
// 7. WARP SHUFFLE (__shfl_down_sync)
// ============================================================
// What:   load 2 elements per thread (as in 5), then block_reduce_sum():
//   each warp reduces its 32 values in registers with shuffles, 8 warp sums go
//   through shared memory once, and warp 0 shuffles them to one value.
// Memory optimization: shared memory traffic drops from ~BLOCK writes + reads
//   per level to 8 floats total; ONE __syncthreads instead of eight.
// Use when: the default way to combine values inside a block on any GPU
//   since Kepler. Every later strategy uses it.
// Why: registers are faster than shared memory, shuffles need no barrier,
//   and there are no bank conflicts to think about.
//
// Advantages:
//   - Fastest in-block combine; short code; deterministic.
// Disadvantages:
//   - Still multi-pass and still only 2 elements per thread: the tree is no
//     longer the bottleneck, the NUMBER OF BLOCKS and LAUNCHES is.

__global__ void __launch_bounds__(BLOCK)
reduce_shuffle(const float* __restrict__ in, float* __restrict__ out, int n)
{
    const int i = blockIdx.x * (2 * BLOCK) + threadIdx.x;

    float v = (i < n) ? in[i] : 0.0f;
    if (i + BLOCK < n) v += in[i + BLOCK];

    v = block_reduce_sum(v);
    if (threadIdx.x == 0) out[blockIdx.x] = v;
}


// ============================================================
// 8. GRID-STRIDE: MANY ELEMENTS PER THREAD (2 kernels, deterministic)
// ============================================================
// What:   launch only enough blocks to FILL the GPU (occupancy API), not N/BLOCK.
//   Each thread runs a grid-stride loop and sums hundreds of elements into ONE
//   register; then one block_reduce_sum per block -> G partials. A second
//   launch with ONE block reduces the G partials to the final value.
// Memory optimization: the read is a perfectly coalesced stream (like a Map);
//   the tree runs G times instead of N/512 times (G ~ a few hundred blocks
//   vs 32768) -> the combine cost almost disappears. Exactly 2 launches.
// Use when: the default design for a full-array reduction ("algorithm
//   cascading": sequential sum per thread + parallel tree across threads).
// Why: the sequential part is free (it hides under memory latency), the tree
//   part is expensive (barriers, shuffles). So do as much as possible
//   sequentially and only the last step as a tree.
//
// Advantages:
//   - Near bandwidth limit; deterministic (fixed G, fixed order); 2 launches
//     no matter how big N is; same kernel does both passes.
// Disadvantages:
//   - Result depends on G: a different GPU gives different (but stable) bits.
//   - The add chain in each thread is serial: needs enough threads/loads in
//     flight to hide latency (occupancy-sized grid gives that).

__global__ void __launch_bounds__(BLOCK)
reduce_grid_stride(const float* __restrict__ in, float* __restrict__ out, int n)
{
    const int stride = BLOCK * gridDim.x;
    float sum = 0.0f;
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += stride)
        sum += in[i];

    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) out[blockIdx.x] = sum;
}


// ============================================================
// 9. float4 LOADS + GRID-STRIDE (2 kernels)
// ============================================================
// What:   like 8, but each load is a float4 (16 bytes). The 0..3 leftover
//   elements are added by the first threads of the grid (scalar tail).
//   Two accumulators break the serial add chain in half.
// Memory optimization: 4x fewer load instructions; each warp load is 512
//   contiguous bytes; more bytes in flight per thread (Little's law).
// Use when: input is 16-byte aligned (checked on the host), FP32 data, and
//   strategy 8 is not yet at the bandwidth limit (common on big GPUs).
// Why: a reduction is a pure read stream; float4 is the cheapest way to keep
//   more bytes in flight without more threads.
//
// Advantages:
//   - Fewer instructions, more memory-level parallelism; deterministic.
// Disadvantages:
//   - Needs alignment + a tail; on small GPUs (T4) it is often equal to 8.

__global__ void __launch_bounds__(BLOCK)
reduce_float4(const float* __restrict__ in, float* __restrict__ out, int n)
{
    const float4* in4   = reinterpret_cast<const float4*>(in);
    const int     count = n / 4;
    const int     tid   = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    float s0 = 0.0f, s1 = 0.0f;                        // two independent chains
    for (int v = tid; v < count; v += stride) {
        const float4 x = in4[v];
        s0 += x.x + x.y;
        s1 += x.z + x.w;
    }
    const int t = count * 4 + tid;                     // scalar tail: 0..3 elements
    if (t < n) s0 += in[t];

    float sum = block_reduce_sum(s0 + s1);
    if (threadIdx.x == 0) out[blockIdx.x] = sum;
}


// ============================================================
// 10. SINGLE PASS: BLOCK RESULT + atomicAdd (NOT deterministic)
// ============================================================
// What:   the float4 grid-stride kernel of 9, but each block adds its sum
//   straight into *out with ONE atomicAdd. No second kernel.
// Memory optimization: G atomics instead of N (strategy 1): a few hundred
//   atomics are free. No partials array, no second launch.
// Use when: you need one launch (e.g. inside a fused kernel, or many small
//   reductions where launch overhead dominates) and bit-exact repeatability
//   does not matter.
// Why not always: blocks finish in a random order, so the final adds happen
//   in a random order -> the last bits change from run to run. Training
//   reproducibility, unit tests and debugging all suffer from that.
//
// Advantages:
//   - One kernel; simplest fast version; no extra buffer.
// Disadvantages:
//   - NOT deterministic; *out must be zeroed first (memset, or the caller).

__global__ void __launch_bounds__(BLOCK)
reduce_atomic_block(const float* __restrict__ in, float* __restrict__ out, int n)
{
    const float4* in4    = reinterpret_cast<const float4*>(in);
    const int     count  = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    float s0 = 0.0f, s1 = 0.0f;
    for (int v = tid; v < count; v += stride) {
        const float4 x = in4[v];
        s0 += x.x + x.y;
        s1 += x.z + x.w;
    }
    const int t = count * 4 + tid;
    if (t < n) s0 += in[t];

    float sum = block_reduce_sum(s0 + s1);
    if (threadIdx.x == 0) atomicAdd(out, sum);         // one atomic per block
}


// ============================================================
// 11. SINGLE PASS: LAST-BLOCK-DONE (deterministic)
// ============================================================
// What:   every block writes its partial, then increments a global counter.
//   The block that sees "I am the last one" reduces all G partials (in fixed
//   order) and writes the final value. One kernel, fixed order.
// Memory optimization: same reads as 9; G partial writes + G reads by the
//   last block (tiny); no second launch.
// Use when: you want ONE launch AND deterministic bits (libraries, training
//   frameworks, CUDA Graph nodes).
// Why __threadfence: block A writes partial[A] then increments the counter.
//   Without the fence, the last block could see the counter update BEFORE the
//   partial value is visible in global memory, and read a stale partial.
//   __threadfence() makes the partial visible device-wide before the atomic.
//   The last block reads partials through a volatile pointer (bypasses L1).
//   It also resets the counter to 0 so the next launch works.
//
// Advantages:
//   - One kernel + deterministic.
// Disadvantages:
//   - Subtle memory-ordering code; needs a global counter and partial buffer;
//     two kernels running on the same counter at once would break it.

__device__ unsigned int g_blocks_done = 0;

__global__ void __launch_bounds__(BLOCK)
reduce_last_block(const float* __restrict__ in, float* __restrict__ partial,
                  float* __restrict__ out, int n)
{
    const float4* in4    = reinterpret_cast<const float4*>(in);
    const int     count  = n / 4;
    const int     tid    = blockIdx.x * BLOCK + threadIdx.x;
    const int     stride = BLOCK * gridDim.x;

    float s0 = 0.0f, s1 = 0.0f;
    for (int v = tid; v < count; v += stride) {
        const float4 x = in4[v];
        s0 += x.x + x.y;
        s1 += x.z + x.w;
    }
    const int t = count * 4 + tid;
    if (t < n) s0 += in[t];

    float sum = block_reduce_sum(s0 + s1);

    __shared__ bool is_last;
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = sum;
        __threadfence();                                        // publish partial first
        const unsigned done = atomicAdd(&g_blocks_done, 1u);
        is_last = (done == gridDim.x - 1);
    }
    __syncthreads();

    if (is_last) {                                              // block-uniform branch
        const volatile float* p = partial;
        float v = 0.0f;
        for (int b = threadIdx.x; b < (int)gridDim.x; b += BLOCK)
            v += p[b];
        v = block_reduce_sum(v);
        if (threadIdx.x == 0) {
            out[0] = v;
            g_blocks_done = 0;                                  // ready for the next launch
        }
    }
}


// ============================================================
// 12. CUB  cub::DeviceReduce::Sum
// ============================================================
// What:   NVIDIA's library reduction (ships with the CUDA toolkit).
//   Call once with a null buffer to get the temp size, allocate, call again.
// Memory optimization: everything above, tuned per architecture: vectorized
//   loads, many items per thread, shuffles, and a deterministic 2-pass plan.
// Use when: in real code, ALWAYS start here. Write your own only when you
//   must FUSE the reduction with other work (softmax, layernorm, loss...).
// Why it is here: it is the bar. If your kernel matches CUB, you understand
//   reductions; if it beats CUB, check your validation.
//
// Advantages:
//   - Tuned, tested, deterministic, any type and operator, stream-aware.
// Disadvantages:
//   - Cannot be fused with your own element-wise work inside the same kernel
//     (use cub::BlockReduce inside your kernel for that).
//   - Needs a temp buffer.


// ============================================================
// 13. FP16 INPUT (half2), FP32 ACCUMULATION
// ============================================================
// What:   the input is stored in FP16 (2 bytes per element). Each thread loads
//   half2 (2 values), converts to float, and accumulates in FP32. Partials are
//   FP32 and finished by reduce_grid_stride (as in strategy 8).
// Memory optimization: HALF THE BYTES -> ~2x faster on a bandwidth-bound read.
// Use when: activations / gradients already live in FP16/BF16 (mixed-precision
//   training and inference). The same code works for BF16 (__nv_bfloat162).
// Why accumulate in FP32: FP16 has 11 bits of precision and a max of 65504.
//   Summing 16M values in FP16 overflows to inf (and loses all small values
//   long before that). Rule: STORE in low precision, ACCUMULATE in FP32.
//
// Advantages:
//   - 2x fewer bytes; same accuracy as FP32 accumulation of the FP16 data.
// Disadvantages:
//   - The input itself has lost precision (that is the price of FP16 storage).
//   - Needs 4-byte alignment for half2 and an odd-N tail.

__global__ void __launch_bounds__(BLOCK)
reduce_half2(const __half* __restrict__ in, float* __restrict__ out, int n)
{
    const __half2* in2   = reinterpret_cast<const __half2*>(in);
    const int      pairs = n / 2;
    const int      tid   = blockIdx.x * BLOCK + threadIdx.x;
    const int      stride = BLOCK * gridDim.x;

    float sum = 0.0f;
    for (int v = tid; v < pairs; v += stride) {
        const float2 f = __half22float2(in2[v]);
        sum += f.x + f.y;
    }
    if (tid == 0 && (n & 1)) sum += __half2float(in[n - 1]);   // odd tail

    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) out[blockIdx.x] = sum;
}


// ============================================================
// HOST HELPERS
// ============================================================

// Uniform values in [0, 1) from a fixed LCG: same data on every run.
static void initialize_data(std::vector<float>& x)
{
    uint32_t state = 12345u;
    for (float& v : x) {
        state = state * 1664525u + 1013904223u;
        v = (state >> 8) * (1.0f / 16777216.0f);
    }
}

static double cpu_sum_double(const std::vector<float>& x)
{
    double s = 0.0;
    for (float v : x) s += v;
    return s;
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
    for (int i = 0; i < 3; ++i) launch();                    // warm-up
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

// Fill a buffer with NaN bytes (0xFF): a kernel that forgets to write its
// result cannot pass validation by reading an old correct value.
static void fill_nan(void* p, size_t bytes)
{
    CUDA_CHECK(cudaMemset(p, 0xFF, bytes));
}

// Multi-pass driver for strategies 2-7: launch the same kernel on its own
// output until one value is left. Ping-pongs between two partial buffers.
// Returns the device pointer that holds the final value.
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

struct Result {
    std::string name;
    float       ms;
    double      bytes;          // bytes read per run
    double      rel_err;        // |gpu - cpu_double| / |cpu_double|
    bool        deterministic;  // same bits on every repeated run?
    bool        ok;
};

// A variant runs one full reduction and returns where the result lives.
struct Variant {
    const char* name;
    bool        needs_align16;
    int         iterations;
    std::function<const float*()> run;
};


// ============================================================
// MAIN
// ============================================================

int main()
{
    const int    N          = (1 << 24) + 3;       // not a multiple of 4: exercises tails
    const int    ITERATIONS = 100;
    const double TOLERANCE  = 1e-3;                // loose on purpose: strategy 1 (one long FP32 chain) is the worst

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);     // may be 0 on some systems
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    const int G_GS   = occupancy_grid(reduce_grid_stride,  numSMs);
    const int G_F4   = occupancy_grid(reduce_float4,       numSMs);
    const int G_ATOM = occupancy_grid(reduce_atomic_block, numSMs);
    const int G_LAST = occupancy_grid(reduce_last_block,   numSMs);
    const int G_HALF = occupancy_grid(reduce_half2,        numSMs);

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("N = %d floats (N %% 4 = %d), BLOCK = %d, grid-stride grid = %d blocks\n\n",
                N, N % 4, BLOCK, G_GS);

    // ---------------- Buffers ----------------
    std::vector<float> h_in(N);
    initialize_data(h_in);
    const double ref = cpu_sum_double(h_in);

    const int maxPartials = std::max({(N + BLOCK - 1) / BLOCK, G_GS, G_F4, G_ATOM, G_LAST, G_HALF});

    float *d_in = nullptr, *d_copy = nullptr, *d_bufA = nullptr, *d_bufB = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in,   N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_copy, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bufA, maxPartials * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bufB, maxPartials * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out,  sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    const bool aligned = is_aligned16(d_in);

    // CUB temp storage (query size, then allocate once — never inside the timing loop)
    void*  d_cub_temp = nullptr;
    size_t cub_bytes  = 0;
    CUDA_CHECK(cub::DeviceReduce::Sum(d_cub_temp, cub_bytes, d_in, d_out, N));
    CUDA_CHECK(cudaMalloc(&d_cub_temp, cub_bytes));

    std::vector<Variant> variants = {
        {"1. Naive atomicAdd per element", false, 3, [&]() -> const float* {
            CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(float)));
            reduce_atomic_naive<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(d_in, d_out, N);
            return d_out; }},
        {"2. Tree, interleaved (divergent)", false, ITERATIONS, [&]() {
            return reduce_multipass(reduce_interleaved_divergent, BLOCK, d_in, N, d_bufA, d_bufB); }},
        {"3. Tree, strided index (conflicts)", false, ITERATIONS, [&]() {
            return reduce_multipass(reduce_interleaved_strided, BLOCK, d_in, N, d_bufA, d_bufB); }},
        {"4. Tree, sequential addressing", false, ITERATIONS, [&]() {
            return reduce_multipass(reduce_sequential, BLOCK, d_in, N, d_bufA, d_bufB); }},
        {"5. First add during load", false, ITERATIONS, [&]() {
            return reduce_multipass(reduce_first_add, 2 * BLOCK, d_in, N, d_bufA, d_bufB); }},
        {"6. Unroll last warp (__syncwarp)", false, ITERATIONS, [&]() {
            return reduce_multipass(reduce_unroll_last_warp, 2 * BLOCK, d_in, N, d_bufA, d_bufB); }},
        {"7. Warp shuffle", false, ITERATIONS, [&]() {
            return reduce_multipass(reduce_shuffle, 2 * BLOCK, d_in, N, d_bufA, d_bufB); }},
        {"8. Grid-stride, 2 kernels", false, ITERATIONS, [&]() -> const float* {
            reduce_grid_stride<<<G_GS, BLOCK>>>(d_in, d_bufA, N);
            reduce_grid_stride<<<1, BLOCK>>>(d_bufA, d_out, G_GS);
            return d_out; }},
        {"9. float4 + grid-stride, 2 kernels", true, ITERATIONS, [&]() -> const float* {
            reduce_float4<<<G_F4, BLOCK>>>(d_in, d_bufA, N);
            reduce_grid_stride<<<1, BLOCK>>>(d_bufA, d_out, G_F4);
            return d_out; }},
        {"10. Single pass + atomicAdd", true, ITERATIONS, [&]() -> const float* {
            CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(float)));
            reduce_atomic_block<<<G_ATOM, BLOCK>>>(d_in, d_out, N);
            return d_out; }},
        {"11. Single pass, last-block-done", true, ITERATIONS, [&]() -> const float* {
            reduce_last_block<<<G_LAST, BLOCK>>>(d_in, d_bufA, d_out, N);
            return d_out; }},
        {"12. CUB DeviceReduce::Sum", false, ITERATIONS, [&]() -> const float* {
            CUDA_CHECK(cub::DeviceReduce::Sum(d_cub_temp, cub_bytes, d_in, d_out, N));
            return d_out; }},
    };

    std::vector<Result> results;
    const double fp32Bytes = 4.0 * N;

    // ---------------- 0. Bandwidth reference ----------------
    {
        const float ms = benchmark([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_copy, d_in, N * sizeof(float), cudaMemcpyDeviceToDevice));
        }, ITERATIONS);
        results.push_back({"0. Bandwidth reference (memcpy D2D)", ms, 8.0 * N, 0.0, true, true});
    }

    // ---------------- 1-12. FP32 variants ----------------
    for (const Variant& v : variants) {
        if (v.needs_align16 && !aligned) {
            std::printf("skip %s: input not 16-byte aligned\n", v.name);
            continue;
        }
        // Validation run: poison every output buffer first.
        fill_nan(d_out,  sizeof(float));
        fill_nan(d_bufA, maxPartials * sizeof(float));
        fill_nan(d_bufB, maxPartials * sizeof(float));
        const float* d_res = v.run();
        CUDA_KERNEL_CHECK();
        float first = 0.0f;
        CUDA_CHECK(cudaMemcpy(&first, d_res, sizeof(float), cudaMemcpyDeviceToHost));

        // Determinism: 5 more runs must give exactly the same bits.
        bool same = true;
        for (int r = 0; r < 5; ++r) {
            const float* d_again = v.run();
            CUDA_KERNEL_CHECK();
            float again = 0.0f;
            CUDA_CHECK(cudaMemcpy(&again, d_again, sizeof(float), cudaMemcpyDeviceToHost));
            same = same && (float_bits(again) == float_bits(first));
        }

        const double err = std::fabs((double)first - ref) / std::fabs(ref);
        const bool   ok  = std::isfinite(first) && err < TOLERANCE;
        const float  ms  = benchmark([&]() { v.run(); }, v.iterations);
        results.push_back({v.name, ms, fp32Bytes, err, same, ok});
    }

    // ---------------- 13. FP16 input, FP32 accumulation ----------------
    {
        std::vector<__half> h_half(N);
        double ref_half = 0.0;                       // exact sum of the FP16-rounded data
        for (int i = 0; i < N; ++i) {
            h_half[i] = __float2half(h_in[i]);
            ref_half += __half2float(h_half[i]);
        }
        __half* d_half = nullptr;
        CUDA_CHECK(cudaMalloc(&d_half, N * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(d_half, h_half.data(), N * sizeof(__half), cudaMemcpyHostToDevice));

        auto run = [&]() {
            reduce_half2<<<G_HALF, BLOCK>>>(d_half, d_bufA, N);
            reduce_grid_stride<<<1, BLOCK>>>(d_bufA, d_out, G_HALF);
        };
        fill_nan(d_out, sizeof(float));
        fill_nan(d_bufA, maxPartials * sizeof(float));
        run();
        CUDA_KERNEL_CHECK();
        float first = 0.0f;
        CUDA_CHECK(cudaMemcpy(&first, d_out, sizeof(float), cudaMemcpyDeviceToHost));
        bool same = true;
        for (int r = 0; r < 5; ++r) {
            run();
            float again = 0.0f;
            CUDA_CHECK(cudaMemcpy(&again, d_out, sizeof(float), cudaMemcpyDeviceToHost));
            same = same && (float_bits(again) == float_bits(first));
        }
        const double err = std::fabs((double)first - ref_half) / std::fabs(ref_half);
        const bool   ok  = std::isfinite(first) && err < TOLERANCE;
        results.push_back({"13. FP16 input, FP32 accumulate", benchmark(run, ITERATIONS),
                           2.0 * N, err, same, ok});
        CUDA_CHECK(cudaFree(d_half));
    }

    // ---------------- Results table ----------------
    float naive_ms = 0.0f;
    for (const Result& r : results) if (r.name.rfind("1. ", 0) == 0) naive_ms = r.ms;

    std::printf("%-38s %9s %8s %7s %9s %9s %6s  %s\n",
                "Strategy", "ms", "GB/s", "%peak", "vs naive", "rel err", "same", "check");
    std::printf("%s\n", std::string(102, '-').c_str());
    bool all_ok = true;
    for (const Result& r : results) {
        const double gbs = r.bytes / (r.ms * 1e-3) / 1e9;
        const double pct = peakGBs > 0.0 ? 100.0 * gbs / peakGBs : 0.0;
        std::printf("%-38s %9.4f %8.1f %6.1f%% %8.1fx %9.1e %6s  %s\n",
                    r.name.c_str(), r.ms, gbs, pct,
                    naive_ms > 0.0f ? naive_ms / r.ms : 0.0, r.rel_err,
                    r.deterministic ? "yes" : "NO", r.ok ? "OK" : "FAIL");
        all_ok = all_ok && r.ok;
    }
    std::printf("\nCPU double reference sum = %.6f\n", ref);
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_cub_temp));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_copy));
    CUDA_CHECK(cudaFree(d_bufA));
    CUDA_CHECK(cudaFree(d_bufB));
    CUDA_CHECK(cudaFree(d_out));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SUM REDUCTION
// ============================================================================
//
//  #  | Strategy              | What it fixes                  | Memory optimization                  | Launches | Determ. | Use when
//  ---+-----------------------+--------------------------------+--------------------------------------+----------+---------+-------------------------------
//  0  | memcpy reference      | —                              | — (GB/s ceiling)                     | 1        | —       | always, as the bar
//  1  | atomic per element    | —                              | coalesced reads, N serialized atomics| 1        | NO      | never (only to see why not)
//  2  | tree, tid % 2s        | N steps -> log N steps         | shared memory combine                | 3        | yes     | learning only
//  3  | tree, index 2*s*tid   | warp divergence                | contiguous active threads            | 3        | yes     | learning only
//  4  | sequential addressing | bank conflicts                 | conflict-free shared access          | 3        | yes     | basic shared-memory tree
//  5  | first add during load | idle threads at step 1         | 2 loads in flight, half the blocks   | 3        | yes     | step toward 8
//  6  | unroll last warp      | barriers for the last 6 steps  | 6 fewer __syncthreads                | 3        | yes     | no shuffle available
//  7  | warp shuffle          | shared-memory traffic per step | registers only, 1 barrier per block  | 3        | yes     | in-block combine, always
//  8  | grid-stride, 2 kernels| too many blocks/trees/launches | pure coalesced stream, G trees only  | 2        | yes*    | DEFAULT full-array reduction
//  9  | float4 + grid-stride  | instructions per byte          | 16-byte loads, more bytes in flight  | 2        | yes*    | aligned FP32, big GPUs
//  10 | single pass + atomic  | second launch                  | G atomics instead of N               | 1        | NO      | 1 launch, bits don't matter
//  11 | last-block-done       | second launch, keeps determ.   | __threadfence + counter              | 1        | yes*    | 1 launch AND same bits
//  12 | CUB                   | everything, tuned per arch     | all of the above                     | 2        | yes     | real code: start here
//  13 | FP16 in, FP32 accum   | bytes per element              | 2 bytes instead of 4                 | 2        | yes*    | data already FP16/BF16
//
//  * deterministic on one GPU with a fixed grid; a different GPU (different G)
//    gives different but stable bits.
//
//  Expected shape of the results (not measured here — run it and compare):
//    - 1 is by far the slowest (serialized atomics); often slower than a CPU.
//    - 2 -> 3 -> 4 -> 5 -> 6 -> 7: each step faster; 4 and 5 are the big jumps.
//    - 8 jumps to near the bandwidth limit: the tree was never the real cost,
//      the number of blocks and launches was.
//    - 8, 9, 10, 11, 12 within a few percent of each other on most GPUs:
//      once you read at full bandwidth, the rest is noise.
//    - 13 ~2x faster than 8-12: half the bytes.
//    - rel err: 1 is the worst (one long serial FP32 sum); tree versions are
//      much better because each partial sum stays small.
//
//  THE LESSONS:
//    1. A reduction is a Map-speed READ + a cheap COMBINE. Make the read a
//       coalesced stream (grid-stride, float4) and the combine tiny
//       (sequential sum per thread, shuffles per block, 1-2 launches).
//    2. Do as much as possible sequentially in registers; use the tree only
//       for the last log2(threads) levels.
//    3. Atomics are fine per BLOCK, terrible per ELEMENT.
//    4. Float sums depend on order: test with a tolerance, and decide
//       consciously whether you need deterministic bits.
//    5. Store in low precision, accumulate in FP32.
// ============================================================================
