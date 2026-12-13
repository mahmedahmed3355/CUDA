// ============================================================================
//  LINEAR RECURRENCE / SELECTIVE SCAN (MAMBA) — OPTIMIZATION STRATEGIES
// ============================================================================
//  A linear recurrence:   h_t = a_t * h_{t-1} + b_t          (h_{-1} = 0)
//  looks sequential, but it is a SCAN with the operator on pairs (a, b):
//
//      (a1, b1) . (a2, b2) = (a1 * a2,  a2 * b1 + b2)          identity (1, 0)
//      ^ earlier    ^ later
//
//  "apply step 1, then step 2": h -> a2 * (a1 * h + b1) + b2. The operator is
//  ASSOCIATIVE but NOT COMMUTATIVE (order matters, like string concatenation
//  in the operators file). After an inclusive scan, h_t = scanned_b_t.
//
//  MAMBA's selective SSM (Mamba-1, one channel d, N = 16 states):
//      dA_t[n]  = exp(delta_t[d] * A[d, n])                   (decay, 0 < dA < 1)
//      dBx_t[n] = delta_t[d] * B_t[n] * x_t[d]                 (input)
//      h_t[n]   = dA_t[n] * h_{t-1}[n] + dBx_t[n]              <- the recurrence
//      y_t[d]   = sum_n C_t[n] * h_t[n] + D[d] * x_t[d]
//  delta, B, C depend on the input ("selective"), so no convolution trick:
//  it has to be a scan. Layouts as in Mamba: x, delta, y: [batch, D, L];
//  B, C: [batch, N, L]; A: [D, N].
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo selective_scan_mamba_optimized.cu -o ssm
//  Run:     ./ssm
//
//  Where it is used: Mamba / Mamba-2 / Jamba / Zamba layers, linear-attention
//  and RNN-style models (RWKV, GLA, RetNet), S4 / S5, exponential moving
//  averages, IIR filters, any "state space" model.
//
//  What is NEW:
//
//    1. A SCAN OVER A NON-COMMUTATIVE PAIR OPERATOR with a carry that is a
//       STATE (h at the chunk end), one independent scan per (channel, n).
//
//    2. TWO KINDS OF PARALLELISM: across channels (batch x D x N independent
//       recurrences) and across TIME (the scan). When batch x D is large, a
//       thread per channel walking the time axis is already parallel enough;
//       when batch x D is small and L is long, only a time-parallel scan
//       fills the GPU.
//
//    3. MAMBA's KERNEL DESIGN (selective_scan_fwd): one block per channel,
//       chunks of THREADS x ITEMS time steps, a loop over the N states;
//       each state: thread-local sequential compose of its ITEMS steps, a
//       block scan of the thread aggregates, a carry per state between
//       chunks; y accumulates C * h in registers across the N states.
//
//    4. CHUNKED SCAN ACROSS BLOCKS (Mamba-2 "state passing"): chunk states
//       -> sequential pass over the chunk states -> recompute the output.
//
//  Strategy list:
//   BASIC
//     1. Thread per channel: walk the time axis, N states in registers (recurrent mode)
//     2. Thread per (channel, state): walk time, reduce y over the 16 states with shuffles
//   ADVANCED
//     3. Block per channel, time-parallel block scan (Mamba design), direct blocked loads, expf
//     4. + coalesced loads through padded shared memory + exp2f with A * log2(e)
//     5. Chunked across blocks: chunk states | state passing | output (3 launches)
//   COMBINED
//     6. One long scalar recurrence (L = 2^24): sequential vs CUB InclusiveScan(LinRecOp)
//     7. Shape sweep: wide (batch x D large) vs long-and-narrow (batch x D small, L long)
//     8. Accuracy: max relative error of every strategy vs a double-precision reference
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

constexpr int N       = 16;                     // SSM states per channel (Mamba default)
constexpr int THREADS = 128;                    // Mamba: kNThreads = 128
constexpr int ITEMS   = 16;                     // Mamba: kNItems = 16
constexpr int CHUNK   = THREADS * ITEMS;        // 2048 time steps per chunk
constexpr int SWARPS  = THREADS / 32;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr float LOG2E = 1.4426950408889634f;


// ============================================================
// THE OPERATOR
// ============================================================

struct P { float a; float b; };                 // the affine map h -> a * h + b

struct LinRecOp {
    __host__ __device__ __forceinline__ P operator()(const P& x, const P& y) const   // x earlier, y later
    {
        return P{x.a * y.a, y.a * x.b + y.b};
    }
};

__host__ __device__ __forceinline__ P p_identity() { return P{1.0f, 0.0f}; }


// ============================================================
// BLOCK SCAN OF P (128 threads = 4 warps)
// ============================================================
// Non-commutative: always combine (earlier, later). Exclusive value = the
// inclusive value of lane - 1 (a shuffle), never "inclusive minus own".

__device__ __forceinline__ P warp_incl_p(P v)
{
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const float a = __shfl_up_sync(FULL_MASK, v.a, d);
        const float b = __shfl_up_sync(FULL_MASK, v.b, d);
        if (lane >= d) v = LinRecOp()(P{a, b}, v);
    }
    return v;
}

__device__ __forceinline__ P block_excl_p(P v, P& total)
{
    __shared__ P ws[SWARPS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const P incl = warp_incl_p(v);
    if (lane == 31) ws[warp] = incl;
    __syncthreads();
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int w = 1; w < SWARPS; ++w) ws[w] = LinRecOp()(ws[w - 1], ws[w]);
    }
    __syncthreads();
    P ex;
    ex.a = __shfl_up_sync(FULL_MASK, incl.a, 1);
    ex.b = __shfl_up_sync(FULL_MASK, incl.b, 1);
    if (lane == 0) ex = p_identity();
    if (warp > 0) ex = LinRecOp()(ws[warp - 1], ex);
    total = ws[SWARPS - 1];
    __syncthreads();
    return ex;
}


// ============================================================
// 1. THREAD PER CHANNEL (recurrent mode)
// ============================================================
// How it works: thread (b, d) walks t = 0..L-1 with h[16] in registers:
//   h[n] = exp(delta*A[d,n]) * h[n] + delta*B[n]*x;  y = sum C[n]*h[n] + D*x.
//   B_t[n], C_t[n] are the same for every d of a batch -> broadcast loads.
// Advantages:
//   - No scan at all, minimal work (exactly L*N updates); perfect when
//     batch x D >= tens of thousands of threads.
// Disadvantages:
//   - Parallelism = batch x D only (long-and-narrow shapes starve the GPU);
//   - With the [batch, D, L] layout, neighboring threads read addresses L
//     floats apart (poor coalescing; the recurrent mode wants [batch, L, D]).

__global__ void ssm_thread_per_channel(const float* __restrict__ x, const float* __restrict__ delta,
                                       const float* __restrict__ A, const float* __restrict__ Bm,
                                       const float* __restrict__ Cm, const float* __restrict__ Dskip,
                                       float* __restrict__ y, int Bt, int D, int L)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Bt * D) return;
    const int b = idx / D, d = idx % D;
    const size_t row = static_cast<size_t>(idx) * L;
    const float* Bb = Bm + static_cast<size_t>(b) * N * L;
    const float* Cb = Cm + static_cast<size_t>(b) * N * L;
    float h[N], an[N];
    #pragma unroll
    for (int n = 0; n < N; ++n) { h[n] = 0.0f; an[n] = A[d * N + n]; }
    const float ds = Dskip[d];
    for (int t = 0; t < L; ++t) {
        const float xv = x[row + t], dv = delta[row + t];
        float acc = 0.0f;
        #pragma unroll
        for (int n = 0; n < N; ++n) {
            h[n] = expf(dv * an[n]) * h[n] + dv * Bb[static_cast<size_t>(n) * L + t] * xv;
            acc += Cb[static_cast<size_t>(n) * L + t] * h[n];
        }
        y[row + t] = acc + ds * xv;
    }
}


// ============================================================
// 2. THREAD PER (CHANNEL, STATE)
// ============================================================
// How it works: 16 consecutive lanes = the 16 states of one channel. Each
//   lane runs ONE recurrence; y_t = sum over the 16 lanes (4 xor-shuffles).
// Advantages: 16x more threads than strategy 1.
// Disadvantages: a 4-step shuffle reduction per time step; still sequential
//   in time; x and delta are loaded by 16 lanes (broadcast, fine).

__global__ void ssm_thread_per_state(const float* __restrict__ x, const float* __restrict__ delta,
                                     const float* __restrict__ A, const float* __restrict__ Bm,
                                     const float* __restrict__ Cm, const float* __restrict__ Dskip,
                                     float* __restrict__ y, int Bt, int D, int L)
{
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx = gid / N, n = gid % N;
    const bool active = idx < Bt * D;                             // keep all lanes for the shuffles
    const int b = active ? idx / D : 0, d = active ? idx % D : 0;
    const size_t row = static_cast<size_t>(active ? idx : 0) * L;
    const float* Bn = Bm + (static_cast<size_t>(b) * N + n) * L;
    const float* Cn = Cm + (static_cast<size_t>(b) * N + n) * L;
    const float an = A[d * N + n], ds = Dskip[d];
    float h = 0.0f;
    for (int t = 0; t < L; ++t) {
        const float xv = x[row + t], dv = delta[row + t];
        h = expf(dv * an) * h + dv * Bn[t] * xv;
        float c = Cn[t] * h;
        #pragma unroll
        for (int o = N / 2; o > 0; o >>= 1) c += __shfl_xor_sync(FULL_MASK, c, o);
        if (active && n == 0) y[row + t] = c + ds * xv;
    }
}


// ============================================================
// 3 / 4 / 5. THE CHUNK KERNEL (Mamba's selective_scan_fwd structure)
// ============================================================
// Per chunk of 2048 time steps (thread i owns steps i*16 .. i*16+15):
//   load x, delta (16 items per thread)
//   for n in 0..15:
//     load B[n], C[n] for the chunk
//     item_k = (exp(delta_k * A[d,n]), delta_k * B_k * x_k)
//     thread aggregate = item_0 . item_1 . ... . item_15  (sequential, registers)
//     block exclusive scan of the aggregates -> my prefix (a_pre, b_pre)
//     h = a_pre * carry[n] + b_pre        (carry = h at the chunk start)
//     walk my 16 items: h = a*h + b;  y_k += C_k * h
//     the LAST thread's final h = carry[n] for the next chunk
//   y_k += D * x_k, store
//
//  STAGED = false: thread i loads src[i*16 + k] directly (each warp access
//    touches 32 lines 64 B apart: poor coalescing).
//  STAGED = true : coalesced STRIPED load into shared memory, padded index
//    l + l/16 (stride 17 -> no bank conflicts), then BLOCKED reads
//    (the BLOCK_LOAD_TRANSPOSE idea from the prefix-sum file).
//  EXP2 = true   : exp(dt*A) = exp2(dt * (A*log2 e)) — one MUFU instruction.
//
//  MODE_FULL   : one block per channel loops over all chunks (strategies 3, 4)
//  MODE_STATES : one block per (channel, chunk), no carry-in: writes the chunk
//                aggregate per state (the affine map of the whole chunk)
//  MODE_OUTPUT : one block per (channel, chunk), carry-in from hin[] (strategy 5)

enum Mode { MODE_FULL = 0, MODE_STATES = 1, MODE_OUTPUT = 2 };

template <bool STAGED>
__device__ __forceinline__ void load_items(const float* __restrict__ src, float (&v)[ITEMS], float* s)
{
    if (STAGED) {
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) { const int l = k * THREADS + threadIdx.x; s[l + (l >> 4)] = src[l]; }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) { const int l = threadIdx.x * ITEMS + k; v[k] = s[l + (l >> 4)]; }
        __syncthreads();
    } else {
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) v[k] = src[threadIdx.x * ITEMS + k];
    }
}

template <bool STAGED>
__device__ __forceinline__ void store_items(float* __restrict__ dst, const float (&v)[ITEMS], float* s)
{
    if (STAGED) {
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) { const int l = threadIdx.x * ITEMS + k; s[l + (l >> 4)] = v[k]; }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) { const int l = k * THREADS + threadIdx.x; dst[l] = s[l + (l >> 4)]; }
        __syncthreads();
    } else {
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) dst[threadIdx.x * ITEMS + k] = v[k];
    }
}

template <bool STAGED, bool EXP2, int MODE>
__global__ void __launch_bounds__(THREADS)
ssm_chunk_scan(const float* __restrict__ x, const float* __restrict__ delta,
               const float* __restrict__ A, const float* __restrict__ Bm,
               const float* __restrict__ Cm, const float* __restrict__ Dskip,
               float* __restrict__ y, int D, int L, P* __restrict__ states, const float* __restrict__ hin)
{
    __shared__ float s_stage[CHUNK + CHUNK / 16];
    __shared__ float s_carry[N];

    const int nchunks = L / CHUNK;
    int bd, c_begin, c_end;
    if (MODE == MODE_FULL) { bd = blockIdx.x; c_begin = 0; c_end = nchunks; }
    else { bd = blockIdx.x / nchunks; c_begin = blockIdx.x % nchunks; c_end = c_begin + 1; }
    const int b = bd / D, d = bd % D;
    const size_t row = static_cast<size_t>(bd) * L;
    const float ds = Dskip[d];

    if (threadIdx.x < N)
        s_carry[threadIdx.x] = (MODE == MODE_OUTPUT) ? hin[(static_cast<size_t>(bd) * nchunks + c_begin) * N + threadIdx.x] : 0.0f;
    __syncthreads();

    for (int c = c_begin; c < c_end; ++c) {
        const int t0 = c * CHUNK;
        float xv[ITEMS], dv[ITEMS], yacc[ITEMS];
        load_items<STAGED>(x + row + t0, xv, s_stage);
        load_items<STAGED>(delta + row + t0, dv, s_stage);
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) yacc[k] = 0.0f;

        #pragma unroll 1
        for (int n = 0; n < N; ++n) {
            const float an = EXP2 ? A[d * N + n] * LOG2E : A[d * N + n];
            const size_t bc = (static_cast<size_t>(b) * N + n) * L + t0;
            float bv[ITEMS];
            load_items<STAGED>(Bm + bc, bv, s_stage);
            P item[ITEMS];
            P agg = p_identity();
            #pragma unroll
            for (int k = 0; k < ITEMS; ++k) {
                const float dA = EXP2 ? exp2f(dv[k] * an) : expf(dv[k] * an);
                item[k] = P{dA, dv[k] * bv[k] * xv[k]};
                agg = LinRecOp()(agg, item[k]);
            }
            P total;
            const P ex = block_excl_p(agg, total);
            if (MODE == MODE_STATES) {
                if (threadIdx.x == 0) states[(static_cast<size_t>(bd) * nchunks + c) * N + n] = total;
                continue;                                         // uniform: no output in this mode
            }
            float cv[ITEMS];
            load_items<STAGED>(Cm + bc, cv, s_stage);
            const float h0 = s_carry[n];
            __syncthreads();                                      // everyone read the carry before it changes
            float h = ex.a * h0 + ex.b;
            #pragma unroll
            for (int k = 0; k < ITEMS; ++k) {
                h = item[k].a * h + item[k].b;
                yacc[k] += cv[k] * h;
            }
            if (threadIdx.x == THREADS - 1) s_carry[n] = h;       // h at the chunk end
        }
        if (MODE != MODE_STATES) {
            #pragma unroll
            for (int k = 0; k < ITEMS; ++k) yacc[k] += ds * xv[k];
            store_items<STAGED>(y + row + t0, yacc, s_stage);
        }
        __syncthreads();
    }
}

// Strategy 5, phase 2: one thread per (channel, state) walks the chunk
// aggregates: hin[chunk] = h at the chunk start; h = a * h + b.
__global__ void ssm_state_passing(const P* __restrict__ states, int BD, int nchunks, float* __restrict__ hin)
{
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= BD * N) return;
    const int bd = gid / N, n = gid % N;
    float h = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        const size_t q = (static_cast<size_t>(bd) * nchunks + c) * N + n;
        hin[q] = h;
        const P s = states[q];
        h = s.a * h + s.b;
    }
}


// ============================================================
// 6. ONE LONG SCALAR RECURRENCE
// ============================================================
// (a) one thread: h = a_t * h + b_t for t = 0..L-1.
// (b) CUB InclusiveScan over P with LinRecOp: h_t = result_t.b (h_{-1} = 0).
//     CUB's decoupled look-back works for any associative operator,
//     commutative or not.

__global__ void linrec_sequential(const P* __restrict__ in, float* __restrict__ h_out, int L)
{
    float h = 0.0f;
    for (int t = 0; t < L; ++t) { h = in[t].a * h + in[t].b; h_out[t] = h; }
}


// ============================================================
// HOST: DATA, REFERENCE, TIMING
// ============================================================

struct Shape { const char* name; int Bt, D, L; };

struct Problem {
    std::vector<float> x, delta, A, B, C, Dskip, ref;
};

static uint32_t g_seed = 12345u;
static float frand() { g_seed = g_seed * 1664525u + 1013904223u; return (g_seed >> 8) * (1.0f / 16777216.0f); }

static Problem make_problem(const Shape& s)
{
    Problem p;
    const size_t BDL = static_cast<size_t>(s.Bt) * s.D * s.L, BNL = static_cast<size_t>(s.Bt) * N * s.L;
    p.x.resize(BDL); p.delta.resize(BDL); p.B.resize(BNL); p.C.resize(BNL);
    p.A.resize(static_cast<size_t>(s.D) * N); p.Dskip.resize(s.D); p.ref.resize(BDL);
    for (auto& v : p.x) v = 2.0f * frand() - 1.0f;
    for (auto& v : p.delta) v = 0.001f + 0.099f * frand();       // softplus(dt) range
    for (auto& v : p.B) v = 2.0f * frand() - 1.0f;
    for (auto& v : p.C) v = 2.0f * frand() - 1.0f;
    for (int d = 0; d < s.D; ++d) { for (int n = 0; n < N; ++n) p.A[d * N + n] = -(n + 1.0f); p.Dskip[d] = 1.0f; }  // S4D-real init

    for (int b = 0; b < s.Bt; ++b)
        for (int d = 0; d < s.D; ++d) {
            const size_t row = (static_cast<size_t>(b) * s.D + d) * s.L;
            double h[N] = {0};
            for (int t = 0; t < s.L; ++t) {
                const double xv = p.x[row + t], dv = p.delta[row + t];
                double acc = 0;
                for (int n = 0; n < N; ++n) {
                    const size_t q = (static_cast<size_t>(b) * N + n) * s.L + t;
                    h[n] = std::exp(dv * p.A[d * N + n]) * h[n] + dv * p.B[q] * xv;
                    acc += p.C[q] * h[n];
                }
                p.ref[row + t] = static_cast<float>(acc + p.Dskip[d] * xv);
            }
        }
    return p;
}

static double max_rel_err(const std::vector<float>& got, const std::vector<float>& ref)
{
    double m = 0;
    for (size_t i = 0; i < ref.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(got[i]) - ref[i]) / (1.0 + std::fabs(ref[i])));
    return m;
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
    const int iterations = one_ms > 50.0f ? 2 : (one_ms > 5.0f ? 10 : 50);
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


// ============================================================
// MAIN
// ============================================================

int main()
{
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s, %d SMs. N = %d states, chunk = %d x %d = %d steps\n\n", prop.name, numSMs, N, THREADS, ITEMS, CHUNK);

    // Strategy 7: the two shape columns.
    const Shape shapes[2] = {
        {"wide: B=4 D=1536 L=2048",    4, 1536, 2048},             // batch x D = 6144 channels
        {"narrow: B=1 D=32 L=65536",   1, 32,   65536},            // 32 channels, long sequence
    };
    Problem prob[2] = {make_problem(shapes[0]), make_problem(shapes[1])};

    size_t maxBDL = 0, maxBNL = 0, maxStates = 0;
    for (const Shape& s : shapes) {
        maxBDL = std::max(maxBDL, static_cast<size_t>(s.Bt) * s.D * s.L);
        maxBNL = std::max(maxBNL, static_cast<size_t>(s.Bt) * N * s.L);
        maxStates = std::max(maxStates, static_cast<size_t>(s.Bt) * s.D * (s.L / CHUNK) * N);
    }
    float *d_x, *d_delta, *d_A, *d_B, *d_C, *d_Ds, *d_y, *d_hin;
    P* d_states;
    CUDA_CHECK(cudaMalloc(&d_x,     maxBDL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_delta, maxBDL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y,     maxBDL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B,     maxBNL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C,     maxBNL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_A,     1536 * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Ds,    1536 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_states, maxStates * sizeof(P)));
    CUDA_CHECK(cudaMalloc(&d_hin,    maxStates * sizeof(float)));

    int Bt = 0, D = 0, L = 0;                                     // current shape (captured by the lambdas)
    auto s1 = [&]() { const int ch = Bt * D; ssm_thread_per_channel<<<(ch + 127) / 128, 128>>>(d_x, d_delta, d_A, d_B, d_C, d_Ds, d_y, Bt, D, L); };
    auto s2 = [&]() { const int th = Bt * D * N; ssm_thread_per_state<<<(th + 127) / 128, 128>>>(d_x, d_delta, d_A, d_B, d_C, d_Ds, d_y, Bt, D, L); };
    auto s3 = [&]() { ssm_chunk_scan<false, false, MODE_FULL><<<Bt * D, THREADS>>>(d_x, d_delta, d_A, d_B, d_C, d_Ds, d_y, D, L, nullptr, nullptr); };
    auto s4 = [&]() { ssm_chunk_scan<true,  true,  MODE_FULL><<<Bt * D, THREADS>>>(d_x, d_delta, d_A, d_B, d_C, d_Ds, d_y, D, L, nullptr, nullptr); };
    auto s5 = [&]() {
        const int nch = L / CHUNK, BD = Bt * D;
        ssm_chunk_scan<true, true, MODE_STATES><<<BD * nch, THREADS>>>(d_x, d_delta, d_A, d_B, d_C, d_Ds, d_y, D, L, d_states, nullptr);
        ssm_state_passing<<<(BD * N + 255) / 256, 256>>>(d_states, BD, nch, d_hin);
        ssm_chunk_scan<true, true, MODE_OUTPUT><<<BD * nch, THREADS>>>(d_x, d_delta, d_A, d_B, d_C, d_Ds, d_y, D, L, nullptr, d_hin);
    };

    struct Strategy { const char* name; int launches; double reads; std::function<void()> run; };
    const std::vector<Strategy> strategies = {
        {"1. Thread per channel (recurrent mode)",      1, 1.0, s1},
        {"2. Thread per (channel, state) + shuffles",   1, 1.0, s2},
        {"3. Block per channel, block scan (Mamba)",    1, 1.0, s3},
        {"4. + smem-transposed loads + exp2f",          1, 1.0, s4},
        {"5. Chunked: states | passing | output",       3, 2.0, s5},
    };

    bool all_ok = true;
    std::printf("%-44s %8s | %-34s | %-34s\n", "Strategy", "launches", shapes[0].name, shapes[1].name);
    std::printf("%-44s %8s | %9s %8s %10s     | %9s %8s %10s\n", "", "", "ms", "GB/s", "max err", "ms", "GB/s", "max err");
    std::printf("%s\n", std::string(132, '-').c_str());
    std::vector<float> h_y(maxBDL);
    for (const Strategy& st : strategies) {
        std::printf("%-44s %8d", st.name, st.launches);
        for (int k = 0; k < 2; ++k) {
            const Shape& s = shapes[k];
            const Problem& p = prob[k];
            Bt = s.Bt; D = s.D; L = s.L;
            const size_t BDL = static_cast<size_t>(Bt) * D * L, BNL = static_cast<size_t>(Bt) * N * L;
            CUDA_CHECK(cudaMemcpy(d_x, p.x.data(), BDL * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_delta, p.delta.data(), BDL * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_B, p.B.data(), BNL * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_C, p.C.data(), BNL * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_A, p.A.data(), static_cast<size_t>(D) * N * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_Ds, p.Dskip.data(), D * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_y, 0, BDL * sizeof(float)));
            st.run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got(BDL);
            CUDA_CHECK(cudaMemcpy(got.data(), d_y, BDL * sizeof(float), cudaMemcpyDeviceToHost));
            const double err = max_rel_err(got, p.ref);             // strategy 8
            const bool ok = err < 1e-3;
            all_ok = all_ok && ok;
            const float ms = benchmark(st.run);
            const double bytes = 12.0 * BDL + 8.0 * BNL;            // x, delta, y + B, C (minimum)
            std::printf(" | %9.3f %8.1f %10.2e %s", ms, bytes / (ms * 1e-3) / 1e9, err, ok ? "OK" : "!!");
        }
        std::printf("\n");
    }

    // ---------------- 6. One long scalar recurrence ----------------
    {
        const int LL = 1 << 24;
        std::vector<P> h_in(LL);
        for (auto& q : h_in) { q.a = 0.9f + 0.1f * frand(); q.b = 2.0f * frand() - 1.0f; }
        std::vector<float> ref(LL);
        double h = 0;
        for (int t = 0; t < LL; ++t) { h = h_in[t].a * h + h_in[t].b; ref[t] = static_cast<float>(h); }

        P *d_in, *d_out;
        float* d_h;
        CUDA_CHECK(cudaMalloc(&d_in, LL * sizeof(P)));
        CUDA_CHECK(cudaMalloc(&d_out, LL * sizeof(P)));
        CUDA_CHECK(cudaMalloc(&d_h, LL * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), LL * sizeof(P), cudaMemcpyHostToDevice));
        size_t tb = 0;
        CUDA_CHECK(cub::DeviceScan::InclusiveScan(nullptr, tb, d_in, d_out, LinRecOp(), LL));
        void* d_tmp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tmp, tb));

        std::printf("\n6. One scalar recurrence h_t = a_t h_{t-1} + b_t, L = %d (a in [0.9, 1))\n", LL);
        std::vector<float> got(LL);
        std::vector<P> gotp(LL);

        auto seq = [&]() { linrec_sequential<<<1, 1>>>(d_in, d_h, LL); };
        seq();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_h, LL * sizeof(float), cudaMemcpyDeviceToHost));
        double e1 = max_rel_err(got, ref);
        const float ms1 = benchmark(seq);
        std::printf("   %-44s %10.3f ms   max err %.2e %s\n", "6a. one thread, sequential", ms1, e1, e1 < 1e-3 ? "OK" : "!!");

        auto cubscan = [&]() { size_t b = tb; CUDA_CHECK(cub::DeviceScan::InclusiveScan(d_tmp, b, d_in, d_out, LinRecOp(), LL)); };
        cubscan();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(gotp.data(), d_out, LL * sizeof(P), cudaMemcpyDeviceToHost));
        for (int t = 0; t < LL; ++t) got[t] = gotp[t].b;
        double e2 = max_rel_err(got, ref);
        const float ms2 = benchmark(cubscan);
        std::printf("   %-44s %10.3f ms   max err %.2e %s   (%.0fx faster)\n", "6b. CUB InclusiveScan(LinRecOp)", ms2, e2,
                    e2 < 1e-3 ? "OK" : "!!", ms1 / ms2);
        all_ok = all_ok && e1 < 1e-3 && e2 < 1e-3;
        CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_h)); CUDA_CHECK(cudaFree(d_tmp));
    }

    std::printf("\nColumns = strategy 7 (shape sweep); 'max err' = strategy 8 (vs double, tolerance 1e-3).\n");
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_delta)); CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C)); CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_Ds)); CUDA_CHECK(cudaFree(d_states));
    CUDA_CHECK(cudaFree(d_hin));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — LINEAR RECURRENCE / SELECTIVE SCAN
// ============================================================================
//
//  #  | Strategy                       | Parallel over          | Time axis               | Reads | Use when
//  ---+--------------------------------+------------------------+-------------------------+-------+------------------------------
//  1  | thread per channel             | batch x D              | sequential              | 1     | batch x D >= ~10K, [B,L,D] layout
//  2  | thread per (channel, state)    | batch x D x N          | sequential + 4 shuffles | 1     | moderate batch x D
//  3  | block per channel, block scan  | batch x D x time chunk | scan, carry per state   | 1     | Mamba's layout [B,D,L]
//  4  | + smem transpose + exp2f       | same                   | same                    | 1     | DEFAULT for the [B,D,L] layout
//  5  | chunked across blocks          | batch x D x ALL chunks | states | pass | output  | 2     | small batch x D, very long L
//  6  | one long recurrence            | time only              | CUB scan (look-back)    | 1     | a single sequence
//  7  | shape sweep                    | —                      | —                       | —     | wide vs long-and-narrow
//  8  | accuracy                       | —                      | —                       | —     | tree order vs sequential order
//
//  THE LESSONS (what the linear recurrence adds — the top of the Scan pattern):
//    1. h_t = a_t h_{t-1} + b_t is a scan over the affine maps (a, b):
//       (a1,b1).(a2,b2) = (a1 a2, a2 b1 + b2). Associative, NOT commutative:
//       keep "earlier on the left" everywhere (warp scan, block scan, carry).
//    2. The carry between chunks is a STATE (h at the chunk end): exactly the
//       running prefix of the prefix-sum file, but applied as h = a*h0 + b.
//    3. Choose the axis of parallelism by shape: channels when there are many,
//       time (scan) when the sequence is long and the channels few.
//    4. Layout decides coalescing: the recurrent mode wants [B, L, D], the
//       scan mode wants [B, D, L] (Mamba's choice) + a shared-memory transpose.
//    5. Chunked "state passing" (Mamba-2 / SSD) = reduce-then-scan over time
//       chunks; with a matrix state it turns into GEMMs (tensor cores).
//    6. Decays in (0, 1) keep the products bounded: the scan is stable; the
//       tree order only changes rounding (strategy 8 measures it).
// ============================================================================
