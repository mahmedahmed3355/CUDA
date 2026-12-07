// ============================================================================
//  ROW SUM / COLUMN SUM — OPTIMIZATION STRATEGIES (Segmented reductions)
// ============================================================================
//  A is R x C, row-major (A[r][c] = A[r * C + c]).
//  row_sum[r] = sum over c of A[r][c]          (R answers, reduce along a row)
//  col_sum[c] = sum over r of A[r][c]          (C answers, reduce down a column)
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo row_col_sum_optimized.cu -lcublas -o rowcol
//  Run:     ./rowcol
//
//  Where it is used: row sums = softmax denominators, LayerNorm/RMSNorm
//  statistics, per-sample losses, attention normalization. Column sums =
//  BIAS GRADIENTS (db = sum of dY over the batch), BatchNorm statistics
//  (reduce over the batch for every channel), feature means.
//
//  What is NEW: MANY reductions at once, and the SHAPE decides everything.
//  Every strategy runs on three shapes with the same 16.7M elements:
//      square       4096 x 4096       (balanced)
//      tall-skinny  262144 x 64       (many SHORT rows)
//      short-wide   64 x 262144       (few LONG rows)
//
//  The two questions for any segmented reduction:
//    1. TEAM SIZE: how many threads cooperate on ONE answer?
//         thread / sub-warp / warp / block / several blocks
//       Too small -> long serial loops and too few threads to fill the GPU.
//       Too big   -> idle threads and barrier overhead for short segments.
//    2. COALESCING DIRECTION: consecutive lanes must read consecutive
//       addresses.
//         Row sum: lanes should walk ALONG the row (team per row).
//         Col sum: lanes should take CONSECUTIVE COLUMNS (thread per column
//         is already coalesced!), and the parallelism comes from splitting
//         the ROWS between blocks.
//
//  Strategy list:
//   ROW SUM
//     1. One thread per row                        (uncoalesced; serial)
//     2. One warp per row (float4 + shuffle)
//     3. One block per row (float4 + block reduce)
//     4. Sub-warp per row (8 lanes per row, shuffle with width)
//     5. Shape-based dispatch: pick 4 / 2 / 3 / 6 from C and R
//     6. Split long rows over several blocks (2-D grid) + row sum of partials
//     7. cuBLAS gemv with a ones vector  (row sum = A * 1)
//   COLUMN SUM
//     8. One thread per column                     (coalesced, but too little parallelism)
//     9. Tiled: 32 columns x 8 row-groups per block, rows split across blocks,
//        partials + second pass                    (the default)
//    10. cuBLAS gemv with a ones vector  (col sum = A^T * 1)
// ============================================================================

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

// ============================================================
// ERROR CHECKING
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

#define CUBLAS_CHECK(call)                                                   \
    do {                                                                     \
        cublasStatus_t st__ = (call);                                        \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                 \
            std::fprintf(stderr, "cuBLAS error %d (%s:%d)\n",                \
                         (int)st__, __FILE__, __LINE__);                     \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

#define CUDA_KERNEL_CHECK() CUDA_CHECK(cudaGetLastError())

constexpr int BLOCK = 256;
constexpr unsigned FULL_MASK = 0xffffffffu;

// All shapes in this file have C % 4 == 0 (float4 rows are 16-byte aligned).
// Row offsets use size_t: R * C can exceed 2^31 in real problems.


// ============================================================
// SHARED HELPERS
// ============================================================

__device__ __forceinline__ float warp_sum(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(FULL_MASK, v, o);
    return v;
}

__device__ __forceinline__ float block_sum(float v)                    // thread 0
{
    __shared__ float ws[BLOCK / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    v = (threadIdx.x < BLOCK / 32) ? ws[lane] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    return v;
}


// ============================================================
// 1. ROW SUM: ONE THREAD PER ROW
// ============================================================
// How it works: thread r loops over its whole row: s += A[r*C + c].
// Memory optimization: NONE. At each step, lane k reads A[(r0+k)*C + c]:
//   32 lanes, 32 addresses C*4 bytes apart -> 32 separate memory transactions
//   (uncoalesced). L1 may keep some lines between steps for small C.
// Advantages:
//   - Simplest code; no cooperation at all.
// Disadvantages:
//   - Uncoalesced; one serial loop of length C per thread;
//   - only R threads: with R = 64 the whole GPU runs 64 threads.
// Use when: never for big matrices; maybe for tiny C (<= 8) with huge R.

__global__ void __launch_bounds__(BLOCK)
row_sum_thread(const float* __restrict__ A, float* __restrict__ out, int R, int C)
{
    const int r = blockIdx.x * BLOCK + threadIdx.x;
    if (r >= R) return;
    const float* row = A + static_cast<size_t>(r) * C;
    float s = 0.0f;
    for (int c = 0; c < C; ++c) s += row[c];
    out[r] = s;
}


// ============================================================
// 2. ROW SUM: ONE WARP PER ROW
// ============================================================
// How it works: 8 warps per block, one row each. Lane k reads float4
//   columns k, k+32, ... (512 contiguous bytes per warp step), then a warp
//   shuffle reduction; lane 0 writes the row sum.
// Memory optimization: fully coalesced; no shared memory; no __syncthreads.
// Advantages:
//   - The sweet spot for rows of ~128 .. ~8192 floats; cheap; one launch.
// Disadvantages:
//   - Short rows (C = 64 -> 16 float4): half the lanes idle every row.
//   - Long rows with few rows (R = 64): only 64 warps for the whole GPU and
//     each loops 2048 times -> far from bandwidth.

__global__ void __launch_bounds__(BLOCK)
row_sum_warp(const float* __restrict__ A, float* __restrict__ out, int R, int C)
{
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5);
    if (r >= R) return;                                    // whole warp leaves together
    const float4* row = reinterpret_cast<const float4*>(A + static_cast<size_t>(r) * C);
    const int     c4  = C / 4;
    float s = 0.0f;
    for (int c = lane; c < c4; c += 32) {
        const float4 v = row[c];
        s += (v.x + v.y) + (v.z + v.w);
    }
    s = warp_sum(s);
    if (lane == 0) out[r] = s;
}


// ============================================================
// 3. ROW SUM: ONE BLOCK PER ROW
// ============================================================
// How it works: grid = R blocks; 256 threads walk the row with float4,
//   then block_sum (shuffles + one barrier).
// Memory optimization: coalesced; 8 warps of loads in flight per row.
// Advantages:
//   - Good for long rows (many thousands of columns): more parallelism per row.
// Disadvantages:
//   - Short rows: most of the 256 threads have nothing to do, and every row
//     pays a __syncthreads and a block launch slot.
//   - Still only R blocks: R = 64 cannot fill a GPU with 80+ SMs.

__global__ void __launch_bounds__(BLOCK)
row_sum_block(const float* __restrict__ A, float* __restrict__ out, int R, int C)
{
    const float4* row = reinterpret_cast<const float4*>(A + static_cast<size_t>(blockIdx.x) * C);
    const int     c4  = C / 4;
    float s = 0.0f;
    for (int c = threadIdx.x; c < c4; c += BLOCK) {
        const float4 v = row[c];
        s += (v.x + v.y) + (v.z + v.w);
    }
    s = block_sum(s);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
    (void)R;
}


// ============================================================
// 4. ROW SUM: SUB-WARP PER ROW (TPR lanes per row)
// ============================================================
// How it works: a warp is split into 32/TPR groups; each group of TPR lanes
//   owns one row. Reduction inside the group with
//       __shfl_down_sync(FULL_MASK, s, offset, TPR)
//   (the WIDTH argument keeps every shuffle inside its own group).
//   TPR = 8: 4 rows per warp, 32 rows per block.
// Memory optimization: for C = 64 (16 float4) each group reads its 256-byte
//   row in 2 steps with no idle lanes; a warp covers 4 consecutive rows =
//   1 KB contiguous -> coalesced.
// Advantages:
//   - Matches the team size to SHORT rows: no idle lanes, 4x more rows in
//     flight per warp than strategy 2.
// Disadvantages:
//   - Bad for long rows (8 lanes walking 65536 float4 each).
//   - All lanes must reach the shuffles: out-of-range rows compute 0 and
//     just do not write.

template <int TPR>
__global__ void __launch_bounds__(BLOCK)
row_sum_subwarp(const float* __restrict__ A, float* __restrict__ out, int R, int C)
{
    static_assert(TPR >= 1 && TPR <= 32 && (32 % TPR) == 0, "TPR must divide 32");
    const int g     = threadIdx.x % TPR;                              // lane inside the group
    const int r     = (blockIdx.x * BLOCK + threadIdx.x) / TPR;       // this group's row
    const bool valid = r < R;

    float s = 0.0f;
    if (valid) {
        const float4* row = reinterpret_cast<const float4*>(A + static_cast<size_t>(r) * C);
        for (int c = g; c < C / 4; c += TPR) {
            const float4 v = row[c];
            s += (v.x + v.y) + (v.z + v.w);
        }
    }
    #pragma unroll
    for (int o = TPR / 2; o > 0; o >>= 1)
        s += __shfl_down_sync(FULL_MASK, s, o, TPR);
    if (valid && g == 0) out[r] = s;
}


// ============================================================
// 6. ROW SUM: SPLIT LONG ROWS OVER SEVERAL BLOCKS (2-D grid)
// ============================================================
// How it works: grid = (R rows, S splits). Block (r, k) sums slice k of row r
//   and writes partial[r * S + k]. (Rows go on grid.x because gridDim.y is
//   limited to 65535 and R can be 262144.) The R x S partial matrix is then
//   reduced with ROW SUM strategy 2 (S is a multiple of 4).
//   S is chosen so that R * S is ~2x the number of blocks the GPU holds.
// Memory optimization: same coalesced float4 reads; R*S blocks keep every SM
//   busy even when R is tiny. The partial matrix is negligible.
// Advantages:
//   - The fix for "few long rows" (R = 64, C = 262144); deterministic
//     (fixed slices, fixed order). Same idea as split-K in GEMM.
// Disadvantages:
//   - Two launches; pointless (pure overhead) when R alone fills the GPU.

__global__ void __launch_bounds__(BLOCK)
row_sum_split(const float* __restrict__ A, float* __restrict__ partial, int R, int C, int S)
{
    const int r     = blockIdx.x;
    const int c4    = C / 4;
    const int slice = (c4 + S - 1) / S;
    const int begin = blockIdx.y * slice;
    const int end   = min(begin + slice, c4);
    const float4* row = reinterpret_cast<const float4*>(A + static_cast<size_t>(r) * C);

    float s = 0.0f;
    for (int c = begin + threadIdx.x; c < end; c += BLOCK) {
        const float4 v = row[c];
        s += (v.x + v.y) + (v.z + v.w);
    }
    s = block_sum(s);
    if (threadIdx.x == 0) partial[static_cast<size_t>(r) * S + blockIdx.y] = s;
    (void)R;
}


// ============================================================
// 5. SHAPE-BASED DISPATCH (host side)
// ============================================================
// How it works: the host picks the team size from the shape:
//     C <= 128                         -> sub-warp (8 lanes per row)
//     C <= 8192                        -> warp per row
//     R  >= 2 x blocks-that-fill-GPU   -> block per row
//     otherwise (few long rows)        -> split rows (2-D grid)
// Advantages:
//   - Near-best on every shape with one API; this is how PyTorch, Apex and
//     cuDNN-style libraries pick reduction kernels.
// Disadvantages:
//   - The thresholds are GPU-dependent: tune them by measuring (this file
//     prints exactly the numbers you need for that).
//   (Implemented in main() as a lambda: see row_sum_dispatch.)


// ============================================================
// 7. ROW SUM WITH cuBLAS: gemv with a vector of ones
// ============================================================
// How it works: a row sum IS a matrix-vector product: row_sum = A * 1.
//   cuBLAS is column-major, so our row-major R x C matrix is, to cuBLAS, a
//   C x R matrix M = A^T with leading dimension C. Then
//       row_sum = M^T * 1   ->  cublasSgemv(CUBLAS_OP_T, C, R, ..., A, C, ones, ...)
// Advantages:
//   - No custom kernel; tuned for every shape; handles any C (no float4 rule).
// Disadvantages:
//   - Reads the ones vector too (small); cannot be fused with anything; you
//     must get the row-major / column-major transpose right.


// ============================================================
// 8. COLUMN SUM: ONE THREAD PER COLUMN
// ============================================================
// How it works: thread j loops over all R rows: s += A[r*C + j].
// Memory optimization: COALESCED — at each step lane k reads column j0+k of
//   the same row: 32 consecutive floats. (The opposite of row strategy 1!)
// Advantages:
//   - Simple and coalesced; great when C is huge (short-wide: 262144 threads).
// Disadvantages:
//   - Only C threads: C = 64 -> 64 threads for the whole GPU, each looping
//     262144 times. Square 4096: 4096 threads = 16 blocks (GPU mostly idle).
//   - Lesson: coalescing is necessary, not sufficient; you also need enough
//     threads in flight.

__global__ void __launch_bounds__(BLOCK)
col_sum_thread(const float* __restrict__ A, float* __restrict__ out, int R, int C)
{
    const int j = blockIdx.x * BLOCK + threadIdx.x;
    if (j >= C) return;
    float s = 0.0f;
    for (int r = 0; r < R; ++r) s += A[static_cast<size_t>(r) * C + j];
    out[j] = s;
}


// ============================================================
// 9. COLUMN SUM: TILED, ROWS SPLIT ACROSS BLOCKS (the default)
// ============================================================
// How it works: block = 32 x 8 threads, covering 32 consecutive columns.
//   - threadIdx.x picks the column (lanes of a warp = 32 consecutive columns
//     -> every warp load is one coalesced 128-byte row segment);
//   - threadIdx.y picks a row group; blockIdx.y picks a slice of rows;
//     each thread sums rows  r = blockIdx.y*8 + ty, step gridDim.y*8.
//   The 8 row-groups are combined in shared memory, and the block writes
//   partial[blockIdx.y * C + col]. A second, coalesced kernel sums the
//   gridDim.y partials of every column.
//   gridDim.y is chosen so the grid has ~2x the blocks the GPU holds.
// Memory optimization: coalesced 128-byte loads; parallelism comes from
//   splitting the ROWS (8 row-groups x gridDim.y slices) instead of having
//   only C threads.
// Shared memory note: sm[ty][tx] is written and read along tx (consecutive
//   words), so there are NO bank conflicts — no +1 padding is needed here
//   (padding matters when a warp walks DOWN a column of a shared tile).
// Advantages:
//   - Fast on every shape; deterministic (fixed slices, fixed order).
//   - This is the bias-gradient / BatchNorm-statistics kernel.
// Disadvantages:
//   - Two launches and a partial buffer of gridDim.y * C floats.

constexpr int TILE_X = 32, TILE_Y = 8;                    // 256 threads

__global__ void __launch_bounds__(TILE_X * TILE_Y)
col_sum_tiled(const float* __restrict__ A, float* __restrict__ partial, int R, int C)
{
    __shared__ float sm[TILE_Y][TILE_X];
    const int tx  = threadIdx.x, ty = threadIdx.y;
    const int col = blockIdx.x * TILE_X + tx;

    float s = 0.0f;
    if (col < C)
        for (int r = blockIdx.y * TILE_Y + ty; r < R; r += gridDim.y * TILE_Y)
            s += A[static_cast<size_t>(r) * C + col];
    sm[ty][tx] = s;
    __syncthreads();

    if (ty == 0 && col < C) {
        float t = 0.0f;
        #pragma unroll
        for (int k = 0; k < TILE_Y; ++k) t += sm[k][tx];
        partial[static_cast<size_t>(blockIdx.y) * C + col] = t;
    }
}

__global__ void __launch_bounds__(BLOCK)
col_sum_finish(const float* __restrict__ partial, float* __restrict__ out, int splits, int C)
{
    const int j = blockIdx.x * BLOCK + threadIdx.x;
    if (j >= C) return;
    float s = 0.0f;
    for (int k = 0; k < splits; ++k) s += partial[static_cast<size_t>(k) * C + j];   // coalesced
    out[j] = s;
}


// ============================================================
// 10. COLUMN SUM WITH cuBLAS: gemv with a vector of ones
// ============================================================
// How it works: col_sum = A^T * 1. To cuBLAS our matrix is M = A^T (C x R,
//   leading dimension C), so col_sum = M * 1:
//       cublasSgemv(CUBLAS_OP_N, C, R, ..., A, C, ones, ...)
// Advantages / Disadvantages: as strategy 7.


// ============================================================
// HOST HELPERS
// ============================================================

static void initialize_data(std::vector<float>& x)
{
    uint32_t state = 12345u;
    for (float& v : x) {
        state = state * 1664525u + 1013904223u;
        v = (state >> 8) * (1.0f / 16777216.0f);          // [0, 1)
    }
}

template <typename Launcher>
static float benchmark(Launcher launch)
{
    // Pick the iteration count from one timed run: slow variants (seconds)
    // run a few times, fast ones (microseconds) 100 times.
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

template <typename Kernel>
static int blocks_per_gpu(Kernel kernel, int threads, int numSMs)
{
    int perSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, kernel, threads, 0));
    return std::max(1, numSMs * perSM);
}

struct Shape { const char* name; int R, C; };

struct Cell { float ms; bool ok; };


// ============================================================
// MAIN
// ============================================================

int main()
{
    const Shape shapes[3] = {
        {"4096x4096",   4096,   4096},
        {"262144x64",   262144, 64},
        {"64x262144",   64,     262144},
    };
    const size_t NE = static_cast<size_t>(4096) * 4096;           // same element count for all shapes
    const double TOL = 1e-4;

    int dev = 0, numSMs = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;

    const int FULL_BLOCK = blocks_per_gpu(row_sum_block, BLOCK, numSMs);
    const int FULL_SPLIT = blocks_per_gpu(row_sum_split, BLOCK, numSMs);
    const int FULL_TILE  = blocks_per_gpu(col_sum_tiled, TILE_X * TILE_Y, numSMs);

    std::printf("GPU: %s, %d SMs, peak DRAM bandwidth ~ %.0f GB/s\n", prop.name, numSMs, peakGBs);
    std::printf("Every shape holds %zu floats (%.0f MB). Bytes per run = 4 * R * C.\n\n",
                NE, NE * 4.0 / 1e6);

    // ---------------- Data + buffers ----------------
    std::vector<float> h_A(NE);
    initialize_data(h_A);

    const int maxRC = 262144;
    float *d_A = nullptr, *d_out = nullptr, *d_part = nullptr, *d_ones = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, maxRC * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part, static_cast<size_t>(4) * 1024 * 1024 * sizeof(float)));   // partials
    CUDA_CHECK(cudaMalloc(&d_ones, maxRC * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), NE * sizeof(float), cudaMemcpyHostToDevice));
    {
        std::vector<float> ones(maxRC, 1.0f);
        CUDA_CHECK(cudaMemcpy(d_ones, ones.data(), maxRC * sizeof(float), cudaMemcpyHostToDevice));
    }

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float one = 1.0f, zero = 0.0f;

    // Splits for strategy 6 (rows) and 9 (columns): ~2x the blocks the GPU holds.
    auto row_splits = [&](const Shape& s) {
        int S = (2 * FULL_SPLIT + s.R - 1) / s.R;
        S = std::max(4, (S + 3) / 4 * 4);                                  // multiple of 4 (float4 finish)
        S = std::min(S, std::max(4, (s.C / 4) / 1024 / 4 * 4));            // keep >= ~1024 float4 per slice
        return S;
    };
    auto col_splits = [&](const Shape& s) {
        const int bx = (s.C + TILE_X - 1) / TILE_X;
        int S = (2 * FULL_TILE + bx - 1) / bx;
        return std::max(1, std::min(S, (s.R + TILE_Y - 1) / TILE_Y));
    };

    auto launch_row_split = [&](const Shape& s) {
        const int S = row_splits(s);
        row_sum_split<<<dim3(s.R, S), BLOCK>>>(d_A, d_part, s.R, s.C, S);
        row_sum_warp<<<(s.R + BLOCK / 32 - 1) / (BLOCK / 32), BLOCK>>>(d_part, d_out, s.R, S);
    };

    // 5. Shape-based dispatch.
    auto row_sum_dispatch = [&](const Shape& s) {
        if (s.C <= 128)
            row_sum_subwarp<8><<<(s.R * 8 + BLOCK - 1) / BLOCK, BLOCK>>>(d_A, d_out, s.R, s.C);
        else if (s.C <= 8192)
            row_sum_warp<<<(s.R + BLOCK / 32 - 1) / (BLOCK / 32), BLOCK>>>(d_A, d_out, s.R, s.C);
        else if (s.R >= 2 * FULL_BLOCK)
            row_sum_block<<<s.R, BLOCK>>>(d_A, d_out, s.R, s.C);
        else
            launch_row_split(s);
    };

    struct Strategy {
        const char* name;
        bool        is_row;
        std::function<void(const Shape&)> run;
    };
    std::vector<Strategy> strategies = {
        {"1. Row: thread per row",        true, [&](const Shape& s) {
            row_sum_thread<<<(s.R + BLOCK - 1) / BLOCK, BLOCK>>>(d_A, d_out, s.R, s.C); }},
        {"2. Row: warp per row",          true, [&](const Shape& s) {
            row_sum_warp<<<(s.R + BLOCK / 32 - 1) / (BLOCK / 32), BLOCK>>>(d_A, d_out, s.R, s.C); }},
        {"3. Row: block per row",         true, [&](const Shape& s) {
            row_sum_block<<<s.R, BLOCK>>>(d_A, d_out, s.R, s.C); }},
        {"4. Row: sub-warp (8 lanes/row)", true, [&](const Shape& s) {
            row_sum_subwarp<8><<<(s.R * 8 + BLOCK - 1) / BLOCK, BLOCK>>>(d_A, d_out, s.R, s.C); }},
        {"5. Row: shape-based dispatch",  true, [&](const Shape& s) { row_sum_dispatch(s); }},
        {"6. Row: split rows (2-D grid)", true, [&](const Shape& s) { launch_row_split(s); }},
        {"7. Row: cuBLAS gemv (A*1)",     true, [&](const Shape& s) {
            CUBLAS_CHECK(cublasSgemv(handle, CUBLAS_OP_T, s.C, s.R, &one, d_A, s.C, d_ones, 1, &zero, d_out, 1)); }},
        {"8. Col: thread per column",     false, [&](const Shape& s) {
            col_sum_thread<<<(s.C + BLOCK - 1) / BLOCK, BLOCK>>>(d_A, d_out, s.R, s.C); }},
        {"9. Col: tiled, rows split",     false, [&](const Shape& s) {
            const int S = col_splits(s);
            col_sum_tiled<<<dim3((s.C + TILE_X - 1) / TILE_X, S), dim3(TILE_X, TILE_Y)>>>(d_A, d_part, s.R, s.C);
            col_sum_finish<<<(s.C + BLOCK - 1) / BLOCK, BLOCK>>>(d_part, d_out, S, s.C); }},
        {"10. Col: cuBLAS gemv (A^T*1)",  false, [&](const Shape& s) {
            CUBLAS_CHECK(cublasSgemv(handle, CUBLAS_OP_N, s.C, s.R, &one, d_A, s.C, d_ones, 1, &zero, d_out, 1)); }},
    };

    // ---------------- CPU references for every shape ----------------
    std::vector<std::vector<double>> ref_row(3), ref_col(3);
    for (int k = 0; k < 3; ++k) {
        const Shape& s = shapes[k];
        ref_row[k].assign(s.R, 0.0);
        ref_col[k].assign(s.C, 0.0);
        for (int r = 0; r < s.R; ++r) {
            const float* row = h_A.data() + static_cast<size_t>(r) * s.C;
            double acc = 0.0;
            for (int c = 0; c < s.C; ++c) { acc += row[c]; ref_col[k][c] += row[c]; }
            ref_row[k][r] = acc;
        }
    }

    // ---------------- Run everything ----------------
    std::vector<std::vector<Cell>> table(strategies.size(), std::vector<Cell>(3));
    std::vector<float> got(maxRC);
    for (size_t si = 0; si < strategies.size(); ++si) {
        const Strategy& st = strategies[si];
        for (int k = 0; k < 3; ++k) {
            const Shape& s = shapes[k];
            const int    n = st.is_row ? s.R : s.C;
            CUDA_CHECK(cudaMemset(d_out, 0xFF, n * sizeof(float)));       // NaN poison
            st.run(s);
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
            const std::vector<double>& ref = st.is_row ? ref_row[k] : ref_col[k];
            double worst = 0.0;
            for (int i = 0; i < n; ++i) worst = std::max(worst, std::fabs(got[i] - ref[i]) / ref[i]);
            const bool ok = std::isfinite(worst) && worst < TOL;
            table[si][k] = {benchmark([&]() { st.run(s); }), ok};
        }
    }

    // ---------------- Results table ----------------
    const double bytes = 4.0 * NE;
    std::printf("%-32s", "Strategy");
    for (const Shape& s : shapes) std::printf(" | %-24s", s.name);
    std::printf("\n%-32s", "");
    for (int k = 0; k < 3; ++k) std::printf(" | %9s %8s %5s", "ms", "GB/s", "chk");
    std::printf("\n%s\n", std::string(32 + 3 * 27, '-').c_str());
    bool all_ok = true;
    for (size_t si = 0; si < strategies.size(); ++si) {
        std::printf("%-32s", strategies[si].name);
        for (int k = 0; k < 3; ++k) {
            const Cell& c = table[si][k];
            std::printf(" | %9.4f %8.1f %5s", c.ms, bytes / (c.ms * 1e-3) / 1e9, c.ok ? "OK" : "FAIL");
            all_ok = all_ok && c.ok;
        }
        std::printf("\n");
        if (si == 6) std::printf("%s\n", std::string(32 + 3 * 27, '-').c_str());
    }
    std::printf("\nPeak DRAM ~ %.0f GB/s. Look at each COLUMN: the best strategy changes with the shape.\n", peakGBs);
    std::printf("%s\n", all_ok ? "All strategies correct on all shapes." : "SOME STRATEGIES FAILED.");

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_part)); CUDA_CHECK(cudaFree(d_ones));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — ROW SUM / COLUMN SUM
// ============================================================================
//
//  #  | Strategy              | Team per answer      | Coalesced? | Good shape                 | Bad shape                   | Why
//  ---+-----------------------+----------------------+------------+----------------------------+-----------------------------+------------------------------------
//  1  | row: thread per row   | 1 thread             | NO         | tiny C, huge R             | everything else             | lanes read rows C*4 bytes apart
//  2  | row: warp per row     | 32 lanes             | yes        | C ~ 128 .. 8192            | C << 128, or R tiny         | idle lanes / too few warps
//  3  | row: block per row    | 256 threads          | yes        | long rows, R >> #SMs       | short rows                  | idle threads + barrier per row
//  4  | row: sub-warp (8)     | 8 lanes              | yes        | short rows (C <= 128)      | long rows                   | team matches the row length
//  5  | row: dispatch         | chosen from shape    | yes        | all                        | —                           | library-style heuristic
//  6  | row: split rows       | S blocks             | yes        | few long rows (R tiny)     | many rows (overhead only)   | split-K: fill the GPU
//  7  | row: cuBLAS gemv      | library              | yes        | all (tuned)                | needs fusion                | row sum = A * 1
//  8  | col: thread per col   | 1 thread             | YES        | huge C (short-wide)        | small C                     | coalesced but too few threads
//  9  | col: tiled + split    | 8 row-groups x S     | yes        | all                        | —                           | parallelism from splitting rows
//  10 | col: cuBLAS gemv      | library              | yes        | all (tuned)                | needs fusion                | col sum = A^T * 1
//
//  THE LESSONS (what segmented reductions add):
//    1. TEAM SIZE must match SEGMENT LENGTH: sub-warp for short rows, warp for
//       medium, block for long, several blocks for few long rows.
//    2. Enough PARALLELISM: total threads in flight must fill the GPU; when
//       there are too few segments, split each segment (split-K).
//    3. COALESCING DIRECTION: row reductions walk along rows with a team;
//       column reductions use one lane per column and split the rows.
//       "Thread per column" is coalesced; "thread per row" is not.
//    4. A row/column sum is a GEMV with a ones vector: libraries already do it.
//    5. Measure every shape: thresholds in dispatch code come from tables
//       exactly like the one this program prints.
// ============================================================================
