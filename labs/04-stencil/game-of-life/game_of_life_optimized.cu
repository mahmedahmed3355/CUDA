// ============================================================================
//  GAME OF LIFE (CELLULAR AUTOMATON) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Conway's rule on an N x N grid with periodic (wrap-around) borders:
//      n = number of live cells among the 8 neighbors (Moore neighborhood)
//      next = (n == 3) || (alive && n == 2)
//  A 9-point stencil on BOOLEAN data. The cell state needs 1 bit, yet the
//  natural code stores 1 byte (or 4) per cell — the optimization story here
//  is about the DATA REPRESENTATION:
//      1 byte / cell  ->  4 cells per 32-bit word (SWAR byte lanes)
//      -> 32 cells per 32-bit word (bit-packed)  ->  64 cells per 64-bit word
//  With bits, the 8 neighbor counts of 32 cells are computed at once with
//  BIT-SLICED ADDERS (full-adder logic on whole words): ~40 integer
//  instructions update 32 cells.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo game_of_life_optimized.cu -o life
//  Run:     ./life
//
//  Strategy list:
//   BASIC
//     1. CPU reference (1 byte per cell)
//     2. Naive: thread per cell, 1 byte per cell, 9 global loads, wrap with & (N-1)
//     3. Shared-memory tile (32x8 cells + wrap-around frame), 1 byte per cell
//   ADVANCED
//     4. SWAR: 4 cells per 32-bit word (byte lanes), neighbor sums with plain adds
//     5. Bit-packed: 32 cells per uint32, bit-sliced adders (thread per word, 9 word loads)
//     6. + coarsening in y: a thread walks 8 rows keeping 3 rows of words in registers (3 loads/word)
//     7. + 64-bit words: 64 cells per uint64
//   COMBINED
//     8. Throughput table: Gcell-updates/s and bytes per cell (1 -> 1/8)
//     9. Correctness: exact equality with the CPU after T steps (bit-exact integer logic)
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <tuple>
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

constexpr int BX = 32, BY = 8;
constexpr int RYW = 8;                          // strategies 6/7: rows per thread

__host__ __device__ __forceinline__ uint8_t life_rule(int n, int alive) { return (n == 3 || (alive && n == 2)) ? 1 : 0; }


// ============================================================
// 2. NAIVE (1 byte per cell)
// ============================================================
// Definition: thread per cell, 9 byte loads with wrap-around indices.
// Idea: the definition on the GPU; N is a power of two -> wrap = & (N-1).
// What it does: count the 8 neighbors, apply the rule, write a byte.
// Advantages: simple. Disadvantages: 1-byte loads (poor use of each memory
//   transaction per instruction), 9 load instructions per cell.

__global__ void life_naive(const uint8_t* __restrict__ in, uint8_t* __restrict__ out, int N)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= N || y >= N) return;
    const int m = N - 1;
    int n = 0;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy)
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx)
            if (dy || dx) n += in[static_cast<size_t>((y + dy) & m) * N + ((x + dx) & m)];
    out[static_cast<size_t>(y) * N + x] = life_rule(n, in[static_cast<size_t>(y) * N + x]);
}


// ============================================================
// 3. SHARED-MEMORY TILE (1 byte per cell)
// ============================================================
// Definition: a 32x8 tile + 1-cell frame (wrapping around the torus) in shared memory.
// Idea: each cell is read from global ~(10*34)/(8*32) = 1.33 times instead of 9.
// What it does: strided frame load with wrapped coordinates, sync, 8 shared reads.
// Advantages: fewer global loads. Disadvantages: still 1 byte/cell, a byte-wide
//   shared memory access per neighbor.

__global__ void __launch_bounds__(BX * BY)
life_smem(const uint8_t* __restrict__ in, uint8_t* __restrict__ out, int N)
{
    __shared__ uint8_t s[BY + 2][BX + 2];
    const int ox = blockIdx.x * BX, oy = blockIdx.y * BY, m = N - 1;
    const int tid = threadIdx.y * BX + threadIdx.x;
    for (int l = tid; l < (BY + 2) * (BX + 2); l += BX * BY) {
        const int r = l / (BX + 2), c = l % (BX + 2);
        s[r][c] = in[static_cast<size_t>((oy - 1 + r) & m) * N + ((ox - 1 + c) & m)];
    }
    __syncthreads();
    const int r = threadIdx.y + 1, c = threadIdx.x + 1;
    const int n = s[r - 1][c - 1] + s[r - 1][c] + s[r - 1][c + 1] + s[r][c - 1] + s[r][c + 1] + s[r + 1][c - 1] + s[r + 1][c] + s[r + 1][c + 1];
    out[static_cast<size_t>(oy + threadIdx.y) * N + ox + threadIdx.x] = life_rule(n, s[r][c]);
}


// ============================================================
// 4. SWAR: 4 CELLS PER 32-BIT WORD (byte lanes)
// ============================================================
// Definition: read the byte grid as 32-bit words; each word = 4 cells (byte k = cell 4w + k).
// Idea: "SIMD Within A Register": the west neighbors of the 4 cells are the
//   word shifted left by 8 bits (plus the last byte of the left word); the
//   east neighbors are the word shifted right by 8. A neighbor count is at
//   most 8, so adding 8 words byte-lane-wise never carries between lanes:
//   ONE 32-bit add sums 4 cells' neighbors.
// What it does: 9 word loads (3 rows x left/center/right), 8 adds, per-byte rule.
// Advantages: 4x fewer load instructions and adds than per-byte code; no format change.
// Disadvantages: the rule is still evaluated per byte; 1 byte per cell of traffic.

__device__ __forceinline__ uint32_t swar_west(uint32_t L, uint32_t C) { return (C << 8) | (L >> 24); }
__device__ __forceinline__ uint32_t swar_east(uint32_t C, uint32_t R) { return (C >> 8) | (R << 24); }

__global__ void life_swar(const uint32_t* __restrict__ in, uint32_t* __restrict__ out, int N)
{
    const int NW = N / 4;
    const int wx = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (wx >= NW || y >= N) return;
    const int m = N - 1, mw = NW - 1;
    uint32_t sum = 0, self = 0;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        const uint32_t* row = in + static_cast<size_t>((y + dy) & m) * NW;
        const uint32_t L = row[(wx - 1) & mw], C = row[wx], R = row[(wx + 1) & mw];
        sum += swar_west(L, C) + swar_east(C, R);
        if (dy) sum += C; else self = C;
    }
    uint32_t res = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        res |= static_cast<uint32_t>(life_rule((sum >> (8 * k)) & 0xff, (self >> (8 * k)) & 1)) << (8 * k);
    out[static_cast<size_t>(y) * NW + wx] = res;
}


// ============================================================
// 5 / 6 / 7. BIT-PACKED WITH BIT-SLICED ADDERS
// ============================================================
// Definition: bit k of word w of a row = cell 32w + k (64w + k for uint64).
// Idea: build 8 "neighbor masks" (bit k = the k-th cell's west / east / north
//   ... neighbor), then count them for ALL bits at once with a 3-bit counter
//   held in three words (s0, s1, s2): adding one mask m is a ripple of half
//   adders:  c0 = s0 & m; s0 ^= m;  c1 = s1 & c0; s1 ^= c0;  s2 ^= c1.
//   (A count of 8 wraps to 0, which is correctly "dead".) Then:
//       next = ~s2 & s1 & (s0 | self)      // n == 3, or n == 2 and alive
// What it does:
//   5: thread per word, 9 word loads;
//   6: thread per column of RYW = 8 words, rows slide through registers:
//      each step loads only the next row's 3 words (3 loads per output word);
//   7: same as 6 with 64-bit words (64 cells per instruction stream).
// Advantages: 8x less memory than bytes; ~1-2 instructions per cell.
// Disadvantages: the data format changes (pack / unpack at the boundaries of the code).

template <typename W>
__device__ __forceinline__ W bit_step(W uL, W uC, W uR, W mL, W mC, W mR, W dL, W dC, W dR)
{
    constexpr int B = sizeof(W) * 8;
    const W masks[8] = {
        static_cast<W>((uC << 1) | (uL >> (B - 1))), uC, static_cast<W>((uC >> 1) | (uR << (B - 1))),
        static_cast<W>((mC << 1) | (mL >> (B - 1))),     static_cast<W>((mC >> 1) | (mR << (B - 1))),
        static_cast<W>((dC << 1) | (dL >> (B - 1))), dC, static_cast<W>((dC >> 1) | (dR << (B - 1)))};
    W s0 = 0, s1 = 0, s2 = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const W m = masks[k];
        const W c0 = s0 & m; s0 ^= m;
        const W c1 = s1 & c0; s1 ^= c0;
        s2 ^= c1;
    }
    return ~s2 & s1 & (s0 | mC);
}

template <typename W>
__global__ void life_bits(const W* __restrict__ in, W* __restrict__ out, int N)
{
    constexpr int B = sizeof(W) * 8;
    const int NW = N / B;
    const int wx = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (wx >= NW || y >= N) return;
    const int m = N - 1, mw = NW - 1;
    const W* u = in + static_cast<size_t>((y - 1) & m) * NW;
    const W* c = in + static_cast<size_t>(y) * NW;
    const W* d = in + static_cast<size_t>((y + 1) & m) * NW;
    const int l = (wx - 1) & mw, r = (wx + 1) & mw;
    out[static_cast<size_t>(y) * NW + wx] = bit_step<W>(u[l], u[wx], u[r], c[l], c[wx], c[r], d[l], d[wx], d[r]);
}

template <typename W>
__global__ void life_bits_coarse(const W* __restrict__ in, W* __restrict__ out, int N)
{
    constexpr int B = sizeof(W) * 8;
    const int NW = N / B;
    const int wx = blockIdx.x * blockDim.x + threadIdx.x;
    const int y0 = (blockIdx.y * blockDim.y + threadIdx.y) * RYW;
    if (wx >= NW || y0 >= N) return;
    const int m = N - 1, mw = NW - 1, l = (wx - 1) & mw, r = (wx + 1) & mw;
    auto row = [&](int y) { return in + static_cast<size_t>(y & m) * NW; };
    const W* p = row(y0 - 1);
    W uL = p[l], uC = p[wx], uR = p[r];
    p = row(y0);
    W mL = p[l], mC = p[wx], mR = p[r];
    #pragma unroll
    for (int k = 0; k < RYW; ++k) {
        const int y = y0 + k;
        p = row(y + 1);
        const W dL = p[l], dC = p[wx], dR = p[r];                 // the only loads of this step
        out[static_cast<size_t>(y) * NW + wx] = bit_step<W>(uL, uC, uR, mL, mC, mR, dL, dC, dR);
        uL = mL; uC = mC; uR = mR;
        mL = dL; mC = dC; mR = dR;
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
    const int iterations = one_ms > 200.0f ? 2 : (one_ms > 20.0f ? 5 : 20);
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

template <typename W>
static std::vector<W> pack(const std::vector<uint8_t>& cells, int N)
{
    constexpr int B = sizeof(W) * 8;
    std::vector<W> w(static_cast<size_t>(N) * (N / B), 0);
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x)
            if (cells[static_cast<size_t>(y) * N + x]) w[static_cast<size_t>(y) * (N / B) + x / B] |= static_cast<W>(1) << (x % B);
    return w;
}

template <typename W>
static std::vector<uint8_t> unpack(const std::vector<W>& w, int N)
{
    constexpr int B = sizeof(W) * 8;
    std::vector<uint8_t> c(static_cast<size_t>(N) * N);
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x) c[static_cast<size_t>(y) * N + x] = (w[static_cast<size_t>(y) * (N / B) + x / B] >> (x % B)) & 1;
    return c;
}

int main()
{
    const int N = 4096;                                           // power of two (wrap = & (N-1)), N % 64 == 0
    const int T = 16;                                             // even: ping-pong ends in buffer A
    const size_t n = static_cast<size_t>(N) * N;

    int dev = 0, memClockKHz = 0, busBits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busBits, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peakGBs = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;
    std::printf("GPU: %s, ~%.0f GB/s. Grid %d x %d (torus), T = %d steps.\n", prop.name, peakGBs, N, N, T);
    std::printf("Bandwidth limits: %.0f Gcells/s at 2 B/cell (bytes), %.0f Gcells/s at 0.25 B/cell (bits)\n\n",
                peakGBs / 2, peakGBs / 0.25);

    // ---------------- initial state (density 0.35) + 1. CPU reference ----------------
    std::vector<uint8_t> init(n);
    uint32_t s = 1234u;
    for (auto& c : init) { s = s * 1664525u + 1013904223u; c = ((s >> 8) % 100u) < 35u ? 1 : 0; }
    std::vector<uint8_t> ra(init), rb(n);
    for (int t = 0; t < T; ++t) {
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                int cnt = 0;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx)
                        if (dy || dx) cnt += ra[static_cast<size_t>((y + dy) & (N - 1)) * N + ((x + dx) & (N - 1))];
                rb[static_cast<size_t>(y) * N + x] = life_rule(cnt, ra[static_cast<size_t>(y) * N + x]);
            }
        std::swap(ra, rb);
    }

    uint8_t *d_a, *d_b;
    CUDA_CHECK(cudaMalloc(&d_a, n));
    CUDA_CHECK(cudaMalloc(&d_b, n));
    const std::vector<uint32_t> init32 = pack<uint32_t>(init, N);
    const std::vector<uint64_t> init64 = pack<uint64_t>(init, N);

    enum Fmt { BYTES, BITS32, BITS64 };
    const dim3 b2(BX, BY);
    auto bytes_loop = [&](auto launch) { for (int t = 0; t < T; ++t) launch((t & 1) ? d_b : d_a, (t & 1) ? d_a : d_b); };
    const std::vector<std::tuple<const char*, Fmt, double, std::function<void()>>> st = {
        {"2. Naive, 1 byte/cell",                  BYTES, 1.0, [&]() { bytes_loop([&](uint8_t* i, uint8_t* o) { life_naive<<<dim3(N / BX, N / BY), b2>>>(i, o, N); }); }},
        {"3. Shared tile, 1 byte/cell",            BYTES, 1.0, [&]() { bytes_loop([&](uint8_t* i, uint8_t* o) { life_smem<<<dim3(N / BX, N / BY), b2>>>(i, o, N); }); }},
        {"4. SWAR, 4 cells per 32-bit word",       BYTES, 1.0, [&]() { bytes_loop([&](uint8_t* i, uint8_t* o) {
            life_swar<<<dim3((N / 4 + BX - 1) / BX, N / BY), b2>>>(reinterpret_cast<uint32_t*>(i), reinterpret_cast<uint32_t*>(o), N); }); }},
        {"5. Bit-packed uint32, 9 loads/word",     BITS32, 0.125, [&]() { bytes_loop([&](uint8_t* i, uint8_t* o) {
            life_bits<uint32_t><<<dim3((N / 32 + BX - 1) / BX, N / BY), b2>>>(reinterpret_cast<uint32_t*>(i), reinterpret_cast<uint32_t*>(o), N); }); }},
        {"6. + coarsening in y (3 loads/word)",    BITS32, 0.125, [&]() { bytes_loop([&](uint8_t* i, uint8_t* o) {
            life_bits_coarse<uint32_t><<<dim3((N / 32 + BX - 1) / BX, N / (BY * RYW)), b2>>>(reinterpret_cast<uint32_t*>(i), reinterpret_cast<uint32_t*>(o), N); }); }},
        {"7. + 64-bit words",                      BITS64, 0.125, [&]() { bytes_loop([&](uint8_t* i, uint8_t* o) {
            life_bits_coarse<uint64_t><<<dim3((N / 64 + BX - 1) / BX, N / (BY * RYW)), b2>>>(reinterpret_cast<uint64_t*>(i), reinterpret_cast<uint64_t*>(o), N); }); }},
    };

    bool all_ok = true;
    std::printf("%-40s %8s %10s %12s %12s %8s\n", "Strategy", "B/cell", "ms", "Gcells/s", "eff. GB/s", "exact");
    std::printf("%s\n", std::string(96, '-').c_str());
    for (const auto& [name, fmt, bpc, run] : st) {
        if (fmt == BYTES)  CUDA_CHECK(cudaMemcpy(d_a, init.data(), n, cudaMemcpyHostToDevice));
        if (fmt == BITS32) CUDA_CHECK(cudaMemcpy(d_a, init32.data(), init32.size() * 4, cudaMemcpyHostToDevice));
        if (fmt == BITS64) CUDA_CHECK(cudaMemcpy(d_a, init64.data(), init64.size() * 8, cudaMemcpyHostToDevice));
        run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> got;
        if (fmt == BYTES) { got.resize(n); CUDA_CHECK(cudaMemcpy(got.data(), d_a, n, cudaMemcpyDeviceToHost)); }
        if (fmt == BITS32) { std::vector<uint32_t> w(init32.size()); CUDA_CHECK(cudaMemcpy(w.data(), d_a, w.size() * 4, cudaMemcpyDeviceToHost)); got = unpack(w, N); }
        if (fmt == BITS64) { std::vector<uint64_t> w(init64.size()); CUDA_CHECK(cudaMemcpy(w.data(), d_a, w.size() * 8, cudaMemcpyDeviceToHost)); got = unpack(w, N); }
        const bool ok = std::memcmp(got.data(), ra.data(), n) == 0;   // 9. exact
        all_ok = all_ok && ok;
        const float ms = benchmark(run);
        const double gcs = static_cast<double>(n) * T / (ms * 1e-3) / 1e9;
        std::printf("%-40s %8.3f %10.3f %12.2f %12.1f %8s\n", name, bpc, ms, gcs, gcs * 2.0 * bpc, ok ? "yes" : "NO");
    }
    std::printf("\n8. 'eff. GB/s' = Gcells/s x (read + write bytes per cell). Bit-packed kernels are usually\n"
                "   limited by integer instruction throughput, not by memory.\n");

    std::printf("\n%s\n", all_ok ? "All strategies correct (bit-exact)." : "SOME STRATEGIES FAILED.");
    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — GAME OF LIFE
// ============================================================================
//
//  #  | Strategy                  | Storage      | Cells per thread op | Loads per output     | Use when
//  ---+---------------------------+--------------+---------------------+----------------------+------------------------------
//  1  | CPU reference             | 1 B / cell   | 1                   | —                    | validation
//  2  | naive                     | 1 B / cell   | 1                   | 9 bytes              | baseline
//  3  | shared tile               | 1 B / cell   | 1                   | 1.33 bytes (global)  | byte format required
//  4  | SWAR byte lanes           | 1 B / cell   | 4                   | 9 words / 4 cells    | byte format, cheap speedup
//  5  | bit-packed 32             | 1 bit / cell | 32                  | 9 words / 32 cells   | format can change
//  6  | + y coarsening            | 1 bit / cell | 32                  | 3 words / 32 cells   | best 32-bit
//  7  | + 64-bit words            | 1 bit / cell | 64                  | 3 words / 64 cells   | DEFAULT
//  8  | throughput table          | —            | —                   | —                    | bytes vs instructions
//  9  | exact check               | —            | —                   | —                    | integer logic is bit-exact
//
//  THE LESSONS:
//    1. The representation is the biggest optimization: 1 byte -> 1 bit per cell.
//    2. SWAR / bit-slicing turns per-cell arithmetic into per-word logic:
//       neighbor counts for 32-64 cells in ~40 instructions.
//    3. Neighbor masks = shifts with the carry-in bit from the adjacent word.
//    4. Register sliding windows in y apply to integer stencils too.
//    5. Periodic borders with power-of-two sizes are free: index & (N-1).
// ============================================================================
