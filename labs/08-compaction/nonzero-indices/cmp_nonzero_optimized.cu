// ============================================================================
//  NONZERO / ARGWHERE: COORDINATES OF TRUE ELEMENTS OF A MASK — OPTIMIZATION STRATEGIES
// ============================================================================
//  torch.nonzero(mask), np.argwhere, x[mask] indexing, sparse attention
//  masks, active-voxel lists: compaction whose output is the POSITION of
//  each true element, here as (row, col) pairs in row-major order (the
//  order torch.nonzero guarantees). Mask: 8192 x 8192 (64M elements).
//
//  What is NEW vs value compaction:
//    1. The output is generated from the position (no payload to read).
//    2. The input can be compressed to 1 BIT per element (8x less to read);
//       counting becomes __popc on 32-bit words and emitting becomes
//       iterating over set bits (__ffs, w &= w - 1).
//    3. Row structure: per-row counts + one scan give each row's output
//       offset; a warp can then emit a whole row in order with ballots /
//       shuffles, no global atomics.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_nonzero_optimized.cu -o cmp_nonzero
//  Run:     ./cmp_nonzero
//
//  Strategy list:
//   BASIC
//     1. Thread per byte, one global atomic per true element (unordered)
//     2. Warp-aggregated: 4 bytes per lane, ballots, one atomic per warp step (unordered)
//   ADVANCED
//     3. CUB DeviceSelect::Flagged on a counting iterator (ordered linear indices) + convert to (r, c)
//     4. Row-wise ordered: warp per row counts with __popc on 16-byte loads, CUB scan of row counts,
//        warp per row emits in order with a warp shuffle scan (no atomics)
//     5. Bit-packed mask (1 bit/element): same row-wise scheme on 32-bit words, set-bit iteration
//   COMBINED
//     6. Density sweep 1% / 10% / 50% (clustered blobs + noise)
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <cmath>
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

constexpr int R = 8192, C = 8192;
constexpr int C16 = C / 16;                     // uint4 per row (16 bytes)
constexpr int CW = C / 32;                      // 32-bit words per row in the bit mask
constexpr int BLOCK = 256, WPB = BLOCK / 32;
constexpr unsigned FULL_MASK = 0xffffffffu;

__device__ __forceinline__ int warp_excl_scan(int v, int lane, int& total)
{
    int inc = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(FULL_MASK, inc, o); if (lane >= o) inc += t; }
    total = __shfl_sync(FULL_MASK, inc, 31);
    return inc - v;
}
// number of nonzero bytes in a 32-bit word whose bytes are 0 or 1
__device__ __forceinline__ int bytes_set(unsigned w) { return __popc(w & 0x01010101u); }


// ============================================================
// 1. THREAD PER BYTE + ATOMIC
// ============================================================
// Definition: if mask[i]: out[atomicAdd(&count, 1)] = (i / C, i % C).
// Disadvantages: one atomic per true element on one counter; unordered.

__global__ void __launch_bounds__(BLOCK)
n_atomic(const uint8_t* __restrict__ mask, int2* __restrict__ out, int* __restrict__ count)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (i < static_cast<size_t>(R) * C && mask[i]) out[atomicAdd(count, 1)] = make_int2(static_cast<int>(i / C), static_cast<int>(i % C));
}


// ============================================================
// 2. WARP-AGGREGATED, 4 BYTES PER LANE
// ============================================================
// Definition: each lane loads one 32-bit word (4 mask bytes); 4 ballots;
//   one atomic per warp step for all true elements of 128 bytes.
// Advantages: 4x fewer loads, ~128x fewer atomics. Disadvantages: unordered
//   across warps (byte-position-major inside a warp).

__global__ void __launch_bounds__(BLOCK)
n_warp_agg(const unsigned* __restrict__ mask4, int2* __restrict__ out, int* __restrict__ count, int nwords)
{
    const int lane = threadIdx.x & 31;
    for (int w = blockIdx.x * BLOCK + threadIdx.x; w - lane < nwords; w += gridDim.x * BLOCK) {
        const unsigned v = w < nwords ? mask4[w] : 0u;
        unsigned m[4];
        int total = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) { m[b] = __ballot_sync(FULL_MASK, (v >> (8 * b)) & 0xff); total += __popc(m[b]); }
        int base = 0;
        if (lane == 0 && total) base = atomicAdd(count, total);
        base = __shfl_sync(FULL_MASK, base, 0);
        const unsigned lt = (1u << lane) - 1u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if ((v >> (8 * b)) & 0xff) {
                const size_t i = static_cast<size_t>(w) * 4 + b;
                out[base + __popc(m[b] & lt)] = make_int2(static_cast<int>(i / C), static_cast<int>(i % C));
            }
            base += __popc(m[b]);
        }
    }
}


// ============================================================
// 3. CUB FLAGGED SELECT ON A COUNTING ITERATOR
// ============================================================
// Definition: DeviceSelect::Flagged(counting iterator 0..N-1, flags = mask)
//   writes the linear indices of true elements IN ORDER; a small kernel
//   converts them to (row, col).
// Advantages: ordered, single pass over the mask, library-tuned.
// Disadvantages: 1 byte read per element; an extra index array + convert.

__global__ void __launch_bounds__(BLOCK)
n_linear_to_rc(const long long* __restrict__ lin, const int* __restrict__ count, int2* __restrict__ out)
{
    const int n = *count;
    for (int k = blockIdx.x * BLOCK + threadIdx.x; k < n; k += gridDim.x * BLOCK)
        out[k] = make_int2(static_cast<int>(lin[k] / C), static_cast<int>(lin[k] % C));
}


// ============================================================
// 4. ROW-WISE ORDERED (byte mask)
// ============================================================
// Pass 1 (count): warp per row, 16 uint4 loads per lane, __popc of the
//   0/1 bytes, warp reduction -> row_count[r].
// Scan: CUB ExclusiveSum over the 8,192 row counts -> row_offset[r].
// Pass 2 (emit): warp per row; per step the warp covers 512 bytes (16 per
//   lane); each lane counts its trues, a warp exclusive scan gives its
//   output position, the lane writes its (r, c) pairs in byte order.
// Advantages: ordered, no atomics, coalesced 16-byte loads.
// Disadvantages: the mask is read twice; one warp per row (fine for 8K x 8K).

__global__ void __launch_bounds__(BLOCK)
n_row_count(const uint4* __restrict__ mask16, int* __restrict__ row_count)
{
    const int r = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= R) return;
    int c = 0;
    for (int k = lane; k < C16; k += 32) {
        const uint4 v = __ldg(&mask16[static_cast<size_t>(r) * C16 + k]);
        c += bytes_set(v.x) + bytes_set(v.y) + bytes_set(v.z) + bytes_set(v.w);
    }
    for (int o = 16; o > 0; o >>= 1) c += __shfl_down_sync(FULL_MASK, c, o);
    if (lane == 0) row_count[r] = c;
}

__global__ void __launch_bounds__(BLOCK)
n_row_emit(const uint4* __restrict__ mask16, const int* __restrict__ row_offset, int2* __restrict__ out)
{
    const int r = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= R) return;
    int pos = row_offset[r];
    for (int k0 = 0; k0 < C16; k0 += 32) {
        const int k = k0 + lane;                                  // C16 = 512 is a multiple of 32
        const uint4 v = __ldg(&mask16[static_cast<size_t>(r) * C16 + k]);
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
        const int mine = bytes_set(w[0]) + bytes_set(w[1]) + bytes_set(w[2]) + bytes_set(w[3]);
        int total = 0;
        int p = pos + warp_excl_scan(mine, lane, total);
        if (mine) {
            #pragma unroll
            for (int q = 0; q < 16; ++q)
                if ((w[q >> 2] >> (8 * (q & 3))) & 0xff) out[p++] = make_int2(r, k * 16 + q);
        }
        pos += total;
    }
}


// ============================================================
// 5. BIT-PACKED MASK
// ============================================================
// Definition: bit j of word w in row r = element (r, 32 w + j). Count:
//   __popc per word. Emit: warp per row, lane owns words lane, lane + 32,
//   ...; warp scan of per-lane popcounts; set bits iterated in increasing
//   order with __ffs and w &= w - 1.
// Idea: 8x less input traffic; popc counts 32 elements per instruction.
// Advantages: fastest when the producer can emit bits (comparisons ->
//   __ballot_sync produce exactly this format for free).
// Disadvantages: needs the packed format; emission per set bit is serial
//   within a lane (fine at low density).

__global__ void __launch_bounds__(BLOCK)
n_bits_count(const unsigned* __restrict__ bits, int* __restrict__ row_count)
{
    const int r = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= R) return;
    int c = 0;
    for (int k = lane; k < CW; k += 32) c += __popc(__ldg(&bits[static_cast<size_t>(r) * CW + k]));
    for (int o = 16; o > 0; o >>= 1) c += __shfl_down_sync(FULL_MASK, c, o);
    if (lane == 0) row_count[r] = c;
}

__global__ void __launch_bounds__(BLOCK)
n_bits_emit(const unsigned* __restrict__ bits, const int* __restrict__ row_offset, int2* __restrict__ out)
{
    const int r = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= R) return;
    int pos = row_offset[r];
    for (int k0 = 0; k0 < CW; k0 += 32) {
        const int k = k0 + lane;                                  // CW = 256 is a multiple of 32
        unsigned w = __ldg(&bits[static_cast<size_t>(r) * CW + k]);
        int total = 0;
        int p = pos + warp_excl_scan(__popc(w), lane, total);
        while (w) {
            const int j = __ffs(static_cast<int>(w)) - 1;
            out[p++] = make_int2(r, k * 32 + j);
            w &= w - 1;
        }
        pos += total;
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

static uint64_t fp_pairs(const int2* p, size_t n)
{
    uint64_t h = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t z = (static_cast<uint64_t>(p[i].x) << 32 | static_cast<uint32_t>(p[i].y)) + 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        h += z ^ (z >> 31);
    }
    return h;
}

int main()
{
    const size_t NE = static_cast<size_t>(R) * C;
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
    std::printf("GPU: %s. Mask %d x %d. Gelem/s = mask elements processed per second.\n\n", prop.name, R, C);

    uint8_t* d_mask;
    unsigned* d_bits;
    int2* d_out;
    long long* d_lin;
    int *d_count, *d_rc, *d_ro;
    CUDA_CHECK(cudaMalloc(&d_mask, NE)); CUDA_CHECK(cudaMalloc(&d_bits, NE / 8));
    CUDA_CHECK(cudaMalloc(&d_out, NE * 6 / 10 * 8)); CUDA_CHECK(cudaMalloc(&d_lin, NE * 6 / 10 * 8));   // 50% density + margin
    CUDA_CHECK(cudaMalloc(&d_count, 4)); CUDA_CHECK(cudaMalloc(&d_rc, R * 4)); CUDA_CHECK(cudaMalloc(&d_ro, R * 4));
    thrust::counting_iterator<long long> counter(0);
    size_t b1 = 0, b2 = 0;
    CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, b1, counter, d_mask, d_lin, d_count, static_cast<int>(NE)));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b2, d_rc, d_ro, R));
    const size_t tmp_bytes = std::max(b1, b2);
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    bool all_ok = true;
    std::vector<uint8_t> mask(NE);
    std::vector<unsigned> bits(NE / 32);
    std::vector<int2> ref, got;
    uint32_t s = 17u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s >> 8; };
    for (double density : {0.01, 0.10, 0.50}) {
        // clustered: smooth field thresholded + noise, tuned to the target density
        ref.clear();
        std::fill(bits.begin(), bits.end(), 0u);
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) {
                const double field = 0.5 + 0.5 * std::sin(r * 0.0021) * std::cos(c * 0.0017);
                const double p = std::min(1.0, density * 2.0 * field);
                const bool on = (rnd() / 16777216.0) < p;
                const size_t i = static_cast<size_t>(r) * C + c;
                mask[i] = on;
                if (on) { ref.push_back(make_int2(r, c)); bits[i / 32] |= 1u << (i % 32); }
            }
        CUDA_CHECK(cudaMemcpy(d_mask, mask.data(), NE, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bits, bits.data(), NE / 8, cudaMemcpyHostToDevice));
        const uint64_t ref_fp = fp_pairs(ref.data(), ref.size());
        const unsigned gR = R / WPB;
        auto scan_rows = [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_rc, d_ro, R)); };
        struct S { const char* name; bool ordered; std::function<void()> run; };
        const std::vector<S> st = {
            {"1. Thread per byte + atomic",           false, [&]() { CUDA_CHECK(cudaMemsetAsync(d_count, 0, 4)); n_atomic<<<static_cast<unsigned>((NE + BLOCK - 1) / BLOCK), BLOCK>>>(d_mask, d_out, d_count); }},
            {"2. Warp-aggregated, 4 bytes/lane",      false, [&]() { CUDA_CHECK(cudaMemsetAsync(d_count, 0, 4)); n_warp_agg<<<numSMs * 8, BLOCK>>>(reinterpret_cast<const unsigned*>(d_mask), d_out, d_count, static_cast<int>(NE / 4)); }},
            {"3. CUB Flagged + linear -> (r, c)",     true,  [&]() {
                size_t b = tmp_bytes;
                CUDA_CHECK(cub::DeviceSelect::Flagged(d_tmp, b, counter, d_mask, d_lin, d_count, static_cast<int>(NE)));
                n_linear_to_rc<<<numSMs * 8, BLOCK>>>(d_lin, d_count, d_out); }},
            {"4. Row-wise ordered (byte mask)",       true,  [&]() { n_row_count<<<gR, BLOCK>>>(reinterpret_cast<const uint4*>(d_mask), d_rc); scan_rows();
                                                                    n_row_emit<<<gR, BLOCK>>>(reinterpret_cast<const uint4*>(d_mask), d_ro, d_out); }},
            {"5. Row-wise ordered (bit-packed mask)", true,  [&]() { n_bits_count<<<gR, BLOCK>>>(d_bits, d_rc); scan_rows(); n_bits_emit<<<gR, BLOCK>>>(d_bits, d_ro, d_out); }},
        };
        std::printf("Density %.0f%% (%zu true elements)\n", density * 100, ref.size());
        std::printf("  %-42s %10s %10s %8s %8s\n", "Strategy", "ms", "Gelem/s", "ordered", "valid");
        std::printf("  %s\n", std::string(84, '-').c_str());
        got.resize(ref.size());
        for (const S& x : st) {
            CUDA_CHECK(cudaMemset(d_out, 0xff, ref.size() * 8 + 8));
            x.run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            bool ok = true;
            if (x.name[0] != '4' && x.name[0] != '5') {               // these set the device counter
                int cnt = 0;
                CUDA_CHECK(cudaMemcpy(&cnt, d_count, 4, cudaMemcpyDeviceToHost));
                ok = cnt == static_cast<int>(ref.size());
            } else {
                int last = 0, lastc = 0;
                CUDA_CHECK(cudaMemcpy(&last, d_ro + R - 1, 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&lastc, d_rc + R - 1, 4, cudaMemcpyDeviceToHost));
                ok = last + lastc == static_cast<int>(ref.size());
            }
            if (ok) {
                CUDA_CHECK(cudaMemcpy(got.data(), d_out, ref.size() * 8, cudaMemcpyDeviceToHost));
                ok = x.ordered ? std::memcmp(got.data(), ref.data(), ref.size() * 8) == 0 : fp_pairs(got.data(), got.size()) == ref_fp;
            }
            all_ok = all_ok && ok;
            const float ms = benchmark(x.run);
            std::printf("  %-42s %10.3f %10.2f %8s %8s\n", x.name, ms, NE / (ms * 1e-3) / 1e9, x.ordered ? "yes" : "no", ok ? "yes" : "NO");
        }
        std::printf("\n");
    }
    std::printf("6. Density sweep = the three tables. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_mask), static_cast<void*>(d_bits), static_cast<void*>(d_out), static_cast<void*>(d_lin),
                    static_cast<void*>(d_count), static_cast<void*>(d_rc), static_cast<void*>(d_ro), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — NONZERO / ARGWHERE
// ============================================================================
//
//  #  | Strategy                       | Mask bytes read | Atomics          | Ordered | Use when
//  ---+--------------------------------+-----------------+------------------+---------+---------------------------
//  1  | thread per byte + atomic       | 1 x N           | per true element | no      | never
//  2  | warp-aggregated, 4 B/lane      | 1 x N           | per warp step    | no      | order irrelevant
//  3  | CUB Flagged + convert          | 1 x N           | none             | yes     | generic, library
//  4  | row-wise ordered (bytes)       | 2 x N           | none             | yes     | DEFAULT byte masks
//  5  | row-wise ordered (bits)        | 2 x N / 8       | none             | yes     | DEFAULT if bits available
//
//  THE LESSONS:
//    1. Emit positions directly from where you are; no payload needed.
//    2. Pack masks into bits: popc counts 32 elements per instruction, 8x less traffic.
//    3. Use the problem's structure (rows) to get ordered output from small scans.
// ============================================================================
