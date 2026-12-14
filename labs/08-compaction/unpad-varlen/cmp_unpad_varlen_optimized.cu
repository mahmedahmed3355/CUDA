// ============================================================================
//  UNPAD / PAD FOR VARIABLE-LENGTH BATCHES (FlashAttention varlen) — STRATEGIES
// ============================================================================
//  A batch of B = 64 sequences padded to S_max = 2048 tokens, hidden size
//  D = 1024 fp16: [B, S_max, D] (268 MB), lengths 128 .. 2048. Transformer
//  kernels waste the padded tokens, so serving / training stacks UNPAD:
//      packed[cu_seqlens[b] + s] = x[b, s]   for s < len[b]
//  (cu_seqlens = exclusive prefix sum of lengths, the varlen API of
//  FlashAttention), run the model on the packed [total, D] tensor, and PAD
//  back at the end. A compaction of rows, where the mask has STRUCTURE
//  (a prefix per sequence) that removes the need for a big scan.
//  Also: TOKEN DROPPING (keep a random 50% of tokens per sequence: Mixture-
//  of-Depths, token pruning): the structure is lost, a real scan is needed.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_unpad_varlen_optimized.cu -o cmp_unpad
//  Run:     ./cmp_unpad
//
//  Strategy list:
//   UNPAD (prefix masks)
//     1. Generic: CUB Flagged over the B x S_max token mask -> token index list, then a row gather
//     2. Structured, output-driven: cu_seqlens (64-element scan); warp per OUTPUT token finds its
//        sequence with a binary search over cu_seqlens, copies the row (uint4)
//     3. Structured, input-driven: warp per INPUT token, writes to cu_seqlens[b] + s if s < len[b]
//     4a. Segmented memcpy in one kernel: a sequence's valid rows are CONTIGUOUS on both sides ->
//         block-strided uint4 copy of len[b] x D halves per sequence
//     4b. Same with 64 cudaMemcpyAsync device-to-device calls
//   PAD (inverse)
//     5a. Memset the whole padded tensor + scatter the valid rows (2 passes over the padding)
//     5b. One kernel writes either the row or zeros (padding written once)
//   UNSTRUCTURED MASK
//     6. Token dropping (random 50% per sequence): strategy 1 (generic scan) vs per-sequence
//        counts + scan + warp-per-sequence-chunk ordered fill
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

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

constexpr int B = 64, SMAX = 2048, D = 1024;
constexpr int D8 = D / 8;                       // uint4 per row = 128 (4 per lane)
constexpr int BLOCK = 256, WPB = BLOCK / 32;
constexpr unsigned FULL_MASK = 0xffffffffu;

__device__ __forceinline__ void copy_row(const __half* __restrict__ src, __half* __restrict__ dst, int lane)
{
    const uint4* s = reinterpret_cast<const uint4*>(src);
    uint4* d = reinterpret_cast<uint4*>(dst);
    const uint4 a = __ldg(&s[lane]), b = __ldg(&s[lane + 32]), c = __ldg(&s[lane + 64]), e = __ldg(&s[lane + 96]);
    d[lane] = a; d[lane + 32] = b; d[lane + 64] = c; d[lane + 96] = e;
}


// ============================================================
// 1. GENERIC: FLAGGED TOKEN LIST + ROW GATHER
// ============================================================
// Definition: mask[b * S_max + s] (1 byte per token); CUB Flagged over the
//   token ids gives the ordered list of kept tokens; warp per output row
//   gathers x[token].
// Advantages: works for ANY mask. Disadvantages: a scan over all 131K
//   tokens + an index array; ignores the prefix structure.

__global__ void __launch_bounds__(BLOCK)
u_gather_rows(const __half* __restrict__ x, const int* __restrict__ tok, const int* __restrict__ count, __half* __restrict__ out)
{
    const int r = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= *count) return;
    copy_row(x + static_cast<size_t>(__ldg(&tok[r])) * D, out + static_cast<size_t>(r) * D, lane);
}


// ============================================================
// 2. STRUCTURED, OUTPUT-DRIVEN (binary search in cu_seqlens)
// ============================================================
// Definition: cu = exclusive scan of len (65 entries). Warp per packed row
//   r: b = upper_bound(cu, r) - 1, s = r - cu[b]; copy x[b, s].
// Idea: the 64-entry cu_seqlens array (in L1) replaces a 131K-token scan.
// Advantages: exactly `total` warps, no wasted work.
// Disadvantages: a log2(64) = 6-step search per row (cheap).

__global__ void __launch_bounds__(BLOCK)
u_output_driven(const __half* __restrict__ x, const int* __restrict__ cu, int total, __half* __restrict__ out)
{
    const int r = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= total) return;
    int lo = 0, hi = B;                                           // find b with cu[b] <= r < cu[b + 1]
    while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (__ldg(&cu[mid]) <= r) lo = mid; else hi = mid; }
    const int s = r - __ldg(&cu[lo]);
    copy_row(x + (static_cast<size_t>(lo) * SMAX + s) * D, out + static_cast<size_t>(r) * D, lane);
}


// ============================================================
// 3. STRUCTURED, INPUT-DRIVEN
// ============================================================
// Definition: warp per padded token (b, s); if s < len[b]: copy to
//   cu[b] + s. Padding warps exit immediately.
// Advantages: no search. Disadvantages: launches B x S_max warps
//   (~2x the needed count when half the batch is padding).

__global__ void __launch_bounds__(BLOCK)
u_input_driven(const __half* __restrict__ x, const int* __restrict__ len, const int* __restrict__ cu, __half* __restrict__ out)
{
    const int t = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int b = t / SMAX, s = t % SMAX;
    if (b >= B || s >= __ldg(&len[b])) return;
    copy_row(x + static_cast<size_t>(t) * D, out + (static_cast<size_t>(__ldg(&cu[b])) + s) * D, lane);
}


// ============================================================
// 4a. SEGMENTED MEMCPY IN ONE KERNEL
// ============================================================
// Definition: the valid part of sequence b is ONE contiguous block of
//   len[b] x D halves in x and ONE contiguous block in the output: grid
//   (chunks, B); each block copies a strided range of uint4 of its sequence.
// Idea: recognize the compaction as B contiguous copies -> pure streaming,
//   no per-row index math.
// Advantages: copy bandwidth. Disadvantages: only for prefix masks.

__global__ void __launch_bounds__(BLOCK)
u_segmented_copy(const __half* __restrict__ x, const int* __restrict__ len, const int* __restrict__ cu, __half* __restrict__ out)
{
    const int b = blockIdx.y;
    const size_t n16 = static_cast<size_t>(__ldg(&len[b])) * D8;
    const uint4* s = reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * SMAX * D);
    uint4* d = reinterpret_cast<uint4*>(out + static_cast<size_t>(__ldg(&cu[b])) * D);
    for (size_t k = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; k < n16; k += static_cast<size_t>(gridDim.x) * BLOCK) d[k] = __ldg(&s[k]);
}


// ============================================================
// 5a / 5b. PAD (packed -> padded)
// ============================================================
// 5a: memset the 268 MB padded tensor to 0, then scatter the valid rows
//     (the valid region is written twice).
// 5b: thread per uint4 of the padded tensor: copy if the token is valid,
//     else write zeros -> every byte written exactly once.

__global__ void __launch_bounds__(BLOCK)
p_scatter_valid(const __half* __restrict__ packed, const int* __restrict__ len, const int* __restrict__ cu, __half* __restrict__ x)
{
    const int b = blockIdx.y;
    const size_t n16 = static_cast<size_t>(__ldg(&len[b])) * D8;
    const uint4* s = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(__ldg(&cu[b])) * D);
    uint4* d = reinterpret_cast<uint4*>(x + static_cast<size_t>(b) * SMAX * D);
    for (size_t k = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; k < n16; k += static_cast<size_t>(gridDim.x) * BLOCK) d[k] = __ldg(&s[k]);
}

__global__ void __launch_bounds__(BLOCK)
p_pad_fused(const __half* __restrict__ packed, const int* __restrict__ len, const int* __restrict__ cu, __half* __restrict__ x)
{
    const int b = blockIdx.y;
    const size_t n16 = static_cast<size_t>(SMAX) * D8, valid = static_cast<size_t>(__ldg(&len[b])) * D8;
    const uint4* s = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(__ldg(&cu[b])) * D);
    uint4* d = reinterpret_cast<uint4*>(x + static_cast<size_t>(b) * SMAX * D);
    for (size_t k = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x; k < n16; k += static_cast<size_t>(gridDim.x) * BLOCK)
        d[k] = k < valid ? __ldg(&s[k]) : make_uint4(0u, 0u, 0u, 0u);
}


// ============================================================
// 6. TOKEN DROPPING: PER-SEQUENCE COUNT + SCAN + ORDERED FILL
// ============================================================
// Definition: block per sequence: count kept tokens (BlockReduce over the
//   2048 mask bytes) -> 64 counts -> scan -> block per sequence walks its
//   tokens in chunks of 256: BlockScan of the keep flags gives each kept
//   token its packed row; the block's 8 warps then copy the kept rows
//   (warp per row).
// Idea: use the sequence structure for the scan (64 blocks, block-local
//   scans), keep the generic compaction only inside a sequence.

using BlockScanI = cub::BlockScan<int, BLOCK>;
using BlockReduceI = cub::BlockReduce<int, BLOCK>;

__global__ void __launch_bounds__(BLOCK)
drop_count(const uint8_t* __restrict__ mask, int* __restrict__ cnt)
{
    __shared__ typename BlockReduceI::TempStorage red;
    int c = 0;
    for (int s = threadIdx.x; s < SMAX; s += BLOCK) c += mask[blockIdx.x * SMAX + s];
    const int t = BlockReduceI(red).Sum(c);
    if (threadIdx.x == 0) cnt[blockIdx.x] = t;
}

__global__ void __launch_bounds__(BLOCK)
drop_fill(const __half* __restrict__ x, const uint8_t* __restrict__ mask, const int* __restrict__ off, __half* __restrict__ out)
{
    __shared__ typename BlockScanI::TempStorage scan;
    __shared__ int rows[BLOCK];
    __shared__ int nrows;
    const int b = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int base = off[b];
    for (int s0 = 0; s0 < SMAX; s0 += BLOCK) {
        const int s = s0 + threadIdx.x;
        const int keep = mask[b * SMAX + s];
        int rank = 0, total = 0;
        BlockScanI(scan).ExclusiveSum(keep, rank, total);
        if (keep) rows[rank] = s;
        if (threadIdx.x == 0) nrows = total;
        __syncthreads();
        for (int k = warp; k < nrows; k += WPB)
            copy_row(x + (static_cast<size_t>(b) * SMAX + rows[k]) * D, out + (static_cast<size_t>(base) + k) * D, lane);
        base += total;
        __syncthreads();                                          // rows[] reused next chunk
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

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    const size_t NT = static_cast<size_t>(B) * SMAX;              // padded tokens
    const size_t xbytes = NT * D * 2;

    uint32_t s = 77u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s >> 1; };
    std::vector<int> len(B), cu(B + 1, 0);
    for (int b = 0; b < B; ++b) { len[b] = 128 + static_cast<int>(rnd() % (SMAX - 127)); cu[b + 1] = cu[b] + len[b]; }
    const int total = cu[B];
    std::vector<__half> x(NT * D);
    for (size_t i = 0; i < x.size(); ++i) { const unsigned short u = static_cast<unsigned short>((rnd() & 0x3fff) | 0x2000); std::memcpy(&x[i], &u, 2); }
    std::vector<uint8_t> pmask(NT), dmask(NT);
    for (int b = 0; b < B; ++b) for (int t = 0; t < SMAX; ++t) {
        pmask[static_cast<size_t>(b) * SMAX + t] = t < len[b];
        dmask[static_cast<size_t>(b) * SMAX + t] = t < len[b] && (rnd() & 1);
    }
    std::vector<__half> packed_ref(static_cast<size_t>(total) * D);
    for (int b = 0; b < B; ++b)
        std::memcpy(&packed_ref[static_cast<size_t>(cu[b]) * D], &x[static_cast<size_t>(b) * SMAX * D], static_cast<size_t>(len[b]) * D * 2);
    std::vector<__half> drop_ref;
    for (size_t t = 0; t < NT; ++t) if (dmask[t]) drop_ref.insert(drop_ref.end(), x.begin() + t * D, x.begin() + (t + 1) * D);
    const int dtotal = static_cast<int>(drop_ref.size() / D);
    std::printf("GPU: %s. Batch %d x %d x %d fp16 (%.0f MB padded), %d valid tokens (%.0f%%), %d after token dropping.\n\n",
                prop.name, B, SMAX, D, xbytes / 1e6, total, 100.0 * total / NT, dtotal);

    __half *d_x, *d_out, *d_pad;
    int *d_len, *d_cu, *d_tok, *d_count, *d_dcnt, *d_doff;
    uint8_t *d_pmask, *d_dmask;
    CUDA_CHECK(cudaMalloc(&d_x, xbytes)); CUDA_CHECK(cudaMalloc(&d_out, xbytes)); CUDA_CHECK(cudaMalloc(&d_pad, xbytes));
    CUDA_CHECK(cudaMalloc(&d_len, B * 4)); CUDA_CHECK(cudaMalloc(&d_cu, (B + 1) * 4)); CUDA_CHECK(cudaMalloc(&d_tok, NT * 4));
    CUDA_CHECK(cudaMalloc(&d_count, 4)); CUDA_CHECK(cudaMalloc(&d_dcnt, (B + 1) * 4)); CUDA_CHECK(cudaMalloc(&d_doff, (B + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_pmask, NT)); CUDA_CHECK(cudaMalloc(&d_dmask, NT));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), xbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_len, len.data(), B * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pmask, pmask.data(), NT, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dmask, dmask.data(), NT, cudaMemcpyHostToDevice));
    thrust::counting_iterator<int> ids(0);
    size_t b1 = 0, b2 = 0;
    CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, b1, ids, d_pmask, d_tok, d_count, static_cast<int>(NT)));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b2, d_dcnt, d_doff, B + 1));
    const size_t tmp_bytes = std::max(b1, b2);
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
    // cu_seqlens on the device: scan of [len..., 0]
    int* d_len0 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_len0, (B + 1) * 4));
    CUDA_CHECK(cudaMemset(d_len0, 0, (B + 1) * 4));
    CUDA_CHECK(cudaMemcpy(d_len0, len.data(), B * 4, cudaMemcpyHostToDevice));
    auto make_cu = [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_len0, d_cu, B + 1)); };

    bool all_ok = true;
    std::vector<__half> got(NT * D);
    auto check_packed = [&](const std::vector<__half>& want) {
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, want.size() * 2, cudaMemcpyDeviceToHost));
        return std::memcmp(got.data(), want.data(), want.size() * 2) == 0;
    };
    auto row = [&](const char* name, float ms, double bytes, bool ok) {
        all_ok = all_ok && ok;
        std::printf("  %-54s %10.3f %10.1f %8s\n", name, ms, bytes / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
    };
    const double moved = 2.0 * total * D * 2;                     // valid rows read + written
    const unsigned gRows = (total + WPB - 1) / WPB;
    const dim3 gSeg(64, B);
    std::printf("  %-54s %10s %10s %8s\n", "Strategy", "ms", "GB/s", "exact");
    std::printf("  %s\n", std::string(86, '-').c_str());

    const std::vector<std::pair<const char*, std::function<void()>>> unpad = {
        {"1. Generic: Flagged token list + row gather", [&]() {
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::Flagged(d_tmp, b, ids, d_pmask, d_tok, d_count, static_cast<int>(NT)));
            u_gather_rows<<<gRows, BLOCK>>>(d_x, d_tok, d_count, d_out); }},
        {"2. cu_seqlens + output-driven (binary search)", [&]() { make_cu(); u_output_driven<<<gRows, BLOCK>>>(d_x, d_cu, total, d_out); }},
        {"3. cu_seqlens + input-driven (warp per padded token)", [&]() { make_cu(); u_input_driven<<<static_cast<unsigned>(NT / WPB), BLOCK>>>(d_x, d_len, d_cu, d_out); }},
        {"4a. Segmented memcpy kernel (contiguous per sequence)", [&]() { make_cu(); u_segmented_copy<<<gSeg, BLOCK>>>(d_x, d_len, d_cu, d_out); }},
        {"4b. 64 x cudaMemcpyAsync device-to-device", [&]() {
            for (int b = 0; b < B; ++b)
                CUDA_CHECK(cudaMemcpyAsync(d_out + static_cast<size_t>(cu[b]) * D, d_x + static_cast<size_t>(b) * SMAX * D,
                                           static_cast<size_t>(len[b]) * D * 2, cudaMemcpyDeviceToDevice)); }},
    };
    for (const auto& [name, run] : unpad) {
        CUDA_CHECK(cudaMemset(d_out, 0, xbytes));
        run(); CUDA_KERNEL_CHECK();
        const bool ok = check_packed(packed_ref);
        row(name, benchmark(run), moved, ok);
    }

    // ---------------- pad back (d_out holds the packed tensor) ----------------
    auto check_padded = [&]() {
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_pad, xbytes, cudaMemcpyDeviceToHost));
        for (size_t t = 0; t < NT; ++t) {
            const bool valid = pmask[t];
            for (int k = 0; k < D; ++k) {
                unsigned short g, e = 0;
                std::memcpy(&g, &got[t * D + k], 2);
                if (valid) std::memcpy(&e, &x[t * D + k], 2);
                if (g != e) return false;
            }
        }
        return true;
    };
    {
        auto r5a = [&]() { CUDA_CHECK(cudaMemsetAsync(d_pad, 0, xbytes)); p_scatter_valid<<<gSeg, BLOCK>>>(d_out, d_len, d_cu, d_pad); };
        auto r5b = [&]() { p_pad_fused<<<gSeg, BLOCK>>>(d_out, d_len, d_cu, d_pad); };
        CUDA_CHECK(cudaMemset(d_pad, 0xff, xbytes)); r5a(); CUDA_KERNEL_CHECK();
        row("5a. Pad: memset all + scatter valid rows", benchmark(r5a), static_cast<double>(xbytes) + total * D * 2.0, check_padded());
        CUDA_CHECK(cudaMemset(d_pad, 0xff, xbytes)); r5b(); CUDA_KERNEL_CHECK();
        row("5b. Pad: one kernel writes row or zeros", benchmark(r5b), static_cast<double>(xbytes) + total * D * 2.0, check_padded());
    }

    // ---------------- token dropping ----------------
    {
        std::printf("\n  Token dropping (random 50%% of valid tokens kept per sequence)\n");
        auto r6a = [&]() {
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::Flagged(d_tmp, b, ids, d_dmask, d_tok, d_count, static_cast<int>(NT)));
            u_gather_rows<<<(dtotal + WPB - 1) / WPB, BLOCK>>>(d_x, d_tok, d_count, d_out); };
        auto r6b = [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_dcnt + B, 0, 4));
            drop_count<<<B, BLOCK>>>(d_dmask, d_dcnt);
            size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, b, d_dcnt, d_doff, B + 1));
            drop_fill<<<B, BLOCK>>>(d_x, d_dmask, d_doff, d_out); };
        CUDA_CHECK(cudaMemset(d_out, 0, xbytes)); r6a(); CUDA_KERNEL_CHECK();
        row("6a. Generic Flagged token list + row gather", benchmark(r6a), 2.0 * dtotal * D * 2, check_packed(drop_ref));
        CUDA_CHECK(cudaMemset(d_out, 0, xbytes)); r6b(); CUDA_KERNEL_CHECK();
        row("6b. Per-sequence count + scan + block-ordered fill", benchmark(r6b), 2.0 * dtotal * D * 2, check_packed(drop_ref));
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_out), static_cast<void*>(d_pad), static_cast<void*>(d_len),
                    static_cast<void*>(d_cu), static_cast<void*>(d_tok), static_cast<void*>(d_count), static_cast<void*>(d_dcnt),
                    static_cast<void*>(d_doff), static_cast<void*>(d_pmask), static_cast<void*>(d_dmask), static_cast<void*>(d_len0), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — UNPAD / PAD
// ============================================================================
//
//  #   | Strategy                          | Scan size        | Index math      | Use when
//  ----+-----------------------------------+------------------+-----------------+-------------------------------
//  1   | generic Flagged + gather          | B x S_max tokens | index array     | arbitrary masks
//  2   | cu_seqlens, output-driven         | B                | 6-step search   | good
//  3   | cu_seqlens, input-driven          | B                | none, idle warps| good
//  4a  | segmented memcpy kernel           | B                | none            | DEFAULT unpad / pad
//  4b  | B x cudaMemcpyAsync               | host             | none            | few, long sequences
//  5a  | pad: memset + scatter             | —                | —               | simple
//  5b  | pad: fused row-or-zero            | —                | —               | DEFAULT pad
//  6a  | dropping: generic                 | B x S_max        | index array     | baseline
//  6b  | dropping: per-sequence scan       | B + block scans  | block-local     | structured batches
//
//  THE LESSONS:
//    1. Exploit mask structure: a prefix mask turns compaction into B contiguous copies.
//    2. Scan the small thing (64 lengths), not the big thing (131K tokens).
//    3. Write every output byte once (fused pad) instead of memset + overwrite.
// ============================================================================
