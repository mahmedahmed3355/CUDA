// ============================================================================
//  PAGED KV CACHE (vLLM PagedAttention memory) — GATHER / SCATTER STRATEGIES
// ============================================================================
//  LLM serving stores the attention keys/values of every sequence in fixed
//  size PAGES (blocks of 16 tokens) drawn from one shared pool, like virtual
//  memory. A per-sequence BLOCK TABLE maps logical page j -> physical block.
//    WRITE (scatter): every new token's K/V goes to slot_mapping[t] =
//                     block_table[seq][pos / 16] * 16 + pos % 16
//                     (vLLM's reshape_and_cache kernel).
//    READ  (gather) : attention for a sequence must read its pages wherever
//                     they are in the pool.
//  Sizes: 64 sequences of 256..4096 tokens (~140K tokens), 8 KV heads x 128
//  dims fp16 = 2 KB of K per token (V is identical and omitted).
//
//  What is NEW:
//    1. Gather/scatter of RECORDS (a token = 2 KB) through an indirection
//       table: the irregularity is only at page granularity.
//    2. The cache LAYOUT is a design choice: token-major [blk][slot][head][d]
//       makes the write contiguous; head-major [blk][head][slot][d] makes
//       each head's page a contiguous 4 KB read for attention.
//    3. Fusing the gather into the consumer: attention can read through the
//       block table directly instead of first copying pages to a contiguous
//       buffer.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo gs_paged_kv_cache_optimized.cu -o gs_paged_kv
//  Run:     ./gs_paged_kv
//
//  Strategy list:
//   SCATTER (write all tokens into the pool)
//     1. Thread per fp16 element, token-major layout
//     2. Warp per token, 16-byte copies, token-major layout (the 2 KB record stays contiguous)
//     3. Warp per token, 16-byte copies, head-major layout (8 segments of 256 B per token)
//   GATHER (materialize each sequence contiguously)
//     4a. Block per (sequence, page), uint4, from token-major pages
//     4b. Same from head-major pages
//   CONSUMER (decode attention scores q . k for every cached token)
//     5a. Gather to a contiguous buffer, then a score kernel on it (two passes)
//     5b. Fused: score kernel reads token-major pages through the block table
//     5c. Fused: score kernel reads head-major pages (contiguous 4 KB per head-page)
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>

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

constexpr int NSEQ = 64, H = 8, DH = 128, BS = 16;
constexpr int TOK = H * DH;                     // halves per token = 1024 (2 KB)
constexpr int TOK8 = TOK / 8;                   // uint4 per token = 128
constexpr int DH8 = DH / 8;                     // uint4 per head row = 16
constexpr int MAX_PAGES = 4096 / BS;            // per sequence
constexpr int BLOCK = 256;
constexpr unsigned FULL_MASK = 0xffffffffu;

enum Layout { TOKEN_MAJOR, HEAD_MAJOR };

// element offset of (physical block, slot in block, head, dim 0)
template <Layout L>
__host__ __device__ __forceinline__ size_t cache_off(int blk, int slot, int h)
{
    return L == TOKEN_MAJOR ? ((static_cast<size_t>(blk) * BS + slot) * H + h) * DH
                            : ((static_cast<size_t>(blk) * H + h) * BS + slot) * DH;
}


// ============================================================
// 1 / 2 / 3. SCATTER: reshape_and_cache
// ============================================================
// 1: thread per half: element e of token t -> pool[slot(t)] (2-byte stores,
//    slot recomputed per element).
// 2: warp per token, token-major: the token's 2 KB stays contiguous in the
//    pool, so the warp does 4 fully coalesced 512 B uint4 stores.
// 3: warp per token, head-major: the token is split into 8 pieces of 256 B
//    (one per head), each landing in a different 4 KB head-page.
// Advantages (2): the cheapest write. (3): pays a little on the write to
//   make every attention READ contiguous.

__global__ void __launch_bounds__(BLOCK)
w_elementwise(const __half* __restrict__ knew, const int* __restrict__ slot_map, __half* __restrict__ pool, int ntok)
{
    const size_t e = static_cast<size_t>(blockIdx.x) * BLOCK + threadIdx.x;
    if (e >= static_cast<size_t>(ntok) * TOK) return;
    const int t = static_cast<int>(e / TOK), k = static_cast<int>(e % TOK);
    const int slot = slot_map[t];
    pool[cache_off<TOKEN_MAJOR>(slot / BS, slot % BS, 0) + k] = knew[e];
}

template <Layout L>
__global__ void __launch_bounds__(BLOCK)
w_warp_per_token(const __half* __restrict__ knew, const int* __restrict__ slot_map, __half* __restrict__ pool, int ntok)
{
    const int t = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= ntok) return;
    const int slot = __ldg(&slot_map[t]), blk = slot / BS, s = slot % BS;
    const uint4* src = reinterpret_cast<const uint4*>(knew + static_cast<size_t>(t) * TOK);
    for (int k = lane; k < TOK8; k += 32) {                       // k = h * 16 + chunk
        const int h = k / DH8, c = k % DH8;
        reinterpret_cast<uint4*>(pool + cache_off<L>(blk, s, h))[c] = __ldg(&src[k]);
    }
}


// ============================================================
// 4. GATHER: materialize a sequence contiguously
// ============================================================
// Definition: block (seq, page j): copies the page's up-to-16 tokens to
//   out[start[seq] + 16 j + slot] (token-major contiguous buffer).
// Idea: what a non-paged kernel, a prefix-cache copy, or a swap-out to host
//   needs. Each block reads one page (32 KB) with uint4 loads.
// Disadvantages: an extra copy of the whole cache when done per step.

template <Layout L>
__global__ void __launch_bounds__(BLOCK)
g_materialize(const __half* __restrict__ pool, const int* __restrict__ table, const int* __restrict__ len,
              const int* __restrict__ start, __half* __restrict__ out)
{
    const int seq = blockIdx.y, j = blockIdx.x;
    const int n = len[seq];
    if (j * BS >= n) return;
    const int blk = table[seq * MAX_PAGES + j];
    const int ntok = min(BS, n - j * BS);
    for (int k = threadIdx.x; k < ntok * TOK8; k += BLOCK) {
        const int s = k / TOK8, r = k % TOK8, h = r / DH8, c = r % DH8;
        const uint4 v = __ldg(&reinterpret_cast<const uint4*>(pool + cache_off<L>(blk, s, h))[c]);
        reinterpret_cast<uint4*>(out + (static_cast<size_t>(start[seq]) + j * BS + s) * TOK)[r] = v;
    }
}


// ============================================================
// 5. DECODE SCORES  score[seq][h][j] = q[seq][h] . k[seq][j][h] / sqrt(DH)
// ============================================================
// A half-warp (16 lanes) handles one token: lane l holds q dims 8l..8l+7 and
// loads the matching 16 bytes of k; partial dot products are combined with
// a 4-step xor-shuffle tree. Block = (seq, head): 8 warps x 2 tokens per
// step walk the sequence.
// 5a (CONTIG): reads k from the materialized buffer (after strategy 4).
// 5b/5c (PAGED): token index j -> page table[seq][j / 16], slot j % 16:
//   one extra (cached) table load per token, no copy of the cache at all.
//   Head-major (5c): the 16 tokens of a page for one head are 4 KB
//   contiguous -> consecutive half-warps read consecutive 256 B rows.

template <bool PAGED, Layout L>
__global__ void __launch_bounds__(BLOCK)
s_scores(const __half* __restrict__ kbuf, const int* __restrict__ table, const int* __restrict__ len,
         const int* __restrict__ start, const __half* __restrict__ q, float* __restrict__ score, const int* __restrict__ sstart)
{
    const int seq = blockIdx.x, h = blockIdx.y;
    const int half_id = threadIdx.x >> 4, l = threadIdx.x & 15;   // 16 half-warps per block
    const int n = len[seq];
    const float inv = rsqrtf(static_cast<float>(DH));
    float qv[8];
    {
        const uint4 u = __ldg(&reinterpret_cast<const uint4*>(q + (static_cast<size_t>(seq) * H + h) * DH)[l]);
        const __half* qh = reinterpret_cast<const __half*>(&u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) qv[k] = __half2float(qh[k]);
    }
    for (int j0 = 0; j0 < n; j0 += BLOCK / 16) {                  // uniform loop: every lane runs the shuffles
        const int j = j0 + half_id;
        float part = 0.0f;
        if (j < n) {
            const __half* row;
            if (PAGED) row = kbuf + cache_off<L>(__ldg(&table[seq * MAX_PAGES + j / BS]), j % BS, h);
            else       row = kbuf + (static_cast<size_t>(start[seq]) + j) * TOK + h * DH;
            const uint4 u = __ldg(&reinterpret_cast<const uint4*>(row)[l]);
            const __half* kh = reinterpret_cast<const __half*>(&u);
            #pragma unroll
            for (int k = 0; k < 8; ++k) part = __fmaf_rn(qv[k], __half2float(kh[k]), part);
        }
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) part += __shfl_xor_sync(FULL_MASK, part, o);
        if (j < n && l == 0) score[(static_cast<size_t>(sstart[seq]) + j) * H + h] = part * inv;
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

    // ---- sequences, pages, block tables (physical blocks handed out in random order) ----
    uint32_t s = 4u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s >> 1; };
    std::vector<int> len(NSEQ), start(NSEQ), table(NSEQ * MAX_PAGES, -1);
    int ntok = 0, npages = 0;
    for (int q = 0; q < NSEQ; ++q) { len[q] = 256 + static_cast<int>(rnd() % 3841); start[q] = ntok; ntok += len[q]; npages += (len[q] + BS - 1) / BS; }
    const int nblocks = npages + 256;                             // pool with some free blocks
    std::vector<int> freelist(nblocks);
    for (int b = 0; b < nblocks; ++b) freelist[b] = b;
    for (int b = nblocks - 1; b > 0; --b) std::swap(freelist[b], freelist[rnd() % (b + 1)]);
    std::vector<int> slot_map(ntok);
    int next = 0;
    for (int q = 0; q < NSEQ; ++q) {
        for (int j = 0; j * BS < len[q]; ++j) table[q * MAX_PAGES + j] = freelist[next++];
        for (int p = 0; p < len[q]; ++p) slot_map[start[q] + p] = table[q * MAX_PAGES + p / BS] * BS + p % BS;
    }
    std::printf("GPU: %s. %d sequences, %d cached tokens in %d pages of %d (pool %d blocks), K = %d heads x %d fp16 = %d KB/token.\n\n",
                prop.name, NSEQ, ntok, npages, BS, nblocks, H, DH, TOK * 2 / 1024);

    std::vector<__half> knew(static_cast<size_t>(ntok) * TOK), qh(static_cast<size_t>(NSEQ) * H * DH);
    for (auto& x : knew) x = __float2half(static_cast<float>((rnd() % 65536) / 65536.0 - 0.5));
    for (auto& x : qh) x = __float2half(static_cast<float>((rnd() % 65536) / 65536.0 - 0.5));
    __half *d_knew, *d_poolT, *d_poolH, *d_contig, *d_q;
    int *d_slot, *d_table, *d_len, *d_start;
    float* d_score;
    const size_t pool_elems = static_cast<size_t>(nblocks) * BS * TOK;
    CUDA_CHECK(cudaMalloc(&d_knew, knew.size() * 2)); CUDA_CHECK(cudaMalloc(&d_contig, knew.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_poolT, pool_elems * 2)); CUDA_CHECK(cudaMalloc(&d_poolH, pool_elems * 2));
    CUDA_CHECK(cudaMalloc(&d_q, qh.size() * 2)); CUDA_CHECK(cudaMalloc(&d_score, static_cast<size_t>(ntok) * H * 4));
    CUDA_CHECK(cudaMalloc(&d_slot, ntok * 4)); CUDA_CHECK(cudaMalloc(&d_table, table.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_len, NSEQ * 4)); CUDA_CHECK(cudaMalloc(&d_start, NSEQ * 4));
    CUDA_CHECK(cudaMemcpy(d_knew, knew.data(), knew.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, qh.data(), qh.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slot, slot_map.data(), ntok * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_table, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_len, len.data(), NSEQ * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_start, start.data(), NSEQ * 4, cudaMemcpyHostToDevice));

    const double cache_bytes = static_cast<double>(ntok) * TOK * 2;
    const unsigned gW = (ntok + BLOCK / 32 - 1) / (BLOCK / 32);
    const dim3 gG(MAX_PAGES, NSEQ), gS(NSEQ, H);
    bool all_ok = true;
    std::vector<__half> back(knew.size());
    auto roundtrip_ok = [&]() {                                   // contiguous buffer must equal the original new tokens
        CUDA_CHECK(cudaMemcpy(back.data(), d_contig, back.size() * 2, cudaMemcpyDeviceToHost));
        return std::memcmp(back.data(), knew.data(), back.size() * 2) == 0;
    };
    auto row = [&](const char* name, float ms, double bytes, bool ok) {
        all_ok = all_ok && ok;
        std::printf("  %-50s %10.3f %10.1f %8s\n", name, ms, bytes / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
    };

    std::printf("  %-50s %10s %10s %8s\n", "Strategy", "ms", "GB/s", "exact");
    std::printf("  %s\n", std::string(82, '-').c_str());
    // ---- scatter ----
    {
        auto r1 = [&]() { w_elementwise<<<static_cast<unsigned>((knew.size() + BLOCK - 1) / BLOCK), BLOCK>>>(d_knew, d_slot, d_poolT, ntok); };
        auto r2 = [&]() { w_warp_per_token<TOKEN_MAJOR><<<gW, BLOCK>>>(d_knew, d_slot, d_poolT, ntok); };
        auto r3 = [&]() { w_warp_per_token<HEAD_MAJOR><<<gW, BLOCK>>>(d_knew, d_slot, d_poolH, ntok); };
        auto gT = [&]() { g_materialize<TOKEN_MAJOR><<<gG, BLOCK>>>(d_poolT, d_table, d_len, d_start, d_contig); };
        auto gH = [&]() { g_materialize<HEAD_MAJOR><<<gG, BLOCK>>>(d_poolH, d_table, d_len, d_start, d_contig); };
        CUDA_CHECK(cudaMemset(d_poolT, 0, pool_elems * 2)); r1(); gT(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        row("1. Scatter, thread per half (token-major)", benchmark(r1), 2 * cache_bytes, roundtrip_ok());
        CUDA_CHECK(cudaMemset(d_poolT, 0, pool_elems * 2)); r2(); gT(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        row("2. Scatter, warp per token uint4 (token-major)", benchmark(r2), 2 * cache_bytes, roundtrip_ok());
        CUDA_CHECK(cudaMemset(d_poolH, 0, pool_elems * 2)); r3(); gH(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        row("3. Scatter, warp per token uint4 (head-major)", benchmark(r3), 2 * cache_bytes, roundtrip_ok());
        CUDA_CHECK(cudaMemset(d_contig, 0, knew.size() * 2)); gT(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        row("4a. Gather pages -> contiguous (token-major)", benchmark(gT), 2 * cache_bytes, roundtrip_ok());
        CUDA_CHECK(cudaMemset(d_contig, 0, knew.size() * 2)); gH(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        row("4b. Gather pages -> contiguous (head-major)", benchmark(gH), 2 * cache_bytes, roundtrip_ok());
    }

    // ---- consumer: decode scores ----
    {
        int* d_sstart = d_start;                                  // score rows laid out like the tokens
        std::vector<float> ref(static_cast<size_t>(ntok) * H);
        for (int q = 0; q < NSEQ; ++q)
            for (int h = 0; h < H; ++h)
                for (int j = 0; j < len[q]; ++j) {
                    double acc = 0;
                    for (int d = 0; d < DH; ++d)
                        acc += static_cast<double>(__half2float(qh[(static_cast<size_t>(q) * H + h) * DH + d])) *
                               __half2float(knew[(static_cast<size_t>(start[q]) + j) * TOK + h * DH + d]);
                    ref[(static_cast<size_t>(start[q]) + j) * H + h] = static_cast<float>(acc / std::sqrt(static_cast<double>(DH)));
                }
        auto r5a = [&]() {
            g_materialize<TOKEN_MAJOR><<<gG, BLOCK>>>(d_poolT, d_table, d_len, d_start, d_contig);
            s_scores<false, TOKEN_MAJOR><<<gS, BLOCK>>>(d_contig, d_table, d_len, d_start, d_q, d_score, d_sstart);
        };
        auto r5b = [&]() { s_scores<true, TOKEN_MAJOR><<<gS, BLOCK>>>(d_poolT, d_table, d_len, d_start, d_q, d_score, d_sstart); };
        auto r5c = [&]() { s_scores<true, HEAD_MAJOR><<<gS, BLOCK>>>(d_poolH, d_table, d_len, d_start, d_q, d_score, d_sstart); };
        std::vector<float> got(ref.size()), first;
        const std::vector<std::pair<const char*, std::function<void()>>> st = {
            {"5a. Gather to contiguous + score kernel", r5a},
            {"5b. Fused paged scores (token-major)", r5b},
            {"5c. Fused paged scores (head-major)", r5c}};
        std::printf("\n  Decode scores (GB/s = K cache bytes read / time; 5a also writes and re-reads a copy)\n");
        for (const auto& [name, run] : st) {
            CUDA_CHECK(cudaMemset(d_score, 0, got.size() * 4));
            run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got.data(), d_score, got.size() * 4, cudaMemcpyDeviceToHost));
            double err = 0;
            for (size_t k = 0; k < got.size(); ++k) err = std::max(err, static_cast<double>(std::fabs(got[k] - ref[k])));
            bool ok = err < 1e-4;
            if (first.empty()) first = got;
            else ok = ok && std::memcmp(first.data(), got.data(), got.size() * 4) == 0;   // identical math in all three
            row(name, benchmark(run), cache_bytes, ok);
        }
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_knew), static_cast<void*>(d_poolT), static_cast<void*>(d_poolH), static_cast<void*>(d_contig),
                    static_cast<void*>(d_q), static_cast<void*>(d_score), static_cast<void*>(d_slot), static_cast<void*>(d_table),
                    static_cast<void*>(d_len), static_cast<void*>(d_start)})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — PAGED KV CACHE
// ============================================================================
//
//  #   | Strategy                          | Contiguous unit        | Extra traffic        | Use when
//  ----+-----------------------------------+------------------------+----------------------+------------------------------
//  1   | scatter, thread per half          | 2 B                    | —                    | never
//  2   | scatter, warp/token, token-major  | 2 KB token             | —                    | write-heavy (prefill)
//  3   | scatter, warp/token, head-major   | 256 B head row         | —                    | read-heavy (decode)
//  4   | gather pages -> contiguous        | 2 KB / 256 B           | full copy            | swap-out, prefix copy, legacy kernels
//  5a  | gather + score (2 passes)         | —                      | write + re-read copy | never per decode step
//  5b  | fused paged score, token-major    | 256 B per token-head   | table lookups        | good
//  5c  | fused paged score, head-major     | 4 KB per head-page     | table lookups        | DEFAULT (vLLM-style layout)
//
//  THE LESSONS:
//    1. Indirection at page granularity costs almost nothing if each page is moved with wide loads.
//    2. Choose the layout for the hot side (decode reads), not the cold side (writes).
//    3. Fuse the gather into the consumer: never materialize what you read once.
// ============================================================================
