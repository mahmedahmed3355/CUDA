// ============================================================================
//  GNN NEIGHBOUR AGGREGATION (SpMM)  PUSH (SCATTER) vs PULL (GATHER) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Message passing in graph neural networks (GCN, GraphSAGE, GIN):
//      out[v, :] = sum over edges (u -> v) of H[u, :]          F = 128 fp32 features
//  = sparse adjacency (CSR) x dense feature matrix (SpMM). Graph: 1M nodes,
//  ~22M edges, power-law in-degrees (most nodes 8-24, ~500 hubs with
//  thousands of in-edges), neighbours mostly "nearby" in ID order.
//
//  The two classic formulations:
//    PUSH (scatter): for each EDGE, add H[src] into out[dst]  -> atomics
//    PULL (gather) : for each NODE, sum H[u] over its in-neighbours -> no atomics
//  and the classic problems: load imbalance (hubs), index-load overhead,
//  and locality of the gathered rows (node ORDERING).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo gs_gnn_aggregation_optimized.cu -o gs_gnn -lcusparse
//  Run:     ./gs_gnn
//
//  Strategy list:
//   BASIC
//     1. PUSH: warp per edge, float4 lanes, 4 scalar float atomics into out[dst]
//     2. PULL: warp per destination node (CSR), float4 lanes, sum in registers, one store
//   ADVANCED
//     3. PULL + index broadcast: 32 neighbour ids loaded with ONE coalesced load, then
//        distributed with __shfl_sync (instead of 32 broadcast loads)
//     4. Edge-balanced chunks: warp per 32 consecutive CSR edges, segmented sums, vector
//        atomics only at node boundaries (hubs spread over many warps)
//     5. cuSPARSE SpMM (CSR x dense, row-major) — library baseline
//   COMBINED
//     6. Node ordering: the same graph with RANDOMLY relabelled nodes (locality destroyed)
//        run through strategy 3 -> the cost of poor ordering (why RCM / METIS reordering matters)
// ============================================================================

#include <cuda_runtime.h>
#include <cusparse.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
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
#define CUSPARSE_CHECK(call)                                                 \
    do {                                                                     \
        cusparseStatus_t st__ = (call);                                      \
        if (st__ != CUSPARSE_STATUS_SUCCESS) {                               \
            std::fprintf(stderr, "cuSPARSE error %d (%s:%d)\n",              \
                         static_cast<int>(st__), __FILE__, __LINE__);         \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

constexpr int NN = 1 << 20;                     // nodes
constexpr int F = 128, F4 = F / 4;              // features, float4 per row (= 32 lanes)
constexpr int CHUNK = 32;
constexpr int BLOCK = 256, WPB = BLOCK / 32;
constexpr unsigned FULL_MASK = 0xffffffffu;

__device__ __forceinline__ void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

__device__ __forceinline__ void atomic_add4(float* dst, float4 v)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    atomicAdd(reinterpret_cast<float4*>(dst), v);
#else
    atomicAdd(dst, v.x); atomicAdd(dst + 1, v.y); atomicAdd(dst + 2, v.z); atomicAdd(dst + 3, v.w);
#endif
}


// ============================================================
// 1. PUSH: WARP PER EDGE + ATOMICS
// ============================================================
// Definition: edge e = (src, dst) (COO, any order): lane l loads float4 l
//   of H[src] and atomically adds it into out[dst].
// Idea: edge-parallel: perfect load balance regardless of degrees.
// Advantages: no CSR needed, balanced. Disadvantages: 4 atomics per float4
//   per edge (F atomics per edge); hub destinations contended; result
//   rounding varies between runs; output must be cleared.

__global__ void __launch_bounds__(BLOCK)
k_push(const int* __restrict__ esrc, const int* __restrict__ edst, const float* __restrict__ Hf, float* __restrict__ out, int ne)
{
    const int e = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (e >= ne) return;
    const float4 v = __ldg(&reinterpret_cast<const float4*>(Hf + static_cast<size_t>(__ldg(&esrc[e])) * F)[lane]);
    float* o = out + static_cast<size_t>(__ldg(&edst[e])) * F + 4 * lane;
    atomicAdd(o, v.x); atomicAdd(o + 1, v.y); atomicAdd(o + 2, v.z); atomicAdd(o + 3, v.w);
}


// ============================================================
// 2 / 3. PULL: WARP PER NODE (CSR by destination)
// ============================================================
// 2: lane l accumulates float4 l of every in-neighbour's row; the
//    neighbour id col[e] is loaded by all 32 lanes (a broadcast load per
//    edge). One plain store per node: no atomics, no clear, deterministic.
// 3: the warp loads 32 neighbour ids with ONE coalesced load (lane k gets
//    col[e0 + k]) and hands them out with __shfl_sync: 1 index load per 32
//    edges instead of 32; the row loads of consecutive edges are issued
//    back to back (more memory parallelism).
// Disadvantages (both): a hub with 20,000 in-edges is summed by one warp
//   while the rest of the GPU may be idle (load imbalance).

__global__ void __launch_bounds__(BLOCK)
k_pull(const int* __restrict__ rowptr, const int* __restrict__ col, const float* __restrict__ Hf, float* __restrict__ out)
{
    const int v = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (v >= NN) return;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int e = rowptr[v]; e < rowptr[v + 1]; ++e)
        add4(acc, __ldg(&reinterpret_cast<const float4*>(Hf + static_cast<size_t>(__ldg(&col[e])) * F)[lane]));
    reinterpret_cast<float4*>(out + static_cast<size_t>(v) * F)[lane] = acc;
}

__global__ void __launch_bounds__(BLOCK)
k_pull_shfl(const int* __restrict__ rowptr, const int* __restrict__ col, const float* __restrict__ Hf, float* __restrict__ out)
{
    const int v = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (v >= NN) return;
    const int b = rowptr[v], e_end = rowptr[v + 1];
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int e0 = b; e0 < e_end; e0 += 32) {
        const int n = min(32, e_end - e0);
        const int mine = lane < n ? __ldg(&col[e0 + lane]) : 0;
        for (int k = 0; k < n; ++k) {                             // n is warp-uniform
            const int u = __shfl_sync(FULL_MASK, mine, k);
            add4(acc, __ldg(&reinterpret_cast<const float4*>(Hf + static_cast<size_t>(u) * F)[lane]));
        }
    }
    reinterpret_cast<float4*>(out + static_cast<size_t>(v) * F)[lane] = acc;
}


// ============================================================
// 4. EDGE-BALANCED CHUNKS
// ============================================================
// Definition: the CSR edge array (sorted by destination) is cut into
//   chunks of 32 edges; warp c processes chunk c: loads the 32 (dst, src)
//   ids coalesced, accumulates while dst stays the same, and flushes
//   (vector atomics) when dst changes and at the chunk end.
// Idea: equal work per warp (merge-path style SpMM): a hub's 20,000 edges
//   are summed by ~600 warps in parallel, each flushing once.
// Advantages: balanced, ~E/32 + N flushes instead of E atomics.
// Disadvantages: atomics -> non-deterministic rounding; output cleared.

__global__ void __launch_bounds__(BLOCK)
k_chunks(const int* __restrict__ edst_sorted, const int* __restrict__ col, const float* __restrict__ Hf, float* __restrict__ out, int ne)
{
    const int c = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int e0 = c * CHUNK;
    if (e0 >= ne) return;
    const int n = min(CHUNK, ne - e0);
    const int my_dst = lane < n ? __ldg(&edst_sorted[e0 + lane]) : -1;
    const int my_src = lane < n ? __ldg(&col[e0 + lane]) : 0;
    int cur = __shfl_sync(FULL_MASK, my_dst, 0);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < n; ++k) {
        const int d = __shfl_sync(FULL_MASK, my_dst, k), u = __shfl_sync(FULL_MASK, my_src, k);
        if (d != cur) { atomic_add4(out + static_cast<size_t>(cur) * F + 4 * lane, acc); acc = make_float4(0.f, 0.f, 0.f, 0.f); cur = d; }
        add4(acc, __ldg(&reinterpret_cast<const float4*>(Hf + static_cast<size_t>(u) * F)[lane]));
    }
    atomic_add4(out + static_cast<size_t>(cur) * F + 4 * lane, acc);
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
    const int iterations = one_ms > 100.0f ? 2 : (one_ms > 5.0f ? 10 : 30);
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

struct Graph { std::vector<int> rowptr, col, edst; };            // CSR by destination + dst of each CSR edge

static Graph build_csr(const std::vector<int>& src, const std::vector<int>& dst)
{
    Graph g;
    const size_t ne = src.size();
    g.rowptr.assign(NN + 1, 0);
    for (int d : dst) g.rowptr[d + 1]++;
    for (int v = 0; v < NN; ++v) g.rowptr[v + 1] += g.rowptr[v];
    std::vector<int> cur(g.rowptr.begin(), g.rowptr.end() - 1);
    g.col.resize(ne); g.edst.resize(ne);
    for (size_t e = 0; e < ne; ++e) { const int p = cur[dst[e]]++; g.col[p] = src[e]; g.edst[p] = dst[e]; }
    return g;
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    // ---- graph: per destination, 8..24 in-edges (hubs: 2,000..20,000), 80% from nearby ids ----
    uint32_t s = 3u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s >> 1; };
    std::vector<int> esrc, edst;
    esrc.reserve(24u << 20); edst.reserve(24u << 20);
    int max_deg = 0;
    for (int v = 0; v < NN; ++v) {
        const int deg = rnd() % 2048 == 0 ? 2000 + static_cast<int>(rnd() % 18001) : 8 + static_cast<int>(rnd() % 17);
        max_deg = std::max(max_deg, deg);
        for (int k = 0; k < deg; ++k) {
            const int u = rnd() % 5 != 0 ? (v + static_cast<int>(rnd() % 2049) - 1024 + NN) % NN : static_cast<int>(rnd() % NN);
            esrc.push_back(u); edst.push_back(v);
        }
    }
    // shuffle the COO edge list (push strategy gets edges in arbitrary order, as from a data loader)
    for (size_t e = esrc.size() - 1; e > 0; --e) { const size_t j = rnd() % (e + 1); std::swap(esrc[e], esrc[j]); std::swap(edst[e], edst[j]); }
    const int NE = static_cast<int>(esrc.size());
    Graph g = build_csr(esrc, edst);
    std::printf("GPU: %s. Graph: %d nodes, %d edges (mean in-degree %.1f, max %d), F = %d fp32.\n\n", prop.name, NN, NE, double(NE) / NN, max_deg, F);

    std::vector<float> H(static_cast<size_t>(NN) * F);
    for (auto& x : H) x = static_cast<float>((rnd() % 65536) / 65536.0 - 0.5);

    float *d_H, *d_out, *d_ones;
    int *d_rowptr, *d_col, *d_edst_sorted, *d_esrc, *d_edst;
    const size_t fbytes = H.size() * 4;
    CUDA_CHECK(cudaMalloc(&d_H, fbytes)); CUDA_CHECK(cudaMalloc(&d_out, fbytes)); CUDA_CHECK(cudaMalloc(&d_ones, NE * 4ull));
    CUDA_CHECK(cudaMalloc(&d_rowptr, (NN + 1) * 4ull)); CUDA_CHECK(cudaMalloc(&d_col, NE * 4ull)); CUDA_CHECK(cudaMalloc(&d_edst_sorted, NE * 4ull));
    CUDA_CHECK(cudaMalloc(&d_esrc, NE * 4ull)); CUDA_CHECK(cudaMalloc(&d_edst, NE * 4ull));
    auto upload = [&](const Graph& gr, const std::vector<float>& feat) {
        CUDA_CHECK(cudaMemcpy(d_H, feat.data(), fbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rowptr, gr.rowptr.data(), (NN + 1) * 4ull, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_col, gr.col.data(), NE * 4ull, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_edst_sorted, gr.edst.data(), NE * 4ull, cudaMemcpyHostToDevice));
    };
    upload(g, H);
    CUDA_CHECK(cudaMemcpy(d_esrc, esrc.data(), NE * 4ull, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_edst, edst.data(), NE * 4ull, cudaMemcpyHostToDevice));
    {
        std::vector<float> ones(NE, 1.0f);
        CUDA_CHECK(cudaMemcpy(d_ones, ones.data(), NE * 4ull, cudaMemcpyHostToDevice));
    }

    // ---- cuSPARSE SpMM setup ----
    cusparseHandle_t handle;
    CUSPARSE_CHECK(cusparseCreate(&handle));
    cusparseSpMatDescr_t A;
    cusparseDnMatDescr_t Bm, Cm;
    CUSPARSE_CHECK(cusparseCreateCsr(&A, NN, NN, NE, d_rowptr, d_col, d_ones, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CUSPARSE_CHECK(cusparseCreateDnMat(&Bm, NN, F, F, d_H, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    CUSPARSE_CHECK(cusparseCreateDnMat(&Cm, NN, F, F, d_out, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    const float alpha = 1.0f, beta = 0.0f;
    size_t sp_bytes = 0;
    CUSPARSE_CHECK(cusparseSpMM_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, A, Bm,
                                           &beta, Cm, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &sp_bytes));
    void* d_sp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sp, std::max<size_t>(sp_bytes, 1)));

    // ---- reference for sampled nodes ----
    auto check = [&](const Graph& gr, const std::vector<float>& feat, const std::vector<float>& got) {
        for (int v = 0; v < NN; v += 97) {
            for (int f = 0; f < F; ++f) {
                double acc = 0, mag = 0;
                for (int e = gr.rowptr[v]; e < gr.rowptr[v + 1]; ++e) { const double x = feat[static_cast<size_t>(gr.col[e]) * F + f]; acc += x; mag += std::fabs(x); }
                if (std::fabs(got[static_cast<size_t>(v) * F + f] - acc) > 1e-5 * std::max(1.0, mag)) return false;
            }
        }
        return true;
    };

    const unsigned gE = (NE + WPB - 1) / WPB, gN = NN / WPB, gC = ((NE + CHUNK - 1) / CHUNK + WPB - 1) / WPB;
    auto clear = [&]() { CUDA_CHECK(cudaMemsetAsync(d_out, 0, fbytes)); };
    const std::vector<std::pair<const char*, std::function<void()>>> st = {
        {"1. PUSH: warp per edge + scalar atomics", [&]() { clear(); k_push<<<gE, BLOCK>>>(d_esrc, d_edst, d_H, d_out, NE); }},
        {"2. PULL: warp per node (CSR)",           [&]() { k_pull<<<gN, BLOCK>>>(d_rowptr, d_col, d_H, d_out); }},
        {"3. PULL + shuffle index broadcast",      [&]() { k_pull_shfl<<<gN, BLOCK>>>(d_rowptr, d_col, d_H, d_out); }},
        {"4. Edge-balanced 32-edge chunks",        [&]() { clear(); k_chunks<<<gC, BLOCK>>>(d_edst_sorted, d_col, d_H, d_out, NE); }},
        {"5. cuSPARSE SpMM (CSR x dense)",         [&]() { CUSPARSE_CHECK(cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                                                   &alpha, A, Bm, &beta, Cm, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, d_sp)); }},
    };
    bool all_ok = true;
    std::vector<float> got(H.size());
    const double gathered = static_cast<double>(NE) * F * 4;      // bytes of neighbour rows read
    std::printf("  %-46s %10s %14s %8s\n", "Strategy", "ms", "GB/s gathered", "ok");
    std::printf("  %s\n", std::string(84, '-').c_str());
    float ms_ordered = 0;
    for (const auto& [name, run] : st) {
        CUDA_CHECK(cudaMemset(d_out, 0xff, fbytes));              // garbage: pull/SpMM must overwrite everything
        run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, fbytes, cudaMemcpyDeviceToHost));
        const bool ok = check(g, H, got);
        all_ok = all_ok && ok;
        const float ms = benchmark(run);
        if (name[0] == '3') ms_ordered = ms;
        std::printf("  %-46s %10.3f %14.1f %8s\n", name, ms, gathered / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
    }

    // ---- 6. node ordering: random relabelling of the same graph ----
    {
        std::vector<int> perm(NN);
        std::iota(perm.begin(), perm.end(), 0);
        for (int v = NN - 1; v > 0; --v) std::swap(perm[v], perm[rnd() % (v + 1)]);
        std::vector<int> s2(NE), d2(NE);
        for (int e = 0; e < NE; ++e) { s2[e] = perm[esrc[e]]; d2[e] = perm[edst[e]]; }
        Graph g2 = build_csr(s2, d2);
        std::vector<float> H2(H.size());
        for (int v = 0; v < NN; ++v) std::memcpy(&H2[static_cast<size_t>(perm[v]) * F], &H[static_cast<size_t>(v) * F], F * 4);
        upload(g2, H2);
        auto run = [&]() { k_pull_shfl<<<gN, BLOCK>>>(d_rowptr, d_col, d_H, d_out); };
        run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, fbytes, cudaMemcpyDeviceToHost));
        const bool ok = check(g2, H2, got);
        all_ok = all_ok && ok;
        const float ms = benchmark(run);
        std::printf("  %-46s %10.3f %14.1f %8s\n", "6. Strategy 3 on randomly relabelled nodes", ms, gathered / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
        std::printf("     (locality-preserving order is %.2fx faster than random order)\n", ms / ms_ordered);
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    CUSPARSE_CHECK(cusparseDestroySpMat(A));
    CUSPARSE_CHECK(cusparseDestroyDnMat(Bm));
    CUSPARSE_CHECK(cusparseDestroyDnMat(Cm));
    CUSPARSE_CHECK(cusparseDestroy(handle));
    for (void* p : {static_cast<void*>(d_H), static_cast<void*>(d_out), static_cast<void*>(d_ones), static_cast<void*>(d_rowptr),
                    static_cast<void*>(d_col), static_cast<void*>(d_edst_sorted), static_cast<void*>(d_esrc), static_cast<void*>(d_edst), d_sp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — GNN AGGREGATION (SpMM)
// ============================================================================
//
//  #  | Strategy                     | Atomics       | Balance        | Index loads      | Deterministic | Use when
//  ---+------------------------------+---------------+----------------+------------------+---------------+----------------------
//  1  | push, warp per edge          | F per edge    | perfect        | 2 per edge       | no            | dynamic edge lists (no CSR)
//  2  | pull, warp per node          | none          | poor on hubs   | 1 broadcast/edge | yes           | regular degrees
//  3  | pull + shuffle broadcast     | none          | poor on hubs   | 1 per 32 edges   | yes           | DEFAULT for regular graphs
//  4  | edge-balanced chunks         | per boundary  | perfect        | 2 per 32 edges   | no            | power-law graphs
//  5  | cuSPARSE SpMM                | library       | library        | library          | library       | baseline / production
//  6  | random node order            | —             | —              | —                | —             | reorder graphs (RCM, METIS)
//
//  THE LESSONS:
//    1. Push = scatter + atomics; pull = gather, deterministic; choose pull when a CSR exists.
//    2. Balance work over EDGES when degrees are skewed.
//    3. Gather locality comes from the node numbering: reorder the graph.
// ============================================================================
