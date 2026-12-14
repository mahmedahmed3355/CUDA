// ============================================================================
//  BFS FRONTIER COMPACTION (WORK QUEUES) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Breadth-first search processes the graph level by level. Each level
//  expands the current FRONTIER and must produce the next frontier: the
//  newly discovered vertices, each exactly once. Building that list is a
//  compaction with two twists:
//    - elements are discovered dynamically (one vertex can be found by many
//      neighbours -> dedup with atomicCAS on its level)
//    - the frontier size changes by orders of magnitude between levels
//  Graph: 2M vertices, ~32M directed edges (undirected, half local / half
//  random edges -> small world, ~8 levels).
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_bfs_frontier_optimized.cu -o cmp_bfs
//  Run:     ./cmp_bfs
//
//  Strategy list:
//   BASIC
//     1. Status array, no queue: every level scans ALL vertices for level == d (no compaction)
//     2. Queue, thread per frontier vertex, one global atomic per discovered vertex
//   ADVANCED
//     3. Queue, warp per frontier vertex: lanes share the edges, ballot of discoveries,
//        one atomic per warp step (load balance + aggregation)
//     4. Hierarchical queue: discoveries appended to a SHARED-memory queue, one global atomic
//        per block, coalesced copy (with overflow to global)
//     5. Deterministic queue: discovery with plain stores, then flags (level == d+1) and an
//        ordered CUB DeviceSelect::Flagged builds the next queue in vertex order
//   COMBINED
//     6. Direction-optimizing BFS: top-down (strategy 3) while the frontier is small, bottom-up
//        (unvisited vertices look for a parent, early exit) when it is large; queue rebuilt by Flagged
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <queue>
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

constexpr int NV = 1 << 21;
constexpr int HALF_DEG = 8;                     // undirected edges created per vertex
constexpr int INF = INT_MAX;
constexpr int BLOCK = 256, WPB = BLOCK / 32;
constexpr int SQ_CAP = 2048;                    // shared-memory queue capacity per block
constexpr unsigned FULL_MASK = 0xffffffffu;

struct LevelIs { const int* level; int d; __host__ __device__ bool operator()(const int& v) const { return level[v] == d; } };


// ============================================================
// 1. STATUS ARRAY, NO QUEUE
// ============================================================
// Definition: thread per vertex; if level[u] == d, set level[v] = d + 1 for
//   unvisited neighbours (plain stores: every writer writes the same value,
//   a benign race); a flag reports whether anything changed.
// Idea: no compaction at all.
// Disadvantages: every level reads all 2M levels even when the frontier
//   has 1 vertex: O(levels x V) wasted work; load imbalance by degree.

__global__ void __launch_bounds__(BLOCK)
b_status(const int* __restrict__ rowptr, const int* __restrict__ col, int* __restrict__ level, int d, int* __restrict__ changed)
{
    const int u = blockIdx.x * BLOCK + threadIdx.x;
    if (u >= NV || level[u] != d) return;
    bool any = false;
    for (int e = rowptr[u]; e < rowptr[u + 1]; ++e) {
        const int v = col[e];
        if (level[v] == INF) { level[v] = d + 1; any = true; }
    }
    if (any) *changed = 1;
}


// ============================================================
// 2. QUEUE, THREAD PER FRONTIER VERTEX, ATOMIC PER DISCOVERY
// ============================================================
// Definition: thread k expands queue[k]; for each neighbour v, the thread
//   that wins atomicCAS(&level[v], INF, d + 1) appends v with
//   atomicAdd(&next_count, 1).
// Advantages: work proportional to the frontier's edges; each vertex queued
//   exactly once (the CAS dedups). Disadvantages: one contended atomic per
//   discovered vertex; threads with high-degree vertices stall their warp.

__global__ void __launch_bounds__(BLOCK)
b_thread_queue(const int* __restrict__ rowptr, const int* __restrict__ col, int* __restrict__ level, int d,
               const int* __restrict__ queue, int qn, int* __restrict__ next, int* __restrict__ ncount)
{
    const int k = blockIdx.x * BLOCK + threadIdx.x;
    if (k >= qn) return;
    const int u = queue[k];
    for (int e = rowptr[u]; e < rowptr[u + 1]; ++e) {
        const int v = col[e];
        if (level[v] == INF && atomicCAS(&level[v], INF, d + 1) == INF) next[atomicAdd(ncount, 1)] = v;
    }
}


// ============================================================
// 3. QUEUE, WARP PER FRONTIER VERTEX + WARP-AGGREGATED APPEND
// ============================================================
// Definition: warp w expands queue[w]: lane l handles edges l, l+32, ...;
//   discoveries are ballot-ed and appended with one atomic per warp step.
// Idea: edge-level parallelism inside a vertex (degree 16 -> half a warp
//   busy, but no serial per-thread loops) and 32x fewer queue atomics.
// Advantages: robust to degree skew. Disadvantages: lanes idle for
//   low-degree vertices.

__device__ __forceinline__ void warp_push(bool found, int v, int* __restrict__ next, int* __restrict__ ncount)
{
    const int lane = threadIdx.x & 31;
    const unsigned m = __ballot_sync(FULL_MASK, found);
    int base = 0;
    if (lane == 0 && m) base = atomicAdd(ncount, __popc(m));
    base = __shfl_sync(FULL_MASK, base, 0);
    if (found) next[base + __popc(m & ((1u << lane) - 1u))] = v;
}

__global__ void __launch_bounds__(BLOCK)
b_warp_queue(const int* __restrict__ rowptr, const int* __restrict__ col, int* __restrict__ level, int d,
             const int* __restrict__ queue, int qn, int* __restrict__ next, int* __restrict__ ncount)
{
    const int w = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= qn) return;                                          // warp-uniform
    const int u = queue[w], b = rowptr[u], e = rowptr[u + 1];
    for (int e0 = b; e0 < e; e0 += 32) {
        const int ei = e0 + lane;
        int v = 0;
        bool found = false;
        if (ei < e) { v = col[ei]; found = level[v] == INF && atomicCAS(&level[v], INF, d + 1) == INF; }
        warp_push(found, v, next, ncount);
    }
}


// ============================================================
// 4. HIERARCHICAL (SHARED-MEMORY) QUEUE
// ============================================================
// Definition: like 3, but discoveries go to a block-private queue in
//   shared memory (shared atomics, ~free); at the end ONE global atomic
//   reserves the block's range and the block copies its queue with
//   consecutive threads (coalesced). If the shared queue is full, the lane
//   falls back to a direct global append.
// Idea: the classic GPU BFS queue (Luo et al.): two-level aggregation.
// Advantages: fewest global atomics, coalesced writes.

__global__ void __launch_bounds__(BLOCK)
b_block_queue(const int* __restrict__ rowptr, const int* __restrict__ col, int* __restrict__ level, int d,
              const int* __restrict__ queue, int qn, int* __restrict__ next, int* __restrict__ ncount)
{
    __shared__ int sq[SQ_CAP];
    __shared__ int sn, base;
    if (threadIdx.x == 0) sn = 0;
    __syncthreads();
    const int w = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w < qn) {
        const int u = queue[w], b = rowptr[u], e = rowptr[u + 1];
        for (int ei = b + lane; ei < e; ei += 32) {
            const int v = col[ei];
            if (level[v] == INF && atomicCAS(&level[v], INF, d + 1) == INF) {
                const int p = atomicAdd(&sn, 1);
                if (p < SQ_CAP) sq[p] = v; else next[atomicAdd(ncount, 1)] = v;   // overflow path
            }
        }
    }
    __syncthreads();
    const int total = min(sn, SQ_CAP);
    if (threadIdx.x == 0) base = total ? atomicAdd(ncount, total) : 0;
    __syncthreads();
    for (int k = threadIdx.x; k < total; k += BLOCK) next[base + k] = sq[k];
}


// ============================================================
// 5. DETERMINISTIC QUEUE: PLAIN STORES + FLAGGED COMPACTION
// ============================================================
// Definition: expansion writes level[v] = d + 1 with plain stores (benign
//   race, no CAS, no queue writes); then CUB DeviceSelect::Flagged over the
//   vertex ids with predicate level == d + 1 builds the next queue in
//   increasing vertex order.
// Advantages: same queue every run (debuggable, reproducible traversal
//   order); vertex-ordered queues improve locality of the next level.
// Disadvantages: the compaction reads all V levels each level (like 1, but
//   cheaper: 4 B per vertex, coalesced).

__global__ void __launch_bounds__(BLOCK)
b_warp_mark(const int* __restrict__ rowptr, const int* __restrict__ col, int* __restrict__ level, int d,
            const int* __restrict__ queue, int qn)
{
    const int w = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= qn) return;
    const int u = queue[w];
    for (int ei = rowptr[u] + lane; ei < rowptr[u + 1]; ei += 32) {
        const int v = col[ei];
        if (level[v] == INF) level[v] = d + 1;
    }
}


// ============================================================
// 6. BOTTOM-UP STEP (direction-optimizing BFS)
// ============================================================
// Definition: thread per UNVISITED vertex v scans its neighbours and stops
//   at the first u with level[u] == d (v is then at level d + 1).
// Idea (Beamer et al.): when the frontier holds a large share of the graph,
//   most edges point into visited vertices; searching from the unvisited
//   side with EARLY EXIT checks far fewer edges than top-down expansion.
// Advantages: big savings in the middle levels of small-world graphs.
// Disadvantages: needs the heuristic switch; every level visits all
//   unvisited vertices.

__global__ void __launch_bounds__(BLOCK)
b_bottom_up(const int* __restrict__ rowptr, const int* __restrict__ col, int* __restrict__ level, int d)
{
    const int v = blockIdx.x * BLOCK + threadIdx.x;
    if (v >= NV || level[v] != INF) return;
    for (int e = rowptr[v]; e < rowptr[v + 1]; ++e)
        if (level[col[e]] == d) { level[v] = d + 1; return; }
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

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    // ---- undirected small-world graph in CSR ----
    uint32_t s = 2u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s >> 1; };
    std::vector<int> deg(NV, 0), eu, ev;
    eu.reserve(static_cast<size_t>(NV) * HALF_DEG); ev.reserve(static_cast<size_t>(NV) * HALF_DEG);
    for (int u = 0; u < NV; ++u)
        for (int k = 0; k < HALF_DEG; ++k) {
            const int v = k % 2 == 0 ? (u + 1 + static_cast<int>(rnd() % 1000)) % NV : static_cast<int>(rnd() % NV);
            if (v == u) continue;
            eu.push_back(u); ev.push_back(v); ++deg[u]; ++deg[v];
        }
    std::vector<int> rowptr(NV + 1, 0);
    for (int u = 0; u < NV; ++u) rowptr[u + 1] = rowptr[u] + deg[u];
    const int NE = rowptr[NV];
    std::vector<int> col(NE), cur(rowptr.begin(), rowptr.end() - 1);
    for (size_t k = 0; k < eu.size(); ++k) { col[cur[eu[k]]++] = ev[k]; col[cur[ev[k]]++] = eu[k]; }
    // ---- CPU BFS reference ----
    const int SRC = 0;
    std::vector<int> ref(NV, INF), fsize;
    std::queue<int> q;
    ref[SRC] = 0; q.push(SRC);
    while (!q.empty()) {
        const int u = q.front(); q.pop();
        for (int e = rowptr[u]; e < rowptr[u + 1]; ++e) if (ref[col[e]] == INF) { ref[col[e]] = ref[u] + 1; q.push(col[e]); }
    }
    const int depth = *std::max_element(ref.begin(), ref.end());
    fsize.assign(depth + 1, 0);
    for (int l : ref) if (l != INF) fsize[l]++;
    std::printf("GPU: %s. Graph: %d vertices, %d directed edges, BFS depth %d. Frontier sizes:", prop.name, NV, NE, depth);
    for (int f : fsize) std::printf(" %d", f);
    std::printf("\n\n");

    int *d_rowptr, *d_col, *d_level, *d_q0, *d_q1, *d_cnt, *d_changed;
    CUDA_CHECK(cudaMalloc(&d_rowptr, (NV + 1) * 4ull)); CUDA_CHECK(cudaMalloc(&d_col, NE * 4ull)); CUDA_CHECK(cudaMalloc(&d_level, NV * 4ull));
    CUDA_CHECK(cudaMalloc(&d_q0, NV * 4ull)); CUDA_CHECK(cudaMalloc(&d_q1, NV * 4ull)); CUDA_CHECK(cudaMalloc(&d_cnt, 4)); CUDA_CHECK(cudaMalloc(&d_changed, 4));
    CUDA_CHECK(cudaMemcpy(d_rowptr, rowptr.data(), (NV + 1) * 4ull, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col, col.data(), NE * 4ull, cudaMemcpyHostToDevice));
    thrust::counting_iterator<int> ids(0);
    size_t tmp_bytes = 0;
    CUDA_CHECK(cub::DeviceSelect::If(nullptr, tmp_bytes, ids, d_q1, d_cnt, NV, LevelIs{d_level, 1}));
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    std::vector<int> inf_once(NV, INF);
    int* d_inf = nullptr;                                          // device copy of the INF array for fast resets
    CUDA_CHECK(cudaMalloc(&d_inf, NV * 4ull));
    CUDA_CHECK(cudaMemcpy(d_inf, inf_once.data(), NV * 4ull, cudaMemcpyHostToDevice));
    auto reset_fast = [&]() {
        CUDA_CHECK(cudaMemcpyAsync(d_level, d_inf, NV * 4ull, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemsetAsync(d_level + SRC, 0, 4));
        CUDA_CHECK(cudaMemsetAsync(d_q0, 0, 4));                   // queue = [SRC] with SRC = 0
    };

    // generic queue-based BFS driver; expand(d, queue, qn, next) then read the count
    auto run_queue = [&](int kind) {
        reset_fast();
        int* qa = d_q0; int* qb = d_q1;
        int qn = 1;
        for (int d = 0; qn > 0; ++d) {
            CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, 4));
            if (kind == 2) b_thread_queue<<<(qn + BLOCK - 1) / BLOCK, BLOCK>>>(d_rowptr, d_col, d_level, d, qa, qn, qb, d_cnt);
            else if (kind == 3) b_warp_queue<<<(qn + WPB - 1) / WPB, BLOCK>>>(d_rowptr, d_col, d_level, d, qa, qn, qb, d_cnt);
            else if (kind == 4) b_block_queue<<<(qn + WPB - 1) / WPB, BLOCK>>>(d_rowptr, d_col, d_level, d, qa, qn, qb, d_cnt);
            else {
                b_warp_mark<<<(qn + WPB - 1) / WPB, BLOCK>>>(d_rowptr, d_col, d_level, d, qa, qn);
                size_t b = tmp_bytes;
                CUDA_CHECK(cub::DeviceSelect::If(d_tmp, b, ids, qb, d_cnt, NV, LevelIs{d_level, d + 1}));
            }
            CUDA_CHECK(cudaMemcpy(&qn, d_cnt, 4, cudaMemcpyDeviceToHost));
            std::swap(qa, qb);
        }
    };
    auto run_status = [&]() {
        reset_fast();
        for (int d = 0;; ++d) {
            CUDA_CHECK(cudaMemsetAsync(d_changed, 0, 4));
            b_status<<<(NV + BLOCK - 1) / BLOCK, BLOCK>>>(d_rowptr, d_col, d_level, d, d_changed);
            int ch = 0;
            CUDA_CHECK(cudaMemcpy(&ch, d_changed, 4, cudaMemcpyDeviceToHost));
            if (!ch) break;
        }
    };
    auto run_diropt = [&]() {
        reset_fast();
        int* qa = d_q0; int* qb = d_q1;
        int qn = 1, visited = 1;
        for (int d = 0; qn > 0; ++d) {
            const bool bottom_up = qn > NV / 20 && visited < NV / 2 + NV / 4;   // Beamer-style switch
            CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, 4));
            if (bottom_up) {
                b_bottom_up<<<(NV + BLOCK - 1) / BLOCK, BLOCK>>>(d_rowptr, d_col, d_level, d);
                size_t b = tmp_bytes;
                CUDA_CHECK(cub::DeviceSelect::If(d_tmp, b, ids, qb, d_cnt, NV, LevelIs{d_level, d + 1}));
            } else {
                b_warp_queue<<<(qn + WPB - 1) / WPB, BLOCK>>>(d_rowptr, d_col, d_level, d, qa, qn, qb, d_cnt);
            }
            CUDA_CHECK(cudaMemcpy(&qn, d_cnt, 4, cudaMemcpyDeviceToHost));
            visited += qn;
            std::swap(qa, qb);
        }
    };

    const std::vector<std::pair<const char*, std::function<void()>>> st = {
        {"1. Status array, no queue (scan all V per level)", run_status},
        {"2. Queue, thread per vertex, atomic per discovery", [&]() { run_queue(2); }},
        {"3. Queue, warp per vertex, warp-aggregated append", [&]() { run_queue(3); }},
        {"4. Hierarchical shared-memory queue", [&]() { run_queue(4); }},
        {"5. Plain marks + ordered Flagged queue (determ.)", [&]() { run_queue(5); }},
        {"6. Direction-optimizing (top-down / bottom-up)", run_diropt},
    };
    bool all_ok = true;
    std::vector<int> got(NV);
    std::printf("  %-52s %10s %12s %8s\n", "Strategy", "ms", "GTEPS", "valid");
    std::printf("  %s\n", std::string(86, '-').c_str());
    for (const auto& [name, run] : st) {
        run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got.data(), d_level, NV * 4ull, cudaMemcpyDeviceToHost));
        const bool ok = got == ref;
        all_ok = all_ok && ok;
        const float ms = benchmark(run);
        std::printf("  %-52s %10.3f %12.3f %8s\n", name, ms, NE / (ms * 1e-3) / 1e9, ok ? "yes" : "NO");
    }
    std::printf("\n  GTEPS = traversed edges (all %d) per second; times include the per-level host sync.\n", NE);
    std::printf("%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_rowptr), static_cast<void*>(d_col), static_cast<void*>(d_level), static_cast<void*>(d_q0),
                    static_cast<void*>(d_q1), static_cast<void*>(d_cnt), static_cast<void*>(d_changed), static_cast<void*>(d_inf), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — BFS FRONTIER
// ============================================================================
//
//  #  | Strategy                        | Work per level       | Queue atomics      | Deterministic | Use when
//  ---+---------------------------------+----------------------+--------------------+---------------+------------------------
//  1  | status array, no queue          | all V                | none               | yes (levels)  | tiny graphs only
//  2  | thread per vertex + atomic      | frontier edges       | per discovery      | levels yes    | baseline queue
//  3  | warp per vertex + warp append   | frontier edges       | per warp step      | levels yes    | DEFAULT top-down
//  4  | hierarchical smem queue         | frontier edges       | per block          | levels yes    | large frontiers
//  5  | marks + ordered Flagged queue   | frontier edges + V   | none               | queue too     | reproducible traversal
//  6  | direction-optimizing            | min(top-down, bottom-up) | per warp step  | levels yes    | small-world graphs
//
//  THE LESSONS:
//    1. A dynamic work queue is a compaction of discoveries; dedup with the CAS that claims a vertex.
//    2. Aggregate queue appends (warp -> block) exactly like any compaction.
//    3. When the frontier is huge, flip the filter: search from the unvisited side.
// ============================================================================
