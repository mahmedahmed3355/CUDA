// ============================================================================
//  SPATIAL BINNING (CELL LISTS) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Problem: N = 2M particles in a 3D box, a uniform grid of 64^3 = 262,144
//  cells whose size equals the interaction radius r. Build a CELL LIST:
//      offsets[c] .. offsets[c+1]  = the slots of cell c in `list`
//      list[slot]                  = particle id
//  so that a neighbour query only visits the 27 surrounding cells instead
//  of all N particles. Used in molecular dynamics, SPH fluids, DEM, boids,
//  collision detection, point-cloud processing, radius search.
//
//  A cell list IS a histogram followed by a scan and a scatter:
//      1. COUNT   : histogram of cell ids              (atomics: the histogram pattern)
//      2. SCAN    : exclusive prefix sum of the counts (offsets)
//      3. SCATTER : place every particle id in its cell's slot range
//  ... or a SORT of (cell id, particle id) pairs, which does all three at once.
//
//  What is NEW:
//    1. The histogram feeds a SCATTER: the slot of a particle inside its cell
//       can be captured during the count (the value returned by atomicAdd),
//       so the scatter needs no atomics.
//    2. Cell NUMBERING changes the speed of the CONSUMER: with linear ids
//       (x fastest) cells adjacent in y/z are 64 or 4096 cells apart; with a
//       MORTON (Z-order) code, nearby cells are nearby in memory, so the
//       neighbour query reuses caches better.
//    3. Clustered particles = hot cells (contention in the count) and load
//       imbalance in the query.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_spatial_binning_optimized.cu -o hist_cells
//  Run:     ./hist_cells
//
//  Strategy list (build the cell list):
//   BASIC
//     1. Atomic count -> CUB scan -> atomic scatter (cursor per cell)
//     2. Warp-aggregated count (__match_any_sync) -> scan -> atomic scatter
//   ADVANCED
//     3. Count with RANK CAPTURE (atomicAdd's return value) -> scan -> atomic-free scatter
//     4. Sort-based: CUB SortPairs(cell id, particle id) -> offsets from the sorted keys
//     5. Sort-based with MORTON cell ids
//   COMBINED (consumer: neighbour count within radius r over 27 cells)
//     6. Query on the linear-order cell list
//     7. Query on the Morton-order cell list
//     8. Sweep: uniform vs clustered particles
// ============================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

constexpr int G = 64;                           // cells per axis
constexpr int GBITS = 6;
constexpr int CELLS = G * G * G;                // 262,144 = 2^18
constexpr float BOX = 1.0f;
constexpr int BLOCK = 256;
constexpr unsigned FULL_MASK = 0xffffffffu;

__host__ __device__ __forceinline__ int cell_coord(float p)
{
    const int c = static_cast<int>(p * (G / BOX));               // one rounded multiply: same on CPU and GPU
    return c < 0 ? 0 : (c >= G ? G - 1 : c);
}
__host__ __device__ __forceinline__ unsigned linear_id(int x, int y, int z) { return (static_cast<unsigned>(z) * G + y) * G + x; }
__host__ __device__ __forceinline__ unsigned spread3(unsigned v)   // 6 bits -> every third bit
{
    v &= 0x3fu;
    v = (v | (v << 8)) & 0x0000f00fu;
    v = (v | (v << 4)) & 0x000c30c3u;
    v = (v | (v << 2)) & 0x00249249u;
    return v;
}
__host__ __device__ __forceinline__ unsigned morton_id(int x, int y, int z) { return spread3(x) | (spread3(y) << 1) | (spread3(z) << 2); }

template <bool MORTON>
__host__ __device__ __forceinline__ unsigned cell_of(float4 p)
{
    const int x = cell_coord(p.x), y = cell_coord(p.y), z = cell_coord(p.z);
    return MORTON ? morton_id(x, y, z) : linear_id(x, y, z);
}


// ============================================================
// 1. ATOMIC COUNT / 3. COUNT WITH RANK CAPTURE
// ============================================================
// 1: counts[cell] += 1 with a global atomic (the histogram).
// 3: the same atomic, but its RETURN VALUE (the count before this particle)
//    is stored as rank[i]: the particle's slot inside its cell.
// Advantages (3): the scatter becomes a plain store
//    list[offsets[c] + rank[i]] = i, no second round of atomics.
// Disadvantages: the order inside a cell depends on scheduling
//    (non-deterministic); sort-based (4/5) is stable.

template <bool CAPTURE>
__global__ void __launch_bounds__(BLOCK)
c_count(const float4* __restrict__ pos, int n, unsigned* __restrict__ cell, unsigned* __restrict__ counts, unsigned* __restrict__ rank)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n) return;
    const unsigned c = cell_of<false>(pos[i]);
    cell[i] = c;
    const unsigned r = atomicAdd(&counts[c], 1u);
    if (CAPTURE) rank[i] = r;
}


// ============================================================
// 2. WARP-AGGREGATED COUNT
// ============================================================
// Definition: lanes with the same cell merged by __match_any_sync; the
//   leader adds the group size. Useful when particles are stored roughly
//   in spatial order or are clustered (several lanes in one cell).

__global__ void __launch_bounds__(BLOCK)
c_count_warp(const float4* __restrict__ pos, int n, unsigned* __restrict__ cell, unsigned* __restrict__ counts)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    const unsigned c = i < n ? cell_of<false>(pos[i]) : 0xffffffffu;
    if (i < n) cell[i] = c;
    const unsigned peers = __match_any_sync(FULL_MASK, c);
    if (i < n && (threadIdx.x & 31) == __ffs(static_cast<int>(peers)) - 1) atomicAdd(&counts[c], static_cast<unsigned>(__popc(peers)));
}


// ============================================================
// SCATTER KERNELS
// ============================================================

__global__ void __launch_bounds__(BLOCK)
c_scatter_atomic(const unsigned* __restrict__ cell, int n, unsigned* __restrict__ cursor, int* __restrict__ list)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) list[atomicAdd(&cursor[cell[i]], 1u)] = i;
}

__global__ void __launch_bounds__(BLOCK)
c_scatter_rank(const unsigned* __restrict__ cell, const unsigned* __restrict__ rank, int n,
               const unsigned* __restrict__ offsets, int* __restrict__ list)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) list[offsets[cell[i]] + rank[i]] = i;
}


// ============================================================
// 4 / 5. SORT-BASED (linear or Morton keys)
// ============================================================
// Definition: key[i] = cell id, value[i] = i; CUB radix sort of the pairs
//   on 18 bits; then offsets from the sorted keys: position i sets
//   offsets[c] = i for every cell c with key[i-1] < c <= key[i]
//   (covers empty cells; i = n closes the array with offsets[CELLS] = n).
// Advantages: stable and deterministic; contention-free; the same code
//   produces a Morton-ordered list just by changing the key.
// Disadvantages: a radix sort costs several passes over keys + values.

template <bool MORTON>
__global__ void __launch_bounds__(BLOCK)
c_keys(const float4* __restrict__ pos, int n, unsigned* __restrict__ key, int* __restrict__ val)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) { key[i] = cell_of<MORTON>(pos[i]); val[i] = i; }
}

__global__ void __launch_bounds__(BLOCK)
c_offsets_from_sorted(const unsigned* __restrict__ key, int n, unsigned* __restrict__ offsets)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i > n) return;
    const long long lo = i > 0 ? static_cast<long long>(key[i - 1]) : -1;
    const long long hi = i < n ? static_cast<long long>(key[i]) : CELLS;
    for (long long c = lo + 1; c <= hi; ++c) offsets[c] = static_cast<unsigned>(i);
}


// ============================================================
// 6 / 7. NEIGHBOUR QUERY OVER 27 CELLS
// ============================================================
// Thread s handles the particle in slot s of the cell list (so threads of a
// warp work on the same or neighbouring cells). Positions are first
// gathered into list order (spos) so the inner loop reads contiguous
// memory. Distance: float differences squared and summed in DOUBLE — the
// float->double products are exact, so the result is identical on CPU and
// GPU regardless of FMA contraction.

__global__ void __launch_bounds__(BLOCK)
q_gather(const float4* __restrict__ pos, const int* __restrict__ list, int n, float4* __restrict__ spos)
{
    const int s = blockIdx.x * BLOCK + threadIdx.x;
    if (s < n) spos[s] = pos[list[s]];
}

__host__ __device__ __forceinline__ double dist2(float4 a, float4 b)
{
    const double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;   // float subtraction, then exact squares in double
    return dx * dx + dy * dy + dz * dz;
}

template <bool MORTON>
__global__ void __launch_bounds__(BLOCK)
q_neighbours(const float4* __restrict__ spos, const int* __restrict__ list, const unsigned* __restrict__ offsets,
             int n, double r2, unsigned* __restrict__ out)
{
    const int s = blockIdx.x * BLOCK + threadIdx.x;
    if (s >= n) return;
    const float4 p = spos[s];
    const int cx = cell_coord(p.x), cy = cell_coord(p.y), cz = cell_coord(p.z);
    unsigned cnt = 0;
    for (int dz = -1; dz <= 1; ++dz) {
        const int z = cz + dz;
        if (z < 0 || z >= G) continue;
        for (int dy = -1; dy <= 1; ++dy) {
            const int y = cy + dy;
            if (y < 0 || y >= G) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                const int x = cx + dx;
                if (x < 0 || x >= G) continue;
                const unsigned c = MORTON ? morton_id(x, y, z) : linear_id(x, y, z);
                const unsigned e = offsets[c + 1];
                for (unsigned j = offsets[c]; j < e; ++j)
                    if (j != static_cast<unsigned>(s) && dist2(p, spos[j]) < r2) ++cnt;
            }
        }
    }
    out[list[s]] = cnt;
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

// Check a cell list: offsets must equal the reference, and each cell must hold the same SET of ids.
static bool check_list(const std::vector<unsigned>& offs, std::vector<int> list, const std::vector<float4>& pos, bool morton,
                       const std::vector<unsigned>& ref_counts)
{
    const int n = static_cast<int>(pos.size());
    if (offs[CELLS] != static_cast<unsigned>(n)) return false;
    for (int z = 0; z < G; ++z)
        for (int y = 0; y < G; ++y)
            for (int x = 0; x < G; ++x) {
                const unsigned c = morton ? morton_id(x, y, z) : linear_id(x, y, z);
                if (offs[c + 1] < offs[c] || offs[c + 1] - offs[c] != ref_counts[linear_id(x, y, z)]) return false;
                for (unsigned s = offs[c]; s < offs[c + 1]; ++s) {
                    const int id = list[s];
                    if (id < 0 || id >= n || (morton ? cell_of<true>(pos[id]) : cell_of<false>(pos[id])) != c) return false;
                }
            }
    std::sort(list.begin(), list.end());                          // a permutation of 0..n-1
    for (int i = 0; i < n; ++i) if (list[i] != i) return false;
    return true;
}

int main()
{
    const int N = 1 << 21;
    const double cell = BOX / G, r2 = cell * cell;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s. N = %d particles, grid %d^3 = %d cells, radius = cell size.\n\n", prop.name, N, G, CELLS);

    float4* d_pos;
    float4* d_spos;
    unsigned *d_cell, *d_counts, *d_offsets, *d_cursor, *d_rank, *d_key, *d_key2, *d_out_lin, *d_out_mor;
    int *d_list, *d_val, *d_list_mor;
    CUDA_CHECK(cudaMalloc(&d_pos, N * sizeof(float4))); CUDA_CHECK(cudaMalloc(&d_spos, N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_cell, N * 4)); CUDA_CHECK(cudaMalloc(&d_counts, (CELLS + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_offsets, (CELLS + 1) * 4)); CUDA_CHECK(cudaMalloc(&d_cursor, (CELLS + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_rank, N * 4)); CUDA_CHECK(cudaMalloc(&d_key, N * 4)); CUDA_CHECK(cudaMalloc(&d_key2, N * 4));
    CUDA_CHECK(cudaMalloc(&d_list, N * 4)); CUDA_CHECK(cudaMalloc(&d_val, N * 4)); CUDA_CHECK(cudaMalloc(&d_list_mor, N * 4));
    CUDA_CHECK(cudaMalloc(&d_out_lin, N * 4)); CUDA_CHECK(cudaMalloc(&d_out_mor, N * 4));
    unsigned* d_off_mor;
    CUDA_CHECK(cudaMalloc(&d_off_mor, (CELLS + 1) * 4));

    size_t b1 = 0, b2 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b1, d_counts, d_offsets, CELLS + 1));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, b2, d_key, d_key2, d_val, d_list, N, 0, 3 * GBITS));
    const size_t cub_bytes = std::max(b1, b2);
    void* d_cub = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cub, cub_bytes));

    const unsigned gN = (N + BLOCK - 1) / BLOCK, gN1 = (N + 1 + BLOCK - 1) / BLOCK;
    auto scan = [&]() { size_t b = cub_bytes; CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub, b, d_counts, d_offsets, CELLS + 1)); };
    auto sorted = [&](bool morton, unsigned* offs, int* list) {
        if (morton) c_keys<true><<<gN, BLOCK>>>(d_pos, N, d_key, d_val); else c_keys<false><<<gN, BLOCK>>>(d_pos, N, d_key, d_val);
        size_t b = cub_bytes;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_cub, b, d_key, d_key2, d_val, list, N, 0, 3 * GBITS));
        c_offsets_from_sorted<<<gN1, BLOCK>>>(d_key2, N, offs);
    };
    struct S { const char* name; bool morton; std::function<void()> run; };
    const std::vector<S> st = {
        {"1. Atomic count -> scan -> atomic scatter", false, [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_counts, 0, (CELLS + 1) * 4));
            c_count<false><<<gN, BLOCK>>>(d_pos, N, d_cell, d_counts, d_rank);
            scan();
            CUDA_CHECK(cudaMemcpyAsync(d_cursor, d_offsets, (CELLS + 1) * 4, cudaMemcpyDeviceToDevice));
            c_scatter_atomic<<<gN, BLOCK>>>(d_cell, N, d_cursor, d_list); }},
        {"2. Warp-agg count -> scan -> atomic scatter", false, [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_counts, 0, (CELLS + 1) * 4));
            c_count_warp<<<gN, BLOCK>>>(d_pos, N, d_cell, d_counts);
            scan();
            CUDA_CHECK(cudaMemcpyAsync(d_cursor, d_offsets, (CELLS + 1) * 4, cudaMemcpyDeviceToDevice));
            c_scatter_atomic<<<gN, BLOCK>>>(d_cell, N, d_cursor, d_list); }},
        {"3. Count + rank capture -> scan -> plain scatter", false, [&]() {
            CUDA_CHECK(cudaMemsetAsync(d_counts, 0, (CELLS + 1) * 4));
            c_count<true><<<gN, BLOCK>>>(d_pos, N, d_cell, d_counts, d_rank);
            scan();
            c_scatter_rank<<<gN, BLOCK>>>(d_cell, d_rank, N, d_offsets, d_list); }},
        {"4. Sort pairs (linear ids)", false, [&]() { sorted(false, d_offsets, d_list); }},
        {"5. Sort pairs (Morton ids)", true, [&]() { sorted(true, d_off_mor, d_list_mor); }},
    };

    bool all_ok = true;
    for (int dist = 0; dist < 2; ++dist) {
        // uniform, or clustered: half the particles in 32 Gaussian blobs (sigma 0.04)
        std::vector<float4> pos(N);
        uint32_t s = 2718u + dist;
        auto u01 = [&]() { s = s * 1664525u + 1013904223u; return ((s >> 8) + 0.5) / 16777216.0; };
        std::vector<float4> centers(32);
        for (auto& c : centers) c = make_float4(static_cast<float>(0.1 + 0.8 * u01()), static_cast<float>(0.1 + 0.8 * u01()), static_cast<float>(0.1 + 0.8 * u01()), 0.f);
        auto gauss = [&]() { return (u01() + u01() + u01() + u01() - 2.0) * 1.7320508; };
        for (int i = 0; i < N; ++i) {
            float x, y, z;
            if (dist == 1 && u01() < 0.5) {
                const float4 c = centers[static_cast<int>(u01() * 32) % 32];
                x = static_cast<float>(c.x + 0.04 * gauss()); y = static_cast<float>(c.y + 0.04 * gauss()); z = static_cast<float>(c.z + 0.04 * gauss());
            } else { x = static_cast<float>(u01()); y = static_cast<float>(u01()); z = static_cast<float>(u01()); }
            auto clampf = [](float v) { return std::min(0.99999f, std::max(0.0f, v)); };
            pos[i] = make_float4(clampf(x), clampf(y), clampf(z), 0.f);
        }
        std::vector<unsigned> ref_counts(CELLS, 0);
        for (const float4& p : pos) ref_counts[cell_of<false>(p)]++;
        const unsigned maxc = *std::max_element(ref_counts.begin(), ref_counts.end());
        CUDA_CHECK(cudaMemcpy(d_pos, pos.data(), N * sizeof(float4), cudaMemcpyHostToDevice));

        std::printf("%s particles (max %u per cell, mean %.1f)\n", dist == 0 ? "UNIFORM" : "CLUSTERED", maxc, static_cast<double>(N) / CELLS);
        std::printf("  %-48s %10s %12s %8s\n", "Build strategy", "ms", "Mpart/s", "valid");
        std::printf("  %s\n", std::string(82, '-').c_str());
        std::vector<unsigned> offs(CELLS + 1);
        std::vector<int> list(N);
        for (const S& x : st) {
            x.run();
            CUDA_KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(offs.data(), x.morton ? d_off_mor : d_offsets, (CELLS + 1) * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(list.data(), x.morton ? d_list_mor : d_list, N * 4, cudaMemcpyDeviceToHost));
            const bool ok = check_list(offs, list, pos, x.morton, ref_counts);
            all_ok = all_ok && ok;
            const float ms = benchmark(x.run);
            std::printf("  %-48s %10.3f %12.1f %8s\n", x.name, ms, N / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
        }

        // ---- 6 / 7: neighbour query on both layouts (lists from 4 and 5 are current) ----
        st[3].run(); st[4].run();
        CUDA_CHECK(cudaDeviceSynchronize());
        auto qLin = [&]() { q_gather<<<gN, BLOCK>>>(d_pos, d_list, N, d_spos); q_neighbours<false><<<gN, BLOCK>>>(d_spos, d_list, d_offsets, N, r2, d_out_lin); };
        auto qMor = [&]() { q_gather<<<gN, BLOCK>>>(d_pos, d_list_mor, N, d_spos); q_neighbours<true><<<gN, BLOCK>>>(d_spos, d_list_mor, d_off_mor, N, r2, d_out_mor); };
        const float msL = benchmark(qLin);
        std::vector<unsigned> outL(N), outM(N);
        qLin(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(outL.data(), d_out_lin, N * 4, cudaMemcpyDeviceToHost));
        const float msM = benchmark(qMor);
        qMor(); CUDA_KERNEL_CHECK(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(outM.data(), d_out_mor, N * 4, cudaMemcpyDeviceToHost));
        // CPU reference for 4096 particles via a host cell list (same dist2)
        std::vector<unsigned> hoff(CELLS + 1, 0);
        for (int c = 0; c < CELLS; ++c) hoff[c + 1] = hoff[c] + ref_counts[c];
        std::vector<unsigned> cur(hoff.begin(), hoff.end() - 1);
        std::vector<int> hlist(N);
        for (int i = 0; i < N; ++i) hlist[cur[cell_of<false>(pos[i])]++] = i;
        bool okQ = outL == outM;
        for (int i = 0; i < N && okQ; i += N / 4096) {
            const int cx = cell_coord(pos[i].x), cy = cell_coord(pos[i].y), cz = cell_coord(pos[i].z);
            unsigned cnt = 0;
            for (int z = std::max(0, cz - 1); z <= std::min(G - 1, cz + 1); ++z)
                for (int y = std::max(0, cy - 1); y <= std::min(G - 1, cy + 1); ++y)
                    for (int x = std::max(0, cx - 1); x <= std::min(G - 1, cx + 1); ++x) {
                        const unsigned c = linear_id(x, y, z);
                        for (unsigned k = hoff[c]; k < hoff[c + 1]; ++k)
                            if (hlist[k] != i && dist2(pos[i], pos[hlist[k]]) < r2) ++cnt;
                    }
            okQ = cnt == outL[i];
        }
        all_ok = all_ok && okQ;
        double mean = 0;
        for (unsigned v : outL) mean += v;
        std::printf("  %-48s %10.3f %12.1f %8s\n", "6. Neighbour query, linear cell order", msL, N / (msL * 1e-3) / 1e6, okQ ? "yes" : "NO");
        std::printf("  %-48s %10.3f %12.1f %8s\n", "7. Neighbour query, Morton cell order", msM, N / (msM * 1e-3) / 1e6, okQ ? "yes" : "NO");
        std::printf("     (mean %.1f neighbours per particle; Morton / linear time = %.2f)\n\n", mean / N, msM / msL);
    }
    std::printf("8. Uniform vs clustered = the two tables above. %s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");

    for (void* p : {static_cast<void*>(d_pos), static_cast<void*>(d_spos), static_cast<void*>(d_cell), static_cast<void*>(d_counts),
                    static_cast<void*>(d_offsets), static_cast<void*>(d_cursor), static_cast<void*>(d_rank), static_cast<void*>(d_key),
                    static_cast<void*>(d_key2), static_cast<void*>(d_list), static_cast<void*>(d_val), static_cast<void*>(d_list_mor),
                    static_cast<void*>(d_out_lin), static_cast<void*>(d_out_mor), static_cast<void*>(d_off_mor), d_cub})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — SPATIAL BINNING (CELL LISTS)
// ============================================================================
//
//  #  | Strategy                         | Atomics                 | Order in cell   | Use when
//  ---+----------------------------------+-------------------------+-----------------+-------------------------------
//  1  | count -> scan -> atomic scatter  | 2 per particle          | random          | simple baseline
//  2  | warp-agg count -> ... scatter    | fewer in count          | random          | clustered / pre-sorted input
//  3  | count + rank capture -> scatter  | 1 per particle          | random          | DEFAULT rebuild every step
//  4  | sort pairs, linear ids           | none                    | stable          | deterministic simulations
//  5  | sort pairs, Morton ids           | none                    | stable, Z-order | when the query dominates
//  6  | query, linear order              | —                       | —               | —
//  7  | query, Morton order              | —                       | —               | better cache reuse in the query
//
//  THE LESSONS:
//    1. Counting sort = histogram + scan + scatter; atomicAdd's return value is
//       the slot, which removes the second atomic pass.
//    2. The cell numbering is a data-layout decision for the CONSUMER.
//    3. Clustered data makes hot cells (count contention) and imbalanced queries.
// ============================================================================
