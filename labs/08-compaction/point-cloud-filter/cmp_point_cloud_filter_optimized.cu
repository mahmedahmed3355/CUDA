// ============================================================================
//  POINT-CLOUD FILTERING (LiDAR PRE-PROCESSING) — OPTIMIZATION STRATEGIES
// ============================================================================
//  Autonomous-driving / robotics pipelines filter every LiDAR sweep before
//  detection: keep points inside a range, above the ground, inside the
//  camera frustum, then DOWNSAMPLE to one point per voxel. 8M points
//  (x, y, z, intensity) as float4 (AoS) or as four arrays (SoA).
//    predicate: x^2 + y^2 < 60^2  and  -1.5 < z < 3  and  |y| < x (90 deg frustum)
//    voxel downsample: keep one point per 0.2 m voxel
//
//  What is NEW: 16-byte records (the payload is the element), AoS vs SoA,
//  and FUSING two compactions (predicate + "first point in its voxel")
//  into one pass.
//
//  Build:   nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_point_cloud_filter_optimized.cu -o cmp_points
//  Run:     ./cmp_points
//
//  Strategy list:
//   BASIC
//     1. Thread per point + one global atomic per kept point (unordered)
//     2. Warp-aggregated atomics, float4 records (unordered)
//   ADVANCED
//     3. Block-aggregated: kept points staged in shared memory, one atomic per block,
//        coalesced float4 writes (unordered across blocks)
//     4. CUB DeviceSelect::If on float4 with the predicate functor (ordered, single pass)
//     5. SoA input: flags computed once, then CUB Flagged on each of the 4 arrays (ordered, 5 passes)
//   COMBINED
//     6. Fused filter + voxel downsample: predicate, then a bitmap "first point in voxel"
//        test (atomicOr), warp-aggregated emit — one pass instead of filter + dedup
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
#include <unordered_set>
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

constexpr int NP = 1 << 23;
constexpr int BLOCK = 256;
constexpr int VX = 600, VY = 600, VZ = 23;      // voxel grid: x,y in [-60, 60), z in [-1.5, 3), 0.2 m
constexpr unsigned NVOX = VX * VY * VZ;
constexpr unsigned FULL_MASK = 0xffffffffu;

#ifdef __CUDA_ARCH__
#define MUL(a, b) __fmul_rn((a), (b))
#define ADD(a, b) __fadd_rn((a), (b))
#else
#define MUL(a, b) ((a) * (b))
#define ADD(a, b) ((a) + (b))
#endif

__host__ __device__ __forceinline__ bool keep_point(float x, float y, float z)
{
    return ADD(MUL(x, x), MUL(y, y)) < 3600.0f && z > -1.5f && z < 3.0f && fabsf(y) < x;
}
struct KeepPoint { __host__ __device__ bool operator()(const float4& p) const { return keep_point(p.x, p.y, p.z); } };

__host__ __device__ __forceinline__ unsigned voxel_of(float4 p)
{
    auto cap = [](int v, int hi) { return v > hi ? hi : v; };     // host + device, no min()
    const int ix = cap(static_cast<int>(MUL(ADD(p.x, 60.0f), 5.0f)), VX - 1);
    const int iy = cap(static_cast<int>(MUL(ADD(p.y, 60.0f), 5.0f)), VY - 1);
    const int iz = cap(static_cast<int>(MUL(ADD(p.z, 1.5f), 5.0f)), VZ - 1);
    return (static_cast<unsigned>(iz) * VY + iy) * VX + ix;
}


// ============================================================
// 1 / 2. ATOMIC AND WARP-AGGREGATED APPEND OF float4 RECORDS
// ============================================================

__global__ void __launch_bounds__(BLOCK)
p_atomic(const float4* __restrict__ in, float4* __restrict__ out, int* __restrict__ count)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= NP) return;
    const float4 p = in[i];
    if (keep_point(p.x, p.y, p.z)) out[atomicAdd(count, 1)] = p;
}

__device__ __forceinline__ void warp_append4(bool emit, float4 v, float4* __restrict__ out, int* __restrict__ count)
{
    const int lane = threadIdx.x & 31;
    const unsigned m = __ballot_sync(FULL_MASK, emit);
    int base = 0;
    if (lane == 0 && m) base = atomicAdd(count, __popc(m));
    base = __shfl_sync(FULL_MASK, base, 0);
    if (emit) out[base + __popc(m & ((1u << lane) - 1u))] = v;
}

__global__ void __launch_bounds__(BLOCK)
p_warp_agg(const float4* __restrict__ in, float4* __restrict__ out, int* __restrict__ count)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;               // NP is a multiple of BLOCK: full warps
    const float4 p = in[i];
    warp_append4(keep_point(p.x, p.y, p.z), p, out, count);
}


// ============================================================
// 3. BLOCK-AGGREGATED WITH SHARED-MEMORY STAGING
// ============================================================
// Definition: per block of 256 points: ballots + per-warp counts in shared
//   memory give each kept point its rank in the block; points are staged in
//   shared memory; one atomicAdd per block reserves the output range; the
//   block writes the range with consecutive threads -> coalesced float4
//   stores (writes are where filtering usually loses bandwidth).

__global__ void __launch_bounds__(BLOCK)
p_block_staged(const float4* __restrict__ in, float4* __restrict__ out, int* __restrict__ count)
{
    __shared__ float4 stage[BLOCK];
    __shared__ int warp_cnt[BLOCK / 32], warp_off[BLOCK / 32], base;
    const int i = blockIdx.x * BLOCK + threadIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float4 p = in[i];
    const bool k = keep_point(p.x, p.y, p.z);
    const unsigned m = __ballot_sync(FULL_MASK, k);
    if (lane == 0) warp_cnt[warp] = __popc(m);
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0;
        for (int w = 0; w < BLOCK / 32; ++w) { warp_off[w] = run; run += warp_cnt[w]; }
        base = run ? atomicAdd(count, run) : 0;
        warp_cnt[0] = run;                                        // reuse slot 0 as the block total
    }
    __syncthreads();
    if (k) stage[warp_off[warp] + __popc(m & ((1u << lane) - 1u))] = p;
    __syncthreads();
    if (threadIdx.x < warp_cnt[0]) out[base + threadIdx.x] = stage[threadIdx.x];
}


// ============================================================
// 5. SoA: FLAGS ONCE + FLAGGED SELECT PER FIELD
// ============================================================
// Definition: x, y, z, intensity in four arrays; one kernel writes 1-byte
//   flags; CUB DeviceSelect::Flagged runs on each array with the same flags.
// Idea: the predicate reads only x, y, z (12 B) and the outputs stay SoA
//   (what the next kernels want). Disadvantages: 5 passes and 4 scans.

__global__ void __launch_bounds__(BLOCK)
p_flags_soa(const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z, uint8_t* __restrict__ flag)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < NP) flag[i] = keep_point(x[i], y[i], z[i]);
}


// ============================================================
// 6. FUSED FILTER + VOXEL DOWNSAMPLE
// ============================================================
// Definition: if the point passes the predicate, set its voxel's bit with
//   atomicOr; the thread that flipped the bit from 0 is the voxel's
//   representative and emits the point (warp-aggregated).
// Idea: two dependent compactions (filter, then unique-by-voxel) fused
//   into one pass; the 1 MB bitmap stays in L2.
// Advantages: one read of the cloud, no intermediate buffer.
// Disadvantages: which point represents a voxel is arbitrary (first to
//   arrive), unordered output.

__global__ void __launch_bounds__(BLOCK)
p_filter_voxel(const float4* __restrict__ in, unsigned* __restrict__ bits, float4* __restrict__ out, int* __restrict__ count)
{
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    const float4 p = in[i];
    bool emit = false;
    if (keep_point(p.x, p.y, p.z)) {
        const unsigned v = voxel_of(p), bit = 1u << (v & 31);
        emit = !(atomicOr(&bits[v >> 5], bit) & bit);
    }
    warp_append4(emit, p, out, count);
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

static uint64_t fp_points(const float4* p, size_t n)
{
    uint64_t h = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t a, b;
        std::memcpy(&a, &p[i], 8); std::memcpy(&b, reinterpret_cast<const char*>(&p[i]) + 8, 8);
        uint64_t z = a * 0x9e3779b97f4a7c15ull ^ (b + 0x632be59bd9b4e019ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        h += z ^ (z >> 31);
    }
    return h;
}

int main()
{
    int dev = 0, numSMs = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));

    // ---- LiDAR-like cloud: dense near the sensor, ground ring + objects ----
    uint32_t s = 314u;
    auto u01 = [&]() { s = s * 1664525u + 1013904223u; return ((s >> 8) + 0.5) / 16777216.0; };
    std::vector<float4> pts(NP);
    std::vector<float> sx(NP), sy(NP), sz(NP), si(NP);
    for (int i = 0; i < NP; ++i) {
        const double r = 1.5 + 98.5 * u01() * u01(), az = 6.283185307 * u01();
        const double z = u01() < 0.4 ? -1.7 + 0.15 * (u01() - 0.5) : -1.5 + 4.0 * u01();
        pts[i] = make_float4(static_cast<float>(r * std::cos(az)), static_cast<float>(r * std::sin(az)), static_cast<float>(z), static_cast<float>(u01()));
        sx[i] = pts[i].x; sy[i] = pts[i].y; sz[i] = pts[i].z; si[i] = pts[i].w;
    }
    std::vector<float4> ref;
    for (const float4& p : pts) if (keep_point(p.x, p.y, p.z)) ref.push_back(p);
    std::unordered_set<unsigned> occupied;
    for (const float4& p : ref) occupied.insert(voxel_of(p));
    std::printf("GPU: %s. %d points, %zu pass the filter (%.1f%%), %zu occupied 0.2 m voxels.\n\n",
                prop.name, NP, ref.size(), 100.0 * ref.size() / NP, occupied.size());
    const uint64_t ref_fp = fp_points(ref.data(), ref.size());

    float4 *d_in, *d_out;
    float *d_x, *d_y, *d_z, *d_i, *d_ox, *d_oy, *d_oz, *d_oi;
    int* d_count;
    uint8_t* d_flag;
    unsigned* d_bits;
    CUDA_CHECK(cudaMalloc(&d_in, NP * 16ull)); CUDA_CHECK(cudaMalloc(&d_out, NP * 16ull));
    for (float** p : {&d_x, &d_y, &d_z, &d_i, &d_ox, &d_oy, &d_oz, &d_oi}) CUDA_CHECK(cudaMalloc(p, NP * 4ull));
    CUDA_CHECK(cudaMalloc(&d_count, 16)); CUDA_CHECK(cudaMalloc(&d_flag, NP)); CUDA_CHECK(cudaMalloc(&d_bits, (NVOX + 31) / 32 * 4));
    CUDA_CHECK(cudaMemcpy(d_in, pts.data(), NP * 16ull, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, sx.data(), NP * 4ull, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_y, sy.data(), NP * 4ull, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, sz.data(), NP * 4ull, cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(d_i, si.data(), NP * 4ull, cudaMemcpyHostToDevice));
    size_t b1 = 0, b2 = 0;
    CUDA_CHECK(cub::DeviceSelect::If(nullptr, b1, d_in, d_out, d_count, NP, KeepPoint()));
    CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, b2, d_x, d_flag, d_ox, d_count, NP));
    const size_t tmp_bytes = std::max(b1, b2);
    void* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    const unsigned g = NP / BLOCK;
    auto zero = [&]() { CUDA_CHECK(cudaMemsetAsync(d_count, 0, 16)); };
    enum Check { UNORDERED, ORDERED, SOA, VOXEL };
    struct S { const char* name; Check check; std::function<void()> run; };
    const std::vector<S> st = {
        {"1. Thread per point + atomic", UNORDERED, [&]() { zero(); p_atomic<<<g, BLOCK>>>(d_in, d_out, d_count); }},
        {"2. Warp-aggregated, float4 records", UNORDERED, [&]() { zero(); p_warp_agg<<<g, BLOCK>>>(d_in, d_out, d_count); }},
        {"3. Block-aggregated + smem staging", UNORDERED, [&]() { zero(); p_block_staged<<<g, BLOCK>>>(d_in, d_out, d_count); }},
        {"4. CUB DeviceSelect::If (AoS, ordered)", ORDERED, [&]() { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::If(d_tmp, b, d_in, d_out, d_count, NP, KeepPoint())); }},
        {"5. SoA: flags + 4 x CUB Flagged (ordered)", SOA, [&]() {
            p_flags_soa<<<g, BLOCK>>>(d_x, d_y, d_z, d_flag);
            const float* ins[4] = {d_x, d_y, d_z, d_i};
            float* outs[4] = {d_ox, d_oy, d_oz, d_oi};
            for (int f = 0; f < 4; ++f) { size_t b = tmp_bytes; CUDA_CHECK(cub::DeviceSelect::Flagged(d_tmp, b, ins[f], d_flag, outs[f], d_count, NP)); } }},
        {"6. Fused filter + voxel downsample", VOXEL, [&]() {
            zero(); CUDA_CHECK(cudaMemsetAsync(d_bits, 0, (NVOX + 31) / 32 * 4));
            p_filter_voxel<<<g, BLOCK>>>(d_in, d_bits, d_out, d_count); }},
    };
    bool all_ok = true;
    std::vector<float4> got(ref.size());
    std::printf("  %-44s %10s %10s %8s\n", "Strategy", "ms", "Mpts/s", "valid");
    std::printf("  %s\n", std::string(76, '-').c_str());
    for (const S& x : st) {
        x.run();
        CUDA_KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        int cnt = 0;
        CUDA_CHECK(cudaMemcpy(&cnt, d_count, 4, cudaMemcpyDeviceToHost));
        bool ok;
        if (x.check == VOXEL) {
            ok = cnt == static_cast<int>(occupied.size());
            if (ok) {
                std::vector<float4> v(cnt);
                CUDA_CHECK(cudaMemcpy(v.data(), d_out, cnt * 16ull, cudaMemcpyDeviceToHost));
                std::unordered_set<unsigned> seen;
                for (const float4& p : v) ok = ok && keep_point(p.x, p.y, p.z) && seen.insert(voxel_of(p)).second;
                ok = ok && seen == occupied;                       // one valid point per occupied voxel
            }
        } else {
            ok = cnt == static_cast<int>(ref.size());
            if (ok && x.check == SOA) {
                std::vector<float> a(cnt), b(cnt), c(cnt), d(cnt);
                CUDA_CHECK(cudaMemcpy(a.data(), d_ox, cnt * 4ull, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(b.data(), d_oy, cnt * 4ull, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(c.data(), d_oz, cnt * 4ull, cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(d.data(), d_oi, cnt * 4ull, cudaMemcpyDeviceToHost));
                for (int k = 0; k < cnt && ok; ++k) ok = a[k] == ref[k].x && b[k] == ref[k].y && c[k] == ref[k].z && d[k] == ref[k].w;
            } else if (ok) {
                CUDA_CHECK(cudaMemcpy(got.data(), d_out, cnt * 16ull, cudaMemcpyDeviceToHost));
                ok = x.check == ORDERED ? std::memcmp(got.data(), ref.data(), cnt * 16ull) == 0 : fp_points(got.data(), cnt) == ref_fp;
            }
        }
        all_ok = all_ok && ok;
        const float ms = benchmark(x.run);
        std::printf("  %-44s %10.3f %10.0f %8s\n", x.name, ms, NP / (ms * 1e-3) / 1e6, ok ? "yes" : "NO");
    }
    std::printf("\n%s\n", all_ok ? "All strategies correct." : "SOME STRATEGIES FAILED.");
    for (void* p : {static_cast<void*>(d_in), static_cast<void*>(d_out), static_cast<void*>(d_x), static_cast<void*>(d_y),
                    static_cast<void*>(d_z), static_cast<void*>(d_i), static_cast<void*>(d_ox), static_cast<void*>(d_oy),
                    static_cast<void*>(d_oz), static_cast<void*>(d_oi), static_cast<void*>(d_count), static_cast<void*>(d_flag),
                    static_cast<void*>(d_bits), d_tmp})
        CUDA_CHECK(cudaFree(p));
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}


// ============================================================================
//  FINAL COMPARISON TABLE — POINT-CLOUD FILTERING
// ============================================================================
//
//  #  | Strategy                       | Atomics          | Write pattern         | Ordered | Use when
//  ---+--------------------------------+------------------+-----------------------+---------+---------------------------
//  1  | atomic per point               | per kept point   | scattered float4      | no      | never
//  2  | warp-aggregated                | per warp         | runs of <= 32 float4  | no      | simple unordered
//  3  | block-aggregated + staging     | per block        | coalesced block runs  | no      | DEFAULT unordered
//  4  | CUB If on AoS float4           | none             | coalesced             | yes     | DEFAULT ordered
//  5  | SoA flags + 4 x Flagged        | none             | coalesced per field   | yes     | SoA pipelines
//  6  | fused filter + voxel bitmap    | per warp + Or    | runs                  | no      | filter + downsample in one pass
//
//  THE LESSONS:
//    1. With 16-byte records, write coalescing matters: stage in shared memory, write blocks.
//    2. Compute the predicate once (flags) when several arrays must be compacted the same way.
//    3. Chain filters inside one kernel: the voxel "first seen" test is just another predicate.
// ============================================================================
