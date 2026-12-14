# LiDAR point-cloud filtering

Range/ground/frustum filter of 8M float4 points and voxel downsampling: compaction of 16-byte records, AoS vs SoA, fused filters.

Program: `cmp_point_cloud_filter_optimized` (file `cmp_point_cloud_filter_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_point_cloud_filter_optimized.cu -o cmp_point_cloud_filter_optimized
./cmp_point_cloud_filter_optimized
```

Every strategy is validated against a CPU reference (exact order for ordered strategies, an order-independent fingerprint for unordered ones) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Atomic per point

- **Definition:** One atomic per kept point.
- **Idea:** Baseline.
- **What it does:** Scattered float4 writes.
- **Advantages:** Simple.
- **Disadvantages:** Contention.
- **Use when:** Never.

### 2. Warp-aggregated

- **Definition:** Ballot + one atomic per warp.
- **Idea:** Fewer atomics.
- **What it does:** Runs of <= 32 records.
- **Advantages:** Simple.
- **Disadvantages:** Unordered.
- **Use when:** Simple unordered.

### 3. Block staging

- **Definition:** Smem staging, one atomic per block, coalesced writes.
- **Idea:** Write coalescing for records.
- **What it does:** Per-warp counts in smem.
- **Advantages:** Best unordered.
- **Disadvantages:** Block syncs.
- **Use when:** Default unordered.

### 4. CUB If on AoS

- **Definition:** Predicate functor on float4.
- **Idea:** Ordered single pass.
- **What it does:** Library.
- **Advantages:** Ordered.
- **Disadvantages:** —
- **Use when:** Default ordered.

### 5. SoA flags + 4 x Flagged

- **Definition:** Flags once, compact each array.
- **Idea:** Predicate once, SoA output.
- **What it does:** 5 passes.
- **Advantages:** SoA-friendly.
- **Disadvantages:** More passes.
- **Use when:** SoA pipelines.

### 6. Fused filter + voxel bitmap

- **Definition:** Predicate then atomicOr first-in-voxel.
- **Idea:** Two compactions in one pass.
- **What it does:** Warp-aggregated emit.
- **Advantages:** One read, no temp.
- **Disadvantages:** Arbitrary representative.
- **Use when:** Filter + downsample.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
