# Large-bin histogram (64K .. 16M bins)

Bins far beyond shared memory (hash-table sizing, k-mer counting, GROUP BY, wide radix digits). Uniform keys rarely collide; skewed keys do. Hopper clusters (distributed shared memory) multiply the on-chip space.

Program: `histogram_large_bins_optimized` (file `histogram_large_bins_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_large_bins_optimized.cu -o histogram_large_bins_optimized
./histogram_large_bins_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the program ends with the results table and a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Global atomics

- **Definition:** atomicAdd(&hist[key], 1).
- **Idea:** Many bins = few collisions for uniform keys.
- **What it does:** Random L2 atomics.
- **Advantages:** No limit on bins; often near-optimal for uniform keys.
- **Disadvantages:** Skewed keys serialize.
- **Use when:** Default for uniform keys.

### 2. Warp aggregation

- **Definition:** Match equal keys in a warp.
- **Idea:** Help skewed data in one pass.
- **What it does:** Leader atomics.
- **Advantages:** No shared memory.
- **Disadvantages:** Wasted work on uniform keys.
- **Use when:** Skewed keys.

### 3. Multi-pass shared (opt-in)

- **Definition:** Largest chunk that fits opt-in smem (~56K bins on H100), one launch per chunk.
- **Idea:** Shared-memory privatization for any B.
- **What it does:** Re-reads input per pass; skipped above 64 passes.
- **Advantages:** Good for 64K bins.
- **Disadvantages:** Many passes for 1M+.
- **Use when:** B up to ~128K.

### 4. Hot-range privatization

- **Definition:** Low (hot) keys in shared, rest global.
- **Idea:** Privatize only what is contended.
- **What it does:** One pass.
- **Advantages:** Captures most of the skew benefit.
- **Disadvantages:** Needs the hot set.
- **Use when:** Zipf-ranked keys.

### 5. Sort + RLE + scatter

- **Definition:** Radix sort on log2(B) bits, then run lengths.
- **Idea:** No atomics.
- **What it does:** CUB SortKeys + Encode + scatter.
- **Advantages:** Skew-immune, deterministic.
- **Disadvantages:** Sort passes, temp storage.
- **Use when:** Deterministic / sparse output.

### 6. Cluster DSMEM x8 (Hopper)

- **Definition:** 8 blocks of a cluster each own a slice; remote atomics via cluster.map_shared_rank().
- **Idea:** 8x more privatized bins per pass.
- **What it does:** cudaLaunchKernelEx with a cluster attribute; cluster.sync() before/after.
- **Advantages:** Privatization up to ~460K bins.
- **Disadvantages:** sm_90+ only; remote atomics slower than local.
- **Use when:** Large B on H100.

### 7. CUB HistogramEven

- **Definition:** Library call.
- **Idea:** Baseline.
- **What it does:** —
- **Advantages:** Maintained.
- **Disadvantages:** —
- **Use when:** Baseline.

### 8. Sweep

- **Definition:** B = 64K/1M/16M x uniform/Zipf.
- **Idea:** Find the crossovers.
- **What it does:** Full table.
- **Advantages:** —
- **Disadvantages:** Long run time.
- **Use when:** Pick by B and skew.

## Results

_Fill in after running: GPU, best strategy, time, GB/s (or Mitems/s), and why it won._
