# Float histogram: even, non-uniform and weighted bins

Histograms of float data: equal-width bins (computed with arithmetic), arbitrary sorted edges (binary search), and WEIGHTED histograms (sum of weights per bin). Shows that the bin computation can dominate, that constant memory is wrong for data-dependent addresses, and that float atomics are not reproducible.

Program: `histogram_float_optimized` (file `histogram_float_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_float_optimized.cu -o histogram_float_optimized
./histogram_float_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the program ends with the results table and a FINAL COMPARISON TABLE comment.

## Strategies

### 1. One thread, sequential

- **Definition:** Single thread, even bins.
- **Idea:** Reference.
- **What it does:** Loop.
- **Advantages:** Correct.
- **Disadvantages:** No parallelism.
- **Use when:** Validation.

### 2. Even bins, global atomics

- **Definition:** bin = floor((x-lo)*B/(hi-lo)), global atomic.
- **Idea:** Baseline.
- **What it does:** Thread per sample.
- **Advantages:** Simple.
- **Disadvantages:** Contention on the Gaussian peak.
- **Use when:** Never.

### 3. Even bins, shared privatization

- **Definition:** 1024 shared bins per block (4 KB).
- **Idea:** Standard privatization.
- **What it does:** Grid-stride, merge.
- **Advantages:** Fast; bin = one multiply.
- **Disadvantages:** —
- **Use when:** Default for equal-width bins.

### 4. Range bins, edges in global

- **Definition:** 10-step binary search over 1025 edges read with __ldg.
- **Idea:** Arbitrary bins (log, quantile).
- **What it does:** Dependent loads per sample.
- **Advantages:** Any edges.
- **Disadvantages:** Search latency dominates.
- **Use when:** Baseline.

### 5. Range bins, edges in shared

- **Definition:** Edges copied to shared memory once per block.
- **Idea:** Lower-latency loads in the search.
- **What it does:** Branchless fixed-step search on shared memory.
- **Advantages:** Best for non-uniform bins.
- **Disadvantages:** Still 10 steps per sample.
- **Use when:** Default for non-uniform bins.

### 6. Range bins, edges in constant

- **Definition:** Edges in __constant__ memory.
- **Idea:** Shows the limit of constant memory.
- **What it does:** Lanes read different addresses -> serialized.
- **Advantages:** Great only for uniform access.
- **Disadvantages:** Slow for searches.
- **Use when:** Never for data-dependent indices.

### 7. Weighted, float atomics

- **Definition:** hist[bin] += w with float atomicAdd.
- **Idea:** Same structure as counting.
- **What it does:** Shared float atomics then global.
- **Advantages:** Fast.
- **Disadvantages:** Non-associative: bits change run to run.
- **Use when:** Plots, approximate stats.

### 8. Weighted, 64-bit fixed point

- **Definition:** Weights converted to round(w*2^32) and summed with u64 integer atomics.
- **Idea:** Integer addition is associative -> any order, same bits.
- **What it does:** u64 shared atomics, convert at the end.
- **Advantages:** Bitwise reproducible and more accurate.
- **Disadvantages:** Needs a known weight range; 64-bit atomics.
- **Use when:** Reproducible training/eval metrics, tests.

### 9. CUB HistogramEven / HistogramRange

- **Definition:** Library calls for both bin types.
- **Idea:** Baseline.
- **What it does:** —
- **Advantages:** Maintained.
- **Disadvantages:** Counts only (no weights).
- **Use when:** Production.

### 10-11. Determinism + accuracy check

- **Definition:** Weighted strategies run twice; bits compared; error vs double reference.
- **Idea:** Prove the determinism claim.
- **What it does:** memcmp of two runs.
- **Advantages:** Measurable evidence.
- **Disadvantages:** —
- **Use when:** Always test reproducibility claims.

## Results

_Fill in after running: GPU, best strategy, time, GB/s (or Mitems/s), and why it won._
