# GROUP BY aggregation (sort vs hash)

SUM and COUNT per key over 32M rows with 1K / 1M / 16M groups: sort + reduce-by-key, or hash + atomics.

Program: `srt_groupby_optimized` (file `srt_groupby_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo srt_groupby_optimized.cu -o srt_groupby_optimized
./srt_groupby_optimized
```

Every strategy is validated against a CPU reference (std::sort / std::stable_sort) and timed with CUDA events (the copy that restores the unsorted input is excluded); the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Sort + ReduceByKey + RLE

- **Definition:** Sort pairs, reduce sums, encode counts.
- **Idea:** Sort plan.
- **What it does:** Two scans after sort.
- **Advantages:** Sorted output.
- **Disadvantages:** Sort cost.
- **Use when:** Baseline sort plan.

### 2. Sort + one struct ReduceByKey

- **Definition:** {sum, count} in one reduction.
- **Idea:** One pass after sort.
- **What it does:** 8-byte values.
- **Advantages:** Fewer passes.
- **Disadvantages:** Sort cost.
- **Use when:** Default sort plan.

### 3. Global hash + compaction

- **Definition:** atomicCAS insert, atomicAdd sum/count, select used slots.
- **Idea:** Hash plan.
- **What it does:** One pass + compaction.
- **Advantages:** No sort.
- **Disadvantages:** Random atomics; contention with few groups.
- **Use when:** Medium group counts.

### 4. Smem pre-aggregation

- **Definition:** Block-private smem table merged into global.
- **Idea:** Privatization for arbitrary keys.
- **What it does:** Shared atomics.
- **Advantages:** Kills contention.
- **Disadvantages:** Groups must fit smem.
- **Use when:** Few groups.

### 5. Dense keys, direct atomics

- **Definition:** sum[id] += v.
- **Idea:** Dictionary-encoded keys.
- **What it does:** No hashing.
- **Advantages:** Fastest.
- **Disadvantages:** Needs dense ids.
- **Use when:** Encoded columns.

### 6. Group-count sweep

- **Definition:** 1K / 1M / 16M.
- **Idea:** Crossover between plans.
- **What it does:** Three tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Query planning.

## Results

_Fill in after running: GPU, best strategy, time, Mkeys/s, and why it won._
