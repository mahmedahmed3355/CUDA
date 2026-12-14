# Top-k selection

k largest of each 128K-logit row (LLM sampling, k = 50) and of one 64M array (k = 1,024). Selection, not sorting: find the k-th key by radix select, filter, sort k.

Program: `srt_top_k_optimized` (file `srt_top_k_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo srt_top_k_optimized.cu -o srt_top_k_optimized
./srt_top_k_optimized
```

Every strategy is validated against a CPU reference (std::sort / std::stable_sort) and timed with CUDA events (the copy that restores the unsorted input is excluded); the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Full segmented sort

- **Definition:** Sort every row, keep k.
- **Idea:** Brute force.
- **What it does:** CUB SegmentedSort pairs.
- **Advantages:** Simple.
- **Disadvantages:** Sorts everything.
- **Use when:** k close to N.

### 2. Segmented radix sort

- **Definition:** Block per row.
- **Idea:** Brute force, row-friendly.
- **What it does:** CUB pairs descending.
- **Advantages:** Simple.
- **Disadvantages:** Sorts everything.
- **Use when:** Baseline.

### 3. Two-stage tiles

- **Definition:** Tile top-k with block sort, then merge candidates.
- **Idea:** Top-k of a union is inside the union of top-ks.
- **What it does:** Two kernels.
- **Advantages:** On chip.
- **Disadvantages:** Still sorts tiles.
- **Use when:** Moderate k.

### 4. Radix select per row

- **Definition:** 4 histogram passes over digits, collect, sort k.
- **Idea:** Selection by digits.
- **What it does:** Block per row, 5 reads.
- **Advantages:** Never sorts the row.
- **Disadvantages:** 5 reads of the row.
- **Use when:** Default batched top-k.

### 5a. Full radix sort (large)

- **Definition:** Sort 64M pairs, keep k.
- **Idea:** Brute force.
- **What it does:** CUB.
- **Advantages:** Simple.
- **Disadvantages:** All passes.
- **Use when:** Need the full order.

### 5b. Device radix select

- **Definition:** Grid-wide histograms, host digit choice, collect, sort k.
- **Idea:** Selection at device scale.
- **What it does:** 4 hist passes + collect.
- **Advantages:** Far less work.
- **Disadvantages:** Host syncs per pass.
- **Use when:** Default large-array top-k.

## Results

_Fill in after running: GPU, best strategy, time, Mkeys/s, and why it won._
