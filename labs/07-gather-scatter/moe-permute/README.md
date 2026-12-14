# MoE token dispatch / combine

Route each token to top-2 of 64 experts: permute rows so each expert's tokens are contiguous (dispatch), then weighted-sum the expert outputs back (combine).

Program: `gs_moe_permute_optimized` (file `gs_moe_permute_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo gs_moe_permute_optimized.cu -o gs_moe_permute_optimized
./gs_moe_permute_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Atomic slots

- **Definition:** Expert histogram, scan, atomic cursor.
- **Idea:** Counting sort with atomic slot = position.
- **What it does:** 3 tiny kernels.
- **Advantages:** Fastest index build.
- **Disadvantages:** Order inside an expert varies.
- **Use when:** Speed first.

### 2. Stable sort

- **Definition:** CUB SortPairs(expert, index).
- **Idea:** Stable radix sort keeps token order.
- **What it does:** Sort + inverse.
- **Advantages:** Deterministic layout.
- **Disadvantages:** Sort cost.
- **Use when:** Reproducibility.

### 3. Dispatch scatter

- **Definition:** Warp per (token, k) pushes X[t].
- **Idea:** Source-driven.
- **What it does:** Each row read k times.
- **Advantages:** Simple.
- **Disadvantages:** Redundant reads.
- **Use when:** —

### 4. Dispatch gather

- **Definition:** Warp per permuted row pulls X[src].
- **Idea:** Destination-driven.
- **What it does:** Writes in order.
- **Advantages:** Sequential writes.
- **Disadvantages:** Redundant reads.
- **Use when:** When writes must be ordered.

### 5. Dispatch fan-out

- **Definition:** Warp per token: read once, write k copies.
- **Idea:** Read each row once.
- **What it does:** Registers hold the row.
- **Advantages:** Fewest bytes.
- **Disadvantages:** Registers.
- **Use when:** Default dispatch.

### 6. Combine scatter-add

- **Definition:** Atomics from each expert row into out[t].
- **Idea:** Expert-driven.
- **What it does:** Clear + float atomics.
- **Advantages:** —
- **Disadvantages:** Atomics, non-deterministic.
- **Use when:** Never.

### 7. Combine gather

- **Definition:** Warp per token sums its k rows in fixed order.
- **Idea:** Token owns its output.
- **What it does:** FMA chain, one store.
- **Advantages:** Deterministic, no atomics, no clear.
- **Disadvantages:** —
- **Use when:** Default combine (fuse residual here).

## Results

_Fill in after running: GPU, best strategy, time, GB/s, and why it won._
