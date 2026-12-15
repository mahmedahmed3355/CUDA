# K-way merge of sorted runs

Merge K = 8 / 64 / 1,024 sorted runs. On a GPU: a tree of balanced 2-way merges (batched per round) or just sort; quantiles need no merge at all.

Program: `mrg_k_way_merge_optimized` (file `mrg_k_way_merge_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_k_way_merge_optimized.cu -o mrg_k_way_merge_optimized
./mrg_k_way_merge_optimized
```

Every strategy is validated against a CPU reference (std::merge / std::set_* / std::lower_bound / a sequential join) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Radix sort of everything

- **Definition:** Ignore sortedness.
- **Idea:** Data-oblivious.
- **What it does:** CUB.
- **Advantages:** Independent of K.
- **Disadvantages:** Wastes sortedness.
- **Use when:** Large K.

### 2. Tree, launch per pair

- **Definition:** One merge-path grid per pair.
- **Idea:** Simple tree.
- **What it does:** K-1 launches.
- **Advantages:** Simple.
- **Disadvantages:** Launch-bound for large K.
- **Use when:** Small K.

### 3. Tree, launch per round

- **Definition:** All pairs of a round in one grid (tile prefix table).
- **Idea:** Batch independent merges.
- **What it does:** log2 K launches.
- **Advantages:** Balanced, few launches.
- **Disadvantages:** Host builds tables.
- **Use when:** Default small/medium K.

### 4. thrust::merge per pair

- **Definition:** Library per pair.
- **Idea:** Quick solution.
- **What it does:** K-1 calls.
- **Advantages:** No kernel code.
- **Disadvantages:** Call overhead.
- **Use when:** Prototyping.

### 5. K sweep

- **Definition:** 8 / 64 / 1,024.
- **Idea:** Rounds vs radix passes.
- **What it does:** Three tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Picking a method.

### 6. Multi-way selection

- **Definition:** Bisection on value with K binary searches per step.
- **Idea:** Quantiles without merging.
- **What it does:** One block.
- **Advantages:** Tiny cost.
- **Disadvantages:** Order statistics only.
- **Use when:** Median / percentiles.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
