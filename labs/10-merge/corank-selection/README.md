# Co-rank selection (k-th of a union)

k-th smallest of A u B without merging: co-rank (the merge-path diagonal search) per query, vs merging when queries are many; batched medians of small pairs.

Program: `mrg_corank_selection_optimized` (file `mrg_corank_selection_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_corank_selection_optimized.cu -o mrg_corank_selection_optimized
./mrg_corank_selection_optimized
```

Every strategy is validated against a CPU reference (std::merge / std::set_* / std::lower_bound / a sequential join) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Merge + gather

- **Definition:** Merge everything, read C[k].
- **Idea:** Amortize a merge.
- **What it does:** Merge path + gather.
- **Advantages:** Best for huge Q.
- **Disadvantages:** Full merge.
- **Use when:** Q ~ |A| + |B|.

### 2. Co-rank per query

- **Definition:** Diagonal binary search + one compare.
- **Idea:** Index-space search.
- **What it does:** O(log) per query.
- **Advantages:** No intermediate array.
- **Disadvantages:** Random loads.
- **Use when:** Default few queries.

### 3. Value bisection

- **Definition:** Bisection on value, two counts per step.
- **Idea:** Generalizes to K arrays.
- **What it does:** 32 x 2 searches.
- **Advantages:** Works for many arrays.
- **Disadvantages:** Much slower for 2.
- **Use when:** K > 2 arrays.

### 4. Pair walk

- **Definition:** Two-pointer walk to k.
- **Idea:** Linear.
- **What it does:** Thread per pair.
- **Advantages:** Simple.
- **Disadvantages:** O(k).
- **Use when:** Tiny pairs.

### 5. Pair co-rank

- **Definition:** Co-rank per pair.
- **Idea:** Logarithmic.
- **What it does:** Thread per pair.
- **Advantages:** Fast.
- **Disadvantages:** —
- **Use when:** Default batched pairs.

### 6. Query sweep

- **Definition:** 1K / 1M / 64M queries.
- **Idea:** Merge vs search crossover.
- **What it does:** Table A.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Picking a method.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
