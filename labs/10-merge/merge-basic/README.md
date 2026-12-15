# Merge two sorted arrays

Stable merge of two sorted arrays. Merge path cuts the OUTPUT into equal pieces with a cross-diagonal binary search, so every worker gets the same work for any data.

Program: `mrg_merge_basic_optimized` (file `mrg_merge_basic_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_merge_basic_optimized.cu -o mrg_merge_basic_optimized
./mrg_merge_basic_optimized
```

Every strategy is validated against a CPU reference (std::merge / std::set_* / std::lower_bound / a sequential join) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Sequential

- **Definition:** One thread, two pointers.
- **Idea:** Reference.
- **What it does:** n + m steps.
- **Advantages:** Simple.
- **Disadvantages:** One thread.
- **Use when:** Validation.

### 2. Rank merge

- **Definition:** Position = own index + binary-search rank in the other array.
- **Idea:** Thread per input element.
- **What it does:** lower_bound for A, upper_bound for B (stable).
- **Advantages:** Trivial parallelism.
- **Disadvantages:** log loads per element; scattered writes.
- **Use when:** Tiny inputs.

### 3. Merge path, 8 per thread

- **Definition:** Block per 2,048 outputs; diagonal search; smem staging; per-thread search; serial merge.
- **Idea:** Partition the output.
- **What it does:** Coalesced in and out.
- **Advantages:** Balanced, O(n + m).
- **Disadvantages:** Two-level search.
- **Use when:** Default.

### 4. Merge path, 16 per thread

- **Definition:** Bigger tiles.
- **Idea:** Fewer partitions/searches.
- **What it does:** 4,096-output tiles.
- **Advantages:** Less search overhead.
- **Disadvantages:** More registers/smem.
- **Use when:** Large merges.

### 5. thrust::merge

- **Definition:** Library.
- **Idea:** Production baseline.
- **What it does:** —
- **Advantages:** Maintained.
- **Disadvantages:** Less control.
- **Use when:** Production.

### 6. Input sweep

- **Definition:** Balanced / unbalanced / disjoint / duplicates.
- **Idea:** Merges are data-dependent.
- **What it does:** Four tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Robustness testing.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
