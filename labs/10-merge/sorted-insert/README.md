# Incremental updates of a sorted array

Insert and delete batches in a 64M sorted array: sort the batch and merge; buffer small updates LSM-style; delete with search + compaction.

Program: `mrg_sorted_insert_optimized` (file `mrg_sorted_insert_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_sorted_insert_optimized.cu -o mrg_sorted_insert_optimized
./mrg_sorted_insert_optimized
```

Every strategy is validated against a CPU reference (std::merge / std::set_* / std::lower_bound / a sequential join) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Re-sort N + M

- **Definition:** Concatenate and radix sort.
- **Idea:** Ignore sortedness.
- **What it does:** Full sort.
- **Advantages:** Simple.
- **Disadvantages:** Wasteful for small batches.
- **Use when:** Huge batches.

### 2. Sort batch + merge

- **Definition:** Sort M, merge path into base.
- **Idea:** Exploit sortedness.
- **What it does:** One pass of N + M.
- **Advantages:** Much faster.
- **Disadvantages:** —
- **Use when:** Default insert.

### 3a. Merge every batch

- **Definition:** 16 full merges.
- **Idea:** Always one run.
- **What it does:** Simple reads.
- **Advantages:** Single run for queries.
- **Disadvantages:** N per batch.
- **Use when:** Few batches.

### 3b. LSM level-1 buffer

- **Definition:** Small run absorbs batches; merge into base rarely.
- **Idea:** Amortize big merges.
- **What it does:** 4 instead of 16 big merges.
- **Advantages:** Much cheaper updates.
- **Disadvantages:** Queries must check 2 runs.
- **Use when:** Streams of inserts.

### 4. Delete batch

- **Definition:** Binary search flags + ordered compaction.
- **Idea:** Set difference.
- **What it does:** CUB Flagged.
- **Advantages:** Ordered, simple.
- **Disadvantages:** N log M.
- **Use when:** Default delete.

### 5. Batch-size sweep

- **Definition:** 1K / 1M / 16M.
- **Idea:** Crossover sort vs merge.
- **What it does:** First table.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Picking a method.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
