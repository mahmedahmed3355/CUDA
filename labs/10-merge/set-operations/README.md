# Set operations on sorted sets

Intersection, union, difference, symmetric difference of sorted sets = merge + filter. Equal keys can straddle partitions; size imbalance changes the best method.

Program: `mrg_set_operations_optimized` (file `mrg_set_operations_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_set_operations_optimized.cu -o mrg_set_operations_optimized
./mrg_set_operations_optimized
```

Every strategy is validated against a CPU reference (std::merge / std::set_* / std::lower_bound / a sequential join) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Search + flags + Flagged

- **Definition:** Binary search each A element in B, ordered compaction.
- **Idea:** Simple per-element test.
- **What it does:** |A| log |B|.
- **Advantages:** Ordered output.
- **Disadvantages:** Random reads.
- **Use when:** Simple cases.

### 2. Merge-path set op

- **Definition:** Merge path with emit rules; count pass, scan, write pass.
- **Idea:** Merge + compaction.
- **What it does:** All four operations.
- **Advantages:** O(|A|+|B|), balanced.
- **Disadvantages:** Two passes; boundary neighbour checks.
- **Use when:** Default balanced sizes.

### 3. thrust set operations

- **Definition:** Library.
- **Idea:** Baseline.
- **What it does:** —
- **Advantages:** All operations.
- **Disadvantages:** —
- **Use when:** Production.

### 4. Search the small set

- **Definition:** Binary search B (small) in A.
- **Idea:** Work ~ small size.
- **What it does:** |B| log |A|.
- **Advantages:** Huge win when unbalanced.
- **Disadvantages:** Only intersection-type ops.
- **Use when:** Very unbalanced sizes.

### 5. Bitmap

- **Definition:** Bitmap of A, test B, Flagged.
- **Idea:** Dense domain lookup.
- **What it does:** No searches.
- **Advantages:** Linear time.
- **Disadvantages:** Bounded domain.
- **Use when:** Small key domains.

### 6. Size sweep

- **Definition:** Balanced vs unbalanced.
- **Idea:** Find crossovers.
- **What it does:** Two tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Picking a method.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
