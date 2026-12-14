# Unique / deduplication

Keep one copy of each distinct key from 16M unsorted keys (torch.unique, DISTINCT, id dedup before lookups).

Program: `cmp_unique_optimized` (file `cmp_unique_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_unique_optimized.cu -o cmp_unique_optimized
./cmp_unique_optimized
```

Every strategy is validated against a CPU reference (exact order for ordered strategies, an order-independent fingerprint for unordered ones) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Sort + unique

- **Definition:** CUB SortKeys + DeviceSelect::Unique.
- **Idea:** Equal keys adjacent.
- **What it does:** Sorted distinct.
- **Advantages:** Any domain, sorted output.
- **Disadvantages:** Sort cost.
- **Use when:** Sorted output needed.

### 2. Hash set, emit on insert

- **Definition:** atomicCAS open addressing; inserting thread emits.
- **Idea:** CAS return value says 'first'.
- **What it does:** Warp-aggregated append.
- **Advantages:** One pass, any keys.
- **Disadvantages:** Random table accesses.
- **Use when:** Default unordered.

### 3. Hash set + table compaction

- **Definition:** Insert, then select non-empty slots.
- **Idea:** Separate phases.
- **What it does:** Hash-order output.
- **Advantages:** Simple insert kernel.
- **Disadvantages:** Scans the whole table.
- **Use when:** Table reused later.

### 4. Bitmap, first setter emits

- **Definition:** atomicOr old bit test.
- **Idea:** Dense domain -> 1 bit per key.
- **What it does:** Warp-aggregated append.
- **Advantages:** Smallest, fastest.
- **Disadvantages:** Domain must be small.
- **Use when:** Ids, vertex ids.

### 5. Bitmap + ordered emission

- **Definition:** Mark bits, popc, scan, emit bits in order.
- **Idea:** Counting-sort idea.
- **What it does:** Sorted distinct.
- **Advantages:** Sorted without sorting.
- **Disadvantages:** Scans the bitmap.
- **Use when:** Small domain, sorted output.

### 6. Stable dedup

- **Definition:** Hash + atomicMin first index + flags + ordered Flagged.
- **Idea:** First occurrence order.
- **What it does:** 3 passes.
- **Advantages:** drop_duplicates semantics.
- **Disadvantages:** More memory/passes.
- **Use when:** Order of first occurrence matters.

### 7. Duplicate sweep

- **Definition:** Key pools of 1/50/100% of N.
- **Idea:** Contention vs output size.
- **What it does:** Three tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Choosing a strategy.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
