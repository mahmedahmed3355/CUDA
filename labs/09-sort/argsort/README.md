# Argsort / indirect sort

Sort a table of 16M 32-byte records by one key: move whole records, or sort (key, index) and move each column once.

Program: `srt_argsort_optimized` (file `srt_argsort_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo srt_argsort_optimized.cu -o srt_argsort_optimized
./srt_argsort_optimized
```

Every strategy is validated against a CPU reference (std::sort / std::stable_sort) and timed with CUDA events (the copy that restores the unsorted input is excluded); the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Merge sort of records

- **Definition:** StableSortKeys on 32-byte structs.
- **Idea:** Move everything.
- **What it does:** Comparator on key.
- **Advantages:** Simple.
- **Disadvantages:** 32 B per element per pass.
- **Use when:** Small tables.

### 2. Radix pairs, payload as value

- **Definition:** 28-byte value per key.
- **Idea:** Payload rides along.
- **What it does:** 4 passes of 32 B.
- **Advantages:** One call.
- **Disadvantages:** Heavy traffic.
- **Use when:** Payload <= 8 B.

### 3. Argsort + AoS gather

- **Definition:** Sort (key, index), gather records once.
- **Idea:** Move the payload once.
- **What it does:** Permutation + gather.
- **Advantages:** Least traffic.
- **Disadvantages:** Random gather.
- **Use when:** Default wide records.

### 4. Argsort + SoA gathers

- **Definition:** Gather each needed column.
- **Idea:** Columnar move.
- **What it does:** 7 gathers.
- **Advantages:** Only needed columns.
- **Disadvantages:** 4-byte random gathers.
- **Use when:** Dataframes.

### 5. Argsort on 24 bits

- **Definition:** end_bit = 24.
- **Idea:** Fewer passes.
- **What it does:** 3 passes.
- **Advantages:** Faster.
- **Disadvantages:** Known range.
- **Use when:** Known key range.

### 6. Ranks

- **Definition:** rank[perm[i]] = i.
- **Idea:** Inverse permutation.
- **What it does:** One scatter.
- **Advantages:** Ranks for percentiles.
- **Disadvantages:** —
- **Use when:** Rank transforms.

## Results

_Fill in after running: GPU, best strategy, time, Mkeys/s, and why it won._
