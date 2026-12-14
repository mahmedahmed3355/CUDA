# Counting sort for small key ranges

64M pairs with only 256 or 65,536 distinct keys: histogram + scan + placement, and keys-only sorting without any scatter.

Program: `srt_counting_sort_optimized` (file `srt_counting_sort_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo srt_counting_sort_optimized.cu -o srt_counting_sort_optimized
./srt_counting_sort_optimized
```

Every strategy is validated against a CPU reference (std::sort / std::stable_sort) and timed with CUDA events (the copy that restores the unsorted input is excluded); the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. CUB radix with end_bit

- **Definition:** 1-2 digit passes.
- **Idea:** Sort only the used bits.
- **What it does:** Library.
- **Advantages:** Stable, fast.
- **Disadvantages:** —
- **Use when:** Default with payload.

### 2. Atomic slot per element

- **Definition:** cursor[key]++ per element.
- **Idea:** Counting sort with atomics.
- **What it does:** Hist + scan + scatter.
- **Advantages:** Simple.
- **Disadvantages:** Contention on R counters; unstable.
- **Use when:** Never.

### 3. Warp-aggregated slots

- **Definition:** __match_any_sync groups equal keys.
- **Idea:** One atomic per group.
- **What it does:** Lane rank inside group.
- **Advantages:** Far fewer atomics.
- **Disadvantages:** Unstable.
- **Use when:** Unstable is fine.

### 4. Stable tile counting sort

- **Definition:** Tile hist + scan + local stable sort + scatter.
- **Idea:** One LSD radix pass.
- **What it does:** Coalesced runs.
- **Advantages:** Stable.
- **Disadvantages:** R <= 256 per pass.
- **Use when:** Hand-written stable.

### 5. Keys only: run fill

- **Definition:** Histogram, scan, write runs.
- **Idea:** No payload -> no scatter.
- **What it does:** Binary search per output.
- **Advantages:** Coalesced writes only.
- **Disadvantages:** Keys only.
- **Use when:** Default keys-only.

### 6. Range sweep

- **Definition:** R = 256 / 65,536.
- **Idea:** Bins vs passes.
- **What it does:** Two tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Choosing a method.

## Results

_Fill in after running: GPU, best strategy, time, Mkeys/s, and why it won._
