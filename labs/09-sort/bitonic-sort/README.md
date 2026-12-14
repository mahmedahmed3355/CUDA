# Device-wide bitonic sort

A fixed sorting network of 300 stages for 16M keys: in-place, branch-free, O(N log^2 N). Fuse small-stride stages on chip and pairs of large-stride stages.

Program: `srt_bitonic_sort_optimized` (file `srt_bitonic_sort_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo srt_bitonic_sort_optimized.cu -o srt_bitonic_sort_optimized
./srt_bitonic_sort_optimized
```

Every strategy is validated against a CPU reference (std::sort / std::stable_sort) and timed with CUDA events (the copy that restores the unsorted input is excluded); the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Launch per stage

- **Definition:** 300 global passes.
- **Idea:** Direct network.
- **What it does:** Thread per pair.
- **Advantages:** Simple.
- **Disadvantages:** 300 full passes.
- **Use when:** Never.

### 2. Hybrid, smem tail

- **Definition:** Global launches for strides >= 2,048, one smem launch for the rest.
- **Idea:** Local stages on chip.
- **What it does:** ~92 launches.
- **Advantages:** Much fewer passes.
- **Disadvantages:** Barrier per smem stage.
- **Use when:** Simple improvement.

### 3. Hybrid, register/shuffle tail

- **Definition:** Tail in registers, shuffles, smem.
- **Idea:** Fewer barriers.
- **What it does:** Same launches.
- **Advantages:** Cheaper tails.
- **Disadvantages:** More code.
- **Use when:** Better.

### 4. (3) + fused global pairs

- **Definition:** Each thread loads 4 elements and applies strides j and j/2.
- **Idea:** Halve global passes.
- **What it does:** Radix-4 style.
- **Advantages:** Fewest passes.
- **Disadvantages:** —
- **Use when:** Default bitonic.

### 5. CUB radix

- **Definition:** O(N) alternative.
- **Idea:** Compare classes.
- **What it does:** 4 passes.
- **Advantages:** Faster for large N.
- **Disadvantages:** Not a network.
- **Use when:** Large integer sorts.

### 6. Padding to 2^k

- **Definition:** Fill with UINT_MAX, sort, take prefix.
- **Idea:** Bitonic needs powers of two.
- **What it does:** Up to 2x work.
- **Advantages:** Works for any N.
- **Disadvantages:** Wasted work.
- **Use when:** Bitonic on arbitrary N.

## Results

_Fill in after running: GPU, best strategy, time, Mkeys/s, and why it won._
