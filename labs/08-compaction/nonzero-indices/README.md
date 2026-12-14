# nonzero / argwhere

Coordinates of true elements of an 8192 x 8192 mask in row-major order (torch.nonzero). Masks can be byte or bit-packed.

Program: `cmp_nonzero_optimized` (file `cmp_nonzero_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_nonzero_optimized.cu -o cmp_nonzero_optimized
./cmp_nonzero_optimized
```

Every strategy is validated against a CPU reference (exact order for ordered strategies, an order-independent fingerprint for unordered ones) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Thread per byte + atomic

- **Definition:** One atomic per true element.
- **Idea:** Baseline.
- **What it does:** Unordered.
- **Advantages:** Simple.
- **Disadvantages:** Contention; unordered.
- **Use when:** Never.

### 2. Warp-aggregated, 4 bytes/lane

- **Definition:** 4 ballots per 32-bit word.
- **Idea:** Fewer loads and atomics.
- **What it does:** One atomic per warp step.
- **Advantages:** Fast.
- **Disadvantages:** Unordered.
- **Use when:** Order irrelevant.

### 3. CUB Flagged + convert

- **Definition:** Counting iterator flagged by the mask.
- **Idea:** Ordered linear indices.
- **What it does:** Then (r, c).
- **Advantages:** Ordered, generic.
- **Disadvantages:** Index array + convert.
- **Use when:** Generic.

### 4. Row-wise ordered (bytes)

- **Definition:** Warp per row count, scan, warp per row emit with warp scan.
- **Idea:** Use row structure.
- **What it does:** No atomics.
- **Advantages:** Ordered, coalesced.
- **Disadvantages:** Mask read twice.
- **Use when:** Default byte masks.

### 5. Row-wise ordered (bits)

- **Definition:** popc per word, set-bit iteration with __ffs.
- **Idea:** 1 bit per element.
- **What it does:** 8x less input.
- **Advantages:** Fastest.
- **Disadvantages:** Needs packed masks.
- **Use when:** When the producer emits bits (ballot).

### 6. Density sweep

- **Definition:** 1% / 10% / 50%.
- **Idea:** Output volume and atomics change.
- **What it does:** Three tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Choosing a strategy.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
