# Device-wide LSD radix sort

Sort 64M uint32 keys digit by digit; each pass is histogram + scan + scatter. Digit width trades passes for bins; local tile sorting makes scatters coalesced.

Program: `srt_radix_sort_optimized` (file `srt_radix_sort_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo srt_radix_sort_optimized.cu -o srt_radix_sort_optimized
./srt_radix_sort_optimized
```

Every strategy is validated against a CPU reference (std::sort / std::stable_sort) and timed with CUDA events (the copy that restores the unsorted input is excluded); the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. 1-bit split

- **Definition:** flags -> scan -> stable scatter per bit.
- **Idea:** Simplest radix sort.
- **What it does:** 32 passes x 3 kernels.
- **Advantages:** Easy to verify.
- **Disadvantages:** Very many passes.
- **Use when:** Teaching only.

### 2. 4-bit digits + tile-local sort

- **Definition:** Tile histograms (digit-major), scan, BlockRadixSort by digit, scatter runs.
- **Idea:** Coalesced scatter via local sort.
- **What it does:** 8 passes.
- **Advantages:** Much fewer passes.
- **Disadvantages:** Two kernels per pass.
- **Use when:** Hand-written baseline.

### 3. 8-bit digits + tile-local sort

- **Definition:** Same with 256 bins.
- **Idea:** Fewer passes, more bins.
- **What it does:** 4 passes.
- **Advantages:** Best hand-written.
- **Disadvantages:** Bigger histograms.
- **Use when:** Hand-written best.

### 4. CUB onesweep

- **Definition:** Decoupled look-back, one scatter pass per digit.
- **Idea:** Fuse scan into scatter.
- **What it does:** Library.
- **Advantages:** Fastest.
- **Disadvantages:** —
- **Use when:** Default.

### 5. Reduced bit range

- **Definition:** end_bit = 20 for keys < 2^20.
- **Idea:** Sort only used bits.
- **What it does:** 3 passes instead of 4.
- **Advantages:** Free speedup.
- **Disadvantages:** Must know the range.
- **Use when:** Known key ranges.

### 6. Key-value pairs

- **Definition:** SortPairs with 4-byte values.
- **Idea:** Payload moves every pass.
- **What it does:** 8 bytes per element per pass.
- **Advantages:** Sort by key with data.
- **Disadvantages:** ~2x traffic.
- **Use when:** Sort with payload.

### 7. DoubleBuffer

- **Definition:** CUB picks the final buffer.
- **Idea:** No extra copy / less temp memory.
- **What it does:** Ping-pong buffers.
- **Advantages:** Memory-efficient.
- **Disadvantages:** Result may be in either buffer.
- **Use when:** Memory-tight sorts.

## Results

_Fill in after running: GPU, best strategy, time, Mkeys/s, and why it won._
