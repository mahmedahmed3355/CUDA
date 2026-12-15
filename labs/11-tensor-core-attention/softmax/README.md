# Row softmax for attention scores

Softmax over 32,768 rows of 1,024 columns. It is memory-bound: count reads and writes. Online softmax merges (max, sum) pairs in one pass, which is the core of FlashAttention. Attention adds scale and a causal mask.

Program: `tc_softmax_optimized` (file `tc_softmax_optimized.cu`), needs any.

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo tc_softmax_optimized.cu -o tc_softmax_optimized
./tc_softmax_optimized
```

Every strategy is validated against a CPU double-precision reference and timed with CUDA events. Strategies that need a newer GPU than the one running are printed as `skipped`. The file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Thread per row

- **Definition:** Each thread walks its row 3 times.
- **Idea:** Baseline.
- **What it does:** Max, sum, normalize.
- **Advantages:** Simple.
- **Disadvantages:** Uncoalesced (rows 4 KB apart), 3 reads.
- **Use when:** Never.

### 2. Block per row, 3 passes

- **Definition:** Coalesced strides, block max and sum reductions.
- **Idea:** Parallel inside the row.
- **What it does:** 3 reads, 1 write.
- **Advantages:** Coalesced.
- **Disadvantages:** Extra reads, 2 block syncs.
- **Use when:** Simple baseline.

### 3. Block per row, online

- **Definition:** Per-thread (m, d), merged by shuffles and smem.
- **Idea:** One pass for max and sum.
- **What it does:** 2 reads, 1 write.
- **Advantages:** Works for any row length.
- **Disadvantages:** Still 2 reads.
- **Use when:** Long rows (> ~4K).

### 4. Warp per row, registers

- **Definition:** 32 floats per lane via float4, shuffle reductions only.
- **Idea:** Read once, write once.
- **What it does:** No smem, no __syncthreads.
- **Advantages:** Ideal traffic.
- **Disadvantages:** Row must fit in registers.
- **Use when:** Default for rows <= ~4K.

### 5. Scale+mask kernel, then 4

- **Definition:** Separate pre-pass.
- **Idea:** What an unfused framework does.
- **What it does:** One extra read + write.
- **Advantages:** Modular.
- **Disadvantages:** Extra traffic.
- **Use when:** Baseline for 6.

### 6. Fused scale + mask + softmax

- **Definition:** Scale and causal mask applied in registers.
- **Idea:** One pass for everything.
- **What it does:** Masked entries become exp(-inf) = 0.
- **Advantages:** Ideal traffic.
- **Disadvantages:** Specialized kernel.
- **Use when:** Default for attention without FlashAttention.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
