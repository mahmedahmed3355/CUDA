# Attention: unfused vs fused (FlashAttention idea on CUDA cores)

O = softmax(Q K^T / sqrt(d)) V with 16 heads, L = 1,024, d = 64 (fp32). Unfused attention writes the L x L score matrix; fused attention streams K/V tiles and keeps a running (m, l, o) per query, so S never exists in memory.

Program: `tc_attention_fused_optimized` (file `tc_attention_fused_optimized.cu`), needs any.

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo tc_attention_fused_optimized.cu -o tc_attention_fused_optimized -lcublas
./tc_attention_fused_optimized
```

Every strategy is validated against a CPU double-precision reference and timed with CUDA events. Strategies that need a newer GPU than the one running are printed as `skipped`. The file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Unfused naive

- **Definition:** Scores kernel, softmax kernel, P V kernel.
- **Idea:** Textbook attention.
- **What it does:** S (64 MB) written and read.
- **Advantages:** Simple.
- **Disadvantages:** O(L^2) memory traffic.
- **Use when:** Reference only.

### 2. Unfused cuBLAS

- **Definition:** SgemmStridedBatched for Q K^T (alpha = scale) and P V, warp softmax.
- **Idea:** Library GEMMs.
- **What it does:** S still in DRAM.
- **Advantages:** Fast GEMMs.
- **Disadvantages:** L^2 memory, 3 kernels.
- **Use when:** Short sequences.

### 3. Fused, global K/V

- **Definition:** Thread per query, q and o in registers, online update per key.
- **Idea:** No S at all.
- **What it does:** K/V reads are warp broadcasts.
- **Advantages:** O(L d) memory.
- **Disadvantages:** Many registers; K/V re-read by every warp.
- **Use when:** Learning the online update.

### 4. Fused, smem K/V tiles

- **Definition:** 128 queries share each 64-key tile in shared memory.
- **Idea:** FlashAttention-1 loop.
- **What it does:** Broadcast smem reads.
- **Advantages:** K/V traffic / 128.
- **Disadvantages:** 128+ registers per thread.
- **Use when:** FA-1 structure.

### 5. Fused, 4 threads per query

- **Definition:** Lane sub owns dims sub, sub+4, ...; 2 shuffles finish each dot product.
- **Idea:** Split d for occupancy.
- **What it does:** 16 + 16 registers for q and o.
- **Advantages:** Higher occupancy.
- **Disadvantages:** Shuffles per key.
- **Use when:** Better than 4 on most GPUs.

### 6. 5 + per-tile rescale

- **Definition:** Scores of a tile buffered; one max, one exp(m_old - m_new) and one o rescale per tile.
- **Idea:** FlashAttention-2 trick.
- **What it does:** Fewer exp and multiplies.
- **Advantages:** Fastest CUDA-core version.
- **Disadvantages:** Registers for 64 scores.
- **Use when:** Default CUDA-core attention.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
