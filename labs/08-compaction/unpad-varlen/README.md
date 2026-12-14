# Unpad / pad for variable-length batches

[64, 2048, 1024] fp16 padded batch -> packed [total, D] + cu_seqlens (FlashAttention varlen), padding back, and token dropping.

Program: `cmp_unpad_varlen_optimized` (file `cmp_unpad_varlen_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_unpad_varlen_optimized.cu -o cmp_unpad_varlen_optimized
./cmp_unpad_varlen_optimized
```

Every strategy is validated against a CPU reference (exact order for ordered strategies, an order-independent fingerprint for unordered ones) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Generic Flagged + gather

- **Definition:** Scan over all tokens, gather rows.
- **Idea:** Any mask.
- **What it does:** Index list.
- **Advantages:** General.
- **Disadvantages:** Ignores structure.
- **Use when:** Arbitrary masks.

### 2. Output-driven

- **Definition:** Binary search in cu_seqlens per output row.
- **Idea:** Scan 64 lengths, not 131K tokens.
- **What it does:** Exact warps.
- **Advantages:** No waste.
- **Disadvantages:** 6-step search.
- **Use when:** Good.

### 3. Input-driven

- **Definition:** Warp per padded token writes cu[b] + s.
- **Idea:** No search.
- **What it does:** Padding warps exit.
- **Advantages:** Simple.
- **Disadvantages:** Idle warps.
- **Use when:** Good.

### 4a. Segmented memcpy kernel

- **Definition:** Contiguous per-sequence copy.
- **Idea:** Prefix mask = B contiguous blocks.
- **What it does:** uint4 streaming.
- **Advantages:** Copy bandwidth.
- **Disadvantages:** Prefix masks only.
- **Use when:** Default unpad.

### 4b. B x cudaMemcpyAsync

- **Definition:** One D2D copy per sequence.
- **Idea:** Use the copy engine/driver.
- **What it does:** 64 calls.
- **Advantages:** No kernel code.
- **Disadvantages:** Call overhead.
- **Use when:** Few long sequences.

### 5a. Pad: memset + scatter

- **Definition:** Zero all, then copy rows.
- **Idea:** Simple.
- **What it does:** 2 writes of the valid part.
- **Advantages:** Simple.
- **Disadvantages:** Extra traffic.
- **Use when:** Simple code.

### 5b. Pad: fused

- **Definition:** Row or zeros in one kernel.
- **Idea:** Write each byte once.
- **What it does:** One pass.
- **Advantages:** Less traffic.
- **Disadvantages:** —
- **Use when:** Default pad.

### 6a/6b. Token dropping

- **Definition:** Generic scan vs per-sequence count + block-ordered fill.
- **Idea:** Use sequence structure for the scan.
- **What it does:** Block-local scans.
- **Advantages:** Smaller scans.
- **Disadvantages:** Rows per block loop.
- **Use when:** MoD / token pruning.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
