# Paged KV cache (vLLM PagedAttention)

K/V of each sequence live in 16-token pages from a shared pool, found through a block table. New tokens are scattered into pages (reshape_and_cache); attention gathers pages back.

Program: `gs_paged_kv_cache_optimized` (file `gs_paged_kv_cache_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo gs_paged_kv_cache_optimized.cu -o gs_paged_kv_cache_optimized
./gs_paged_kv_cache_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Scatter, thread per half

- **Definition:** 2-byte stores to slot_mapping.
- **Idea:** Baseline.
- **What it does:** Slot recomputed per element.
- **Advantages:** Simple.
- **Disadvantages:** Narrow accesses.
- **Use when:** Never.

### 2. Scatter, warp per token (token-major)

- **Definition:** Copy the 2 KB token record with uint4.
- **Idea:** Keep the record contiguous.
- **What it does:** 4 x 512 B stores per token.
- **Advantages:** Cheapest write.
- **Disadvantages:** Attention reads strided per head.
- **Use when:** Write-heavy prefill.

### 3. Scatter, warp per token (head-major)

- **Definition:** 8 pieces of 256 B, one per head-page.
- **Idea:** Optimize for the reader.
- **What it does:** Head-major pool.
- **Advantages:** Contiguous per-head pages.
- **Disadvantages:** Slightly costlier write.
- **Use when:** Read-heavy decode.

### 4. Gather pages -> contiguous

- **Definition:** Block per (seq, page) copies tokens out.
- **Idea:** Materialize sequences.
- **What it does:** uint4 copies.
- **Advantages:** Needed for swap-out / legacy kernels.
- **Disadvantages:** A full copy.
- **Use when:** Swap, prefix copy.

### 5a. Gather + score

- **Definition:** Materialize then compute q.k.
- **Idea:** Two passes.
- **What it does:** Copy + read again.
- **Advantages:** Simple consumer.
- **Disadvantages:** Extra write + read.
- **Use when:** Never per decode step.

### 5b. Fused paged scores (token-major)

- **Definition:** Score kernel reads pages through the table.
- **Idea:** Fuse the gather.
- **What it does:** Half-warp per token, xor-shuffle dot.
- **Advantages:** No copy.
- **Disadvantages:** Per-head reads of 256 B.
- **Use when:** Good.

### 5c. Fused paged scores (head-major)

- **Definition:** Same on the head-major pool.
- **Idea:** Contiguous 4 KB per head-page.
- **What it does:** Same math.
- **Advantages:** Best read locality.
- **Disadvantages:** Layout fixed at write.
- **Use when:** Default (vLLM-style).

## Results

_Fill in after running: GPU, best strategy, time, GB/s, and why it won._
