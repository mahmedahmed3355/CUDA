# Decode attention: KV cache, GQA and flash-decoding

Token generation: one query per head over the whole KV cache (8 sequences, 32 query heads, 8 KV heads, d = 128, lengths 256..4096). It is a matrix-vector problem and memory-bound: read the cache once, read it wide, and keep all SMs busy.

Program: `tc_decode_attention_optimized` (file `tc_decode_attention_optimized.cu`), needs any.

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo tc_decode_attention_optimized.cu -o tc_decode_attention_optimized
./tc_decode_attention_optimized
```

Every strategy is validated against a CPU double-precision reference and timed with CUDA events. Strategies that need a newer GPU than the one running are printed as `skipped`. The file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Unfused

- **Definition:** Scores (thread per key), softmax, P V.
- **Idea:** Baseline.
- **What it does:** Scores in DRAM; strided K reads.
- **Advantages:** Simple.
- **Disadvantages:** Poor coalescing, 3 kernels.
- **Use when:** Reference only.

### 2. Fused, per query head

- **Definition:** 4 warps split the keys, each with an online (m, l, o); merged in smem.
- **Idea:** Fused decode.
- **What it does:** Lanes hold 4 dims; 8-byte loads; all-reduce dot product.
- **Advantages:** One kernel, coalesced rows.
- **Disadvantages:** Each KV head read 4x (once per query head).
- **Use when:** Plain multi-head attention.

### 3. GQA: per KV head

- **Definition:** One block serves the 4 query heads of a KV head.
- **Idea:** Read the cache once.
- **What it does:** 4 dot products per loaded K row.
- **Advantages:** 4x less KV traffic.
- **Disadvantages:** Only B x Hkv = 64 blocks.
- **Use when:** Many sequences, short contexts.

### 4. Split-K + combine

- **Definition:** Blocks over 512-key chunks write partial (m, l, o); a combine kernel merges them.
- **Idea:** Flash-decoding.
- **What it does:** Exact merge: M = max m, l = sum l e^(m-M).
- **Advantages:** Fills the GPU for long contexts.
- **Disadvantages:** Extra partial writes and a second kernel.
- **Use when:** Long contexts, small batch.

### 5. Split-K + 16-byte loads

- **Definition:** Half-warp per key row (8 dims per lane), 2 keys per warp step, warp-uniform loop.
- **Idea:** Wider loads, fewer shuffles.
- **What it does:** 4-step all-reduce over 16 lanes.
- **Advantages:** Better bandwidth.
- **Disadvantages:** More registers.
- **Use when:** Default.

### 6. 5 + adaptive split

- **Definition:** Split count chosen for ~2 blocks per SM, chunks >= 64 keys.
- **Idea:** Match parallelism to the GPU.
- **What it does:** Host computes the chunk.
- **Advantages:** Robust across GPUs and batch sizes.
- **Disadvantages:** Heuristic.
- **Use when:** Default when B and lengths vary.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
