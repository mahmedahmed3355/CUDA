# Token counts (LLM vocabulary bincount)

Count token ids over a 128,256-token vocabulary (Llama 3): global statistics / MoE expert load, and PER-ROW counts for repetition/frequency penalties. The bins (501 KB) do not fit in shared memory, and real token streams are Zipf-distributed.

Program: `histogram_token_counts_optimized` (file `histogram_token_counts_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_token_counts_optimized.cu -o histogram_token_counts_optimized
./histogram_token_counts_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the program ends with the results table and a FINAL COMPARISON TABLE comment.

## Strategies

### 1. One thread, sequential

- **Definition:** Single thread.
- **Idea:** Reference.
- **What it does:** Loop.
- **Advantages:** Correct.
- **Disadvantages:** No parallelism.
- **Use when:** Validation.

### 2. Global atomics

- **Definition:** atomicAdd(&counts[token], 1).
- **Idea:** Baseline.
- **What it does:** Thread per token.
- **Advantages:** Simple.
- **Disadvantages:** Hot tokens serialize.
- **Use when:** Uniform ids only.

### 3. Warp aggregation

- **Definition:** __match_any_sync on token ids, leader adds group size.
- **Idea:** Merge repeated hot tokens without any private copy.
- **What it does:** One pass.
- **Advantages:** No shared-memory limit.
- **Disadvantages:** Only intra-warp repeats merged.
- **Use when:** Default one-pass bincount.

### 4. Multi-pass shared

- **Definition:** 11 launches, each privatizing 12K bins.
- **Idea:** Shared atomics for any number of bins.
- **What it does:** Each pass rereads all tokens.
- **Advantages:** All counting on chip.
- **Disadvantages:** Input read 11 times.
- **Use when:** Small inputs or extreme skew.

### 5. Hot-range privatization

- **Definition:** Ids < 12K in shared memory, the rest global.
- **Idea:** BPE ids are roughly frequency-ordered: low ids are hot.
- **What it does:** One pass, mixed atomics.
- **Advantages:** Removes contention where it is.
- **Disadvantages:** Needs knowledge of the hot set.
- **Use when:** Zipf token data.

### 6. Sort + RLE + scatter

- **Definition:** CUB radix sort (17 bits), RunLengthEncode, scatter.
- **Idea:** Equal ids become adjacent: count runs, no atomics.
- **What it does:** 3 CUB/kernels.
- **Advantages:** Deterministic; skew-immune; gives the unique list.
- **Disadvantages:** Several passes over data.
- **Use when:** When the unique list is needed.

### 7. CUB HistogramEven

- **Definition:** V bins.
- **Idea:** Baseline.
- **What it does:** —
- **Advantages:** Maintained.
- **Disadvantages:** Not tuned for huge V.
- **Use when:** Baseline.

### 8. Per-row dense

- **Definition:** Global atomics into a [rows x V] matrix.
- **Idea:** Naive penalty input.
- **What it does:** Clear 33 MB + atomics.
- **Advantages:** Simple indexing.
- **Disadvantages:** Output 33x bigger than input.
- **Use when:** Never for penalties.

### 9. Per-row sparse

- **Definition:** Block per row: BlockRadixSort in shared memory, run heads via BlockScan, unique tokens + counts.
- **Idea:** Produce only what a penalty needs.
- **What it does:** One kernel, compact output.
- **Advantages:** Tiny output, no atomics, deterministic.
- **Disadvantages:** Rows must fit one block (4096 here).
- **Use when:** Repetition/frequency penalties.

### 10. Skew sweep

- **Definition:** Zipf-like vs uniform ids.
- **Idea:** Contention depends on data.
- **What it does:** Both columns.
- **Advantages:** Shows when aggregation pays.
- **Disadvantages:** —
- **Use when:** Test with skewed data.

## Results

_Fill in after running: GPU, best strategy, time, GB/s (or Mitems/s), and why it won._
