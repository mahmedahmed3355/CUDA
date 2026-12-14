# Embedding lookup + EmbeddingBag

out[t] = W[token[t]] for a 32,000 x 4,096 fp16 table, and EmbeddingBag (sum of 20 rows per bag). A gather of 8 KB rows: irregular only at row granularity, so it can reach copy bandwidth with wide accesses.

Program: `gs_embedding_lookup_optimized` (file `gs_embedding_lookup_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo gs_embedding_lookup_optimized.cu -o gs_embedding_lookup_optimized
./gs_embedding_lookup_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Thread per element

- **Definition:** Flat mapping, 2-byte copies.
- **Idea:** Copy-kernel style.
- **What it does:** Index re-read per element.
- **Advantages:** Simple.
- **Disadvantages:** 16x more instructions, index math.
- **Use when:** Never.

### 2. Block per token, half

- **Definition:** Block copies one row.
- **Idea:** One index load per row.
- **What it does:** 2-byte loads.
- **Advantages:** Coalesced.
- **Disadvantages:** Narrow accesses, tiny blocks.
- **Use when:** Baseline.

### 3. Block per token, uint4

- **Definition:** 16-byte loads/stores.
- **Idea:** Widest memory instructions.
- **What it does:** 512 uint4 per row.
- **Advantages:** Near copy bandwidth.
- **Disadvantages:** 16K small blocks.
- **Use when:** Good.

### 4. Warp per token, ILP x4

- **Definition:** Warp per row, 8 rows/block, 4 loads in flight per lane.
- **Idea:** Fuller blocks + latency hiding.
- **What it does:** Unrolled uint4 copy.
- **Advantages:** Best plain lookup.
- **Disadvantages:** Registers.
- **Use when:** Default.

### 5. Fused scale + position

- **Definition:** fma(W, sqrt(D), P) while the row is in registers.
- **Idea:** Avoid 2 extra passes.
- **What it does:** One kernel.
- **Advantages:** ~2x less traffic than 3 kernels.
- **Disadvantages:** Model-specific.
- **Use when:** Input layer of LLMs.

### 6a. EmbeddingBag two passes

- **Definition:** Gather to temp, then sum.
- **Idea:** Modular.
- **What it does:** 671 MB temp traffic.
- **Advantages:** Simple.
- **Disadvantages:** Huge extra traffic.
- **Use when:** Never.

### 6b. EmbeddingBag fused

- **Definition:** Warp per bag, float4 per lane, sum in registers.
- **Idea:** Pool while gathering.
- **What it does:** One store per bag.
- **Advantages:** Minimal traffic.
- **Disadvantages:** —
- **Use when:** Recsys pooling.

### 7. Token sweep

- **Definition:** Uniform vs Zipf.
- **Idea:** Hot rows stay in L2.
- **What it does:** Two tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Realistic benchmarks.

## Results

_Fill in after running: GPU, best strategy, time, GB/s, and why it won._
