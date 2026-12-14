# Dense -> sparse (CSR) and 2:4

Pruned 8192 x 8192 weights to CSR: per-row compaction + scan of row counts. And structured 2:4 sparsity, where offsets are fixed.

Program: `cmp_dense_to_sparse_optimized` (file `cmp_dense_to_sparse_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_dense_to_sparse_optimized.cu -o cmp_dense_to_sparse_optimized -lcusparse
./cmp_dense_to_sparse_optimized
```

Every strategy is validated against a CPU reference (exact order for ordered strategies, an order-independent fingerprint for unordered ones) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Thread per row

- **Definition:** Serial count and fill per row.
- **Idea:** Obvious code.
- **What it does:** 8K threads.
- **Advantages:** Simple.
- **Disadvantages:** Uncoalesced, low parallelism.
- **Use when:** Never.

### 2. Warp per row

- **Definition:** float4 loads, warp scan fill.
- **Idea:** Coalesced, ordered.
- **What it does:** Count, scan, fill.
- **Advantages:** Fast for any width.
- **Disadvantages:** Two passes.
- **Use when:** Default.

### 3. Block per row

- **Definition:** BlockReduce count, BlockScan fill.
- **Idea:** Wide rows in one step.
- **What it does:** 32 elements per thread.
- **Advantages:** Good for very wide rows.
- **Disadvantages:** Block syncs.
- **Use when:** Few, wide rows.

### 4. cuSPARSE DenseToSparse

- **Definition:** analysis + convert.
- **Idea:** Library.
- **What it does:** Fills CSR.
- **Advantages:** Maintained.
- **Disadvantages:** Less control.
- **Use when:** Production.

### 5. Structured 2:4

- **Definition:** Keep 2 largest of every 4; values + 2-bit indices.
- **Idea:** Fixed positions: no count, no scan.
- **What it does:** float4 in, float2 out.
- **Advantages:** Fastest; tensor-core format.
- **Disadvantages:** Model constraint, always 50%.
- **Use when:** Sparse tensor cores.

### 6. Sparsity sweep

- **Definition:** 50 / 90 / 99%.
- **Idea:** Output size changes.
- **What it does:** Three tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Choosing a format.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
