# Batched sparse vector operations

Sparse dot products (intersection) and sparse adds (union) over many pairs of index lists: SpGEMM rows, TF-IDF similarity, sparse embeddings.

Program: `mrg_sparse_vector_ops_optimized` (file `mrg_sparse_vector_ops_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_sparse_vector_ops_optimized.cu -o mrg_sparse_vector_ops_optimized
./mrg_sparse_vector_ops_optimized
```

Every strategy is validated against a CPU reference (std::merge / std::set_* / std::lower_bound / a sequential join) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Dot: thread per pair

- **Definition:** Two-pointer merge.
- **Idea:** Optimal work.
- **What it does:** Sequential per pair.
- **Advantages:** No sync.
- **Disadvantages:** Uncoalesced; long pairs serialize.
- **Use when:** Short lists.

### 2. Dot: warp + binary search

- **Definition:** Lanes search a's elements in b.
- **Idea:** Parallel inside the pair.
- **What it does:** Warp reduction.
- **Advantages:** Coalesced a reads.
- **Disadvantages:** log loads per element.
- **Use when:** Unbalanced pairs.

### 3. Dot: warp merge path

- **Definition:** 32 equal merged pieces, two pointers per lane.
- **Idea:** Balanced inside the pair.
- **What it does:** Neighbour checks for ties.
- **Advantages:** O(na + nb) parallel.
- **Disadvantages:** 32 searches per pair.
- **Use when:** Long lists.

### 4. Add: thread per pair

- **Definition:** Count pass, scan, write pass.
- **Idea:** Variable output size.
- **What it does:** Two-pointer union.
- **Advantages:** Simple.
- **Disadvantages:** Serial per pair.
- **Use when:** Short lists.

### 5. Add: warp merge path

- **Definition:** Lane counts, warp scan, write.
- **Idea:** Parallel union per pair.
- **What it does:** Two passes.
- **Advantages:** Fast for long lists.
- **Disadvantages:** More code.
- **Use when:** Long lists.

### 6. Length sweep

- **Definition:** Short vs long pairs.
- **Idea:** Worker size vs list length.
- **What it does:** Two tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Picking a method.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
