# GNN aggregation (SpMM): push vs pull

out[v] = sum of neighbour features over 22M edges with power-law degrees: scatter with atomics (push) or gather per node (pull).

Program: `gs_gnn_aggregation_optimized` (file `gs_gnn_aggregation_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo gs_gnn_aggregation_optimized.cu -o gs_gnn_aggregation_optimized -lcusparse
./gs_gnn_aggregation_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Push

- **Definition:** Warp per edge, atomics into out[dst].
- **Idea:** Edge-parallel scatter.
- **What it does:** F atomics per edge.
- **Advantages:** Perfect balance, no CSR.
- **Disadvantages:** Atomics, non-deterministic.
- **Use when:** Dynamic edge lists.

### 2. Pull

- **Definition:** Warp per node over its CSR in-edges.
- **Idea:** Node owns its sum.
- **What it does:** One store per node.
- **Advantages:** No atomics, deterministic.
- **Disadvantages:** Hubs imbalance.
- **Use when:** Regular graphs.

### 3. Pull + shuffle broadcast

- **Definition:** 32 neighbour ids per coalesced load, __shfl_sync.
- **Idea:** Cut index loads 32x.
- **What it does:** Back-to-back row loads.
- **Advantages:** Faster pull.
- **Disadvantages:** Hubs imbalance.
- **Use when:** Default regular graphs.

### 4. Edge-balanced chunks

- **Definition:** Warp per 32 CSR edges, boundary atomics.
- **Idea:** Merge-path style balance.
- **What it does:** Segmented sums.
- **Advantages:** Hubs spread over many warps.
- **Disadvantages:** Non-deterministic.
- **Use when:** Power-law graphs.

### 5. cuSPARSE SpMM

- **Definition:** Library CSR x dense.
- **Idea:** Baseline.
- **What it does:** cusparseSpMM.
- **Advantages:** Tuned.
- **Disadvantages:** Less control.
- **Use when:** Production.

### 6. Random relabelling

- **Definition:** Same graph, random node ids.
- **Idea:** Locality comes from ordering.
- **What it does:** Strategy 3 again.
- **Advantages:** Shows the reordering win.
- **Disadvantages:** —
- **Use when:** Motivates RCM/METIS reordering.

## Results

_Fill in after running: GPU, best strategy, time, GB/s, and why it won._
