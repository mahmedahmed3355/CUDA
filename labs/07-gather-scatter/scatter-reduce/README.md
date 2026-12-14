# Scatter-reduce: out[idx[i]] += val[i]

index_add / scatter_add: colliding writes are summed. The collision rate N/M chooses the strategy; float atomics are not reproducible.

Program: `gs_scatter_reduce_optimized` (file `gs_scatter_reduce_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo gs_scatter_reduce_optimized.cu -o gs_scatter_reduce_optimized
./gs_scatter_reduce_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Global float atomics

- **Definition:** atomicAdd(&out[idx], val).
- **Idea:** Hardware serializes collisions.
- **What it does:** One atomic per element.
- **Advantages:** Simple, fast when collisions are rare.
- **Disadvantages:** Hot addresses serialize; non-deterministic.
- **Use when:** Large M.

### 2. Shared privatization

- **Definition:** Block-private copy of all M sums.
- **Idea:** Histogram trick with values.
- **What it does:** Shared atomics + merge.
- **Advantages:** Contention on chip.
- **Disadvantages:** Only small M (<= 8K here).
- **Use when:** Few destinations.

### 3. Warp aggregation + shuffles

- **Definition:** __match_any_sync groups, 32 uniform shuffles sum peers, leader adds.
- **Idea:** Collapse collisions inside a warp.
- **What it does:** One atomic per group.
- **Advantages:** Up to 32x fewer atomics.
- **Disadvantages:** Overhead when unique.
- **Use when:** Skewed indices.

### 4. Sort + reduce-by-key

- **Definition:** CUB SortPairs + ReduceByKey + scatter of sums.
- **Idea:** Make equal keys adjacent, reduce without atomics.
- **What it does:** 3 library steps + 1 kernel.
- **Advantages:** Deterministic, skew-immune.
- **Disadvantages:** Sort cost.
- **Use when:** One-off reproducible reductions.

### 5. Fixed-point int64 atomics

- **Definition:** Values scaled by 2^40, integer atomics.
- **Idea:** Integer addition is associative.
- **What it does:** Convert back at the end.
- **Advantages:** Bitwise deterministic, precise.
- **Disadvantages:** Needs a value range.
- **Use when:** Reproducible + fast.

### 6. Push -> pull

- **Definition:** Build CSR of contributors once, each destination gathers and sums.
- **Idea:** Destination owns its sum: no atomics.
- **What it does:** Thread or warp per destination by degree.
- **Advantages:** Deterministic, reusable every step.
- **Disadvantages:** Build is a sort; imbalance on hubs.
- **Use when:** Same indices every iteration (GNNs).

### 7. Collision sweep

- **Definition:** M = 1K / 1M / 16M, repeat check.
- **Idea:** Find the crossovers.
- **What it does:** Three tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Picking a strategy.

## Results

_Fill in after running: GPU, best strategy, time, GB/s, and why it won._
