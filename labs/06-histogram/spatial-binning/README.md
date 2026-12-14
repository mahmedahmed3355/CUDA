# Spatial binning (cell lists)

Build a cell list for 2M particles in a 64^3 grid (molecular dynamics, SPH, collision detection), then run a radius neighbour query over 27 cells. A cell list is a histogram + scan + scatter (counting sort).

Program: `histogram_spatial_binning_optimized` (file `histogram_spatial_binning_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_spatial_binning_optimized.cu -o histogram_spatial_binning_optimized
./histogram_spatial_binning_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the program ends with the results table and a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Atomic count -> scan -> atomic scatter

- **Definition:** Histogram of cell ids, CUB exclusive scan, scatter with a cursor per cell.
- **Idea:** Counting sort with atomics.
- **What it does:** 4 steps.
- **Advantages:** Simple.
- **Disadvantages:** Two atomic passes; random order in cells.
- **Use when:** Baseline.

### 2. Warp-aggregated count

- **Definition:** Match equal cell ids in a warp.
- **Idea:** Clustered particles share cells.
- **What it does:** Leader atomics.
- **Advantages:** Less count contention.
- **Disadvantages:** Little gain on uniform data.
- **Use when:** Clustered/pre-sorted input.

### 3. Count + rank capture

- **Definition:** Store atomicAdd's return value as the particle's slot.
- **Idea:** The count already decides the slot.
- **What it does:** Scatter = list[offsets[c] + rank[i]] = i, no atomics.
- **Advantages:** One atomic pass instead of two.
- **Disadvantages:** Non-deterministic order inside a cell.
- **Use when:** Default rebuild every step.

### 4. Sort pairs (linear)

- **Definition:** CUB SortPairs(cell, id) + offsets from sorted keys.
- **Idea:** Sorting does count+scan+scatter.
- **What it does:** Radix sort on 18 bits.
- **Advantages:** Stable, deterministic, contention-free.
- **Disadvantages:** Several passes.
- **Use when:** Deterministic simulations.

### 5. Sort pairs (Morton)

- **Definition:** Key = Morton (Z-order) code.
- **Idea:** Nearby cells nearby in memory.
- **What it does:** Same sort, different key.
- **Advantages:** Better locality for the consumer.
- **Disadvantages:** Bit interleaving.
- **Use when:** When the query dominates.

### 6. Query, linear order

- **Definition:** 27-cell radius search, threads in list order.
- **Idea:** Consumer of the cell list.
- **What it does:** Gather positions, scan neighbour cells.
- **Advantages:** Simple indexing.
- **Disadvantages:** y/z neighbours far apart in memory.
- **Use when:** Comparison point.

### 7. Query, Morton order

- **Definition:** Same query on the Morton list.
- **Idea:** Spatial locality -> cache reuse.
- **What it does:** Morton ids for neighbour cells.
- **Advantages:** Usually faster.
- **Disadvantages:** —
- **Use when:** Particle simulations.

### 8. Uniform vs clustered

- **Definition:** Two particle sets.
- **Idea:** Hot cells and load imbalance.
- **What it does:** Two tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Benchmark realistic distributions.

## Results

_Fill in after running: GPU, best strategy, time, GB/s (or Mitems/s), and why it won._
