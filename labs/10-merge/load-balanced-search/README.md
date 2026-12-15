# Load-balanced search (CSR expand)

For every work item of a CSR (4M rows, power-law lengths) find its row: parallelize over items, answer 'which row' for all items with a merge of item ids and row ends.

Program: `mrg_load_balanced_search_optimized` (file `mrg_load_balanced_search_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_load_balanced_search_optimized.cu -o mrg_load_balanced_search_optimized -lcusparse
./mrg_load_balanced_search_optimized
```

Every strategy is validated against a CPU reference (std::merge / std::set_* / std::lower_bound / a sequential join) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Thread per row

- **Definition:** Loop over the row's items.
- **Idea:** Owner-parallel.
- **What it does:** One store per item.
- **Advantages:** Simple.
- **Disadvantages:** Hubs serialize.
- **Use when:** Uniform short rows.

### 2. Warp per row

- **Definition:** Lanes share a row.
- **Idea:** Owner-parallel, wider.
- **What it does:** Strided stores.
- **Advantages:** Long rows faster.
- **Disadvantages:** Idle lanes on short rows.
- **Use when:** Uniform long rows.

### 3. Thread per item + binary search

- **Definition:** Search row offsets per item.
- **Idea:** Item-parallel.
- **What it does:** log R loads.
- **Advantages:** Balanced.
- **Disadvantages:** Search cost.
- **Use when:** Simple, robust.

### 4. Merge-path LBS

- **Definition:** Merge item ids with row ends; tiles bounded in items + rows.
- **Idea:** Item-parallel without searches per item.
- **What it does:** Smem row ends, per-thread walk.
- **Advantages:** Balanced, cheap.
- **Disadvantages:** More code.
- **Use when:** Default irregular work.

### 5. cuSPARSE Xcsr2coo

- **Definition:** Library.
- **Idea:** Baseline.
- **What it does:** —
- **Advantages:** Maintained.
- **Disadvantages:** Only this operation.
- **Use when:** CSR -> COO.

### 6. Row-length sweep

- **Definition:** Uniform vs power-law.
- **Idea:** Show imbalance.
- **What it does:** Two tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Testing.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
