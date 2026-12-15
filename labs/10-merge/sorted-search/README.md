# Sorted search (vectorized lower_bound)

lower_bound of many queries in 64M sorted keys. Binary search is latency-bound; cache the top levels, change the layout, or merge when queries are many and sorted.

Program: `mrg_sorted_search_optimized` (file `mrg_sorted_search_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_sorted_search_optimized.cu -o mrg_sorted_search_optimized
./mrg_sorted_search_optimized
```

Every strategy is validated against a CPU reference (std::merge / std::set_* / std::lower_bound / a sequential join) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Binary search, random order

- **Definition:** ~26 dependent loads per query.
- **Idea:** Baseline.
- **What it does:** Thread per query.
- **Advantages:** Simple.
- **Disadvantages:** Cache misses.
- **Use when:** Few queries.

### 2. Sorted queries

- **Definition:** Sort queries with ids, search, scatter back.
- **Idea:** Neighbouring threads share paths.
- **What it does:** CUB sort + search.
- **Advantages:** Coherent accesses.
- **Disadvantages:** Sort cost.
- **Use when:** Queries already sorted.

### 3. Smem splitters + bucket

- **Definition:** 4,096 splitters in smem, then a 16K bucket in global.
- **Idea:** Top 12 levels on chip.
- **What it does:** Grid-stride.
- **Advantages:** Half the global loads.
- **Disadvantages:** Smem per block.
- **Use when:** Default random queries.

### 4. Eytzinger layout

- **Definition:** BFS layout k -> 2k + (t[k] < x).
- **Idea:** Hot levels contiguous and cached.
- **What it does:** Rank array maps back.
- **Advantages:** Fewer misses, branch-free.
- **Disadvantages:** Separate layout.
- **Use when:** Static data, many lookups.

### 5. Merge-based search

- **Definition:** Merge sorted queries with data.
- **Idea:** O(N + Q) instead of Q log N.
- **What it does:** Merge path, record data count.
- **Advantages:** Streaming.
- **Disadvantages:** Needs sorted queries.
- **Use when:** Q comparable to N.

### 6. thrust::lower_bound

- **Definition:** Library.
- **Idea:** Baseline.
- **What it does:** —
- **Advantages:** Simple.
- **Disadvantages:** —
- **Use when:** Production.

### 7. Query-count sweep

- **Definition:** 1M vs 64M queries.
- **Idea:** Crossover search vs merge.
- **What it does:** Two tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Picking a method.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
