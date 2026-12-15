# Sort-merge equi-join

Many-to-many join of two sorted tables: bounds -> counts -> scan -> expand. Skewed keys make per-row expansion imbalanced.

Program: `mrg_merge_join_optimized` (file `mrg_merge_join_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_merge_join_optimized.cu -o mrg_merge_join_optimized
./mrg_merge_join_optimized
```

Every strategy is validated against a CPU reference (std::merge / std::set_* / std::lower_bound / a sequential join) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Binary-search bounds + per-row expand

- **Definition:** lower/upper bound per left row.
- **Idea:** Direct join.
- **What it does:** Thread writes its matches.
- **Advantages:** Simple.
- **Disadvantages:** Imbalanced on skew.
- **Use when:** No skew.

### 2. Merge-based bounds + per-row expand

- **Definition:** Two merge-path passes give all bounds.
- **Idea:** Sorted R: stream instead of search.
- **What it does:** O(|R| + |S|).
- **Advantages:** No random searches.
- **Disadvantages:** Expansion still imbalanced.
- **Use when:** Large sorted inputs.

### 3. Binary-search bounds + load-balanced

- **Definition:** Thread per output pair, row via search in offsets.
- **Idea:** Balance over outputs.
- **What it does:** Coalesced writes.
- **Advantages:** Robust to skew.
- **Disadvantages:** Search per output.
- **Use when:** Skewed keys.

### 4. Hash join

- **Definition:** RLE of S into a hash table, R probes.
- **Idea:** No sorted probe side needed.
- **What it does:** Build + probe + balanced expand.
- **Advantages:** Works for unsorted R.
- **Disadvantages:** Hash table memory.
- **Use when:** Unsorted / reused S.

### 5. Skew sweep

- **Definition:** Uniform vs one hot key.
- **Idea:** Show imbalance.
- **What it does:** Two tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Testing joins.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
