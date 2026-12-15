# Stable merge of key-value pairs

Merge sorted (key, payload) tables stably. The merge decision needs only keys: the question is how to move 4-byte values vs 32-byte records.

Program: `mrg_merge_pairs_optimized` (file `mrg_merge_pairs_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo mrg_merge_pairs_optimized.cu -o mrg_merge_pairs_optimized
./mrg_merge_pairs_optimized
```

Every strategy is validated against a CPU reference (std::merge / std::set_* / std::lower_bound / a sequential join) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Merge path, 4-byte values

- **Definition:** Values staged in smem next to keys.
- **Idea:** Small payload rides along.
- **What it does:** One pass.
- **Advantages:** Cheapest.
- **Disadvantages:** Only small payloads.
- **Use when:** Default small payloads.

### 2. Merge path, 32-byte records

- **Definition:** Records read by source position, written in order.
- **Idea:** Payload moved directly.
- **What it does:** One pass.
- **Advantages:** No extra arrays.
- **Disadvantages:** Wide reads in the merge loop.
- **Use when:** Records needed once.

### 3. Merge sources + gather

- **Definition:** Key-only merge writes source ids; then gather records.
- **Idea:** Move the payload once.
- **What it does:** Two kernels.
- **Advantages:** Lean merge; reusable permutation.
- **Disadvantages:** Extra pass.
- **Use when:** Wide records / many columns.

### 4. thrust::merge_by_key

- **Definition:** Library.
- **Idea:** Baseline.
- **What it does:** —
- **Advantages:** Stable.
- **Disadvantages:** —
- **Use when:** Production.

### 5. Stability check

- **Definition:** Source ids as payload with duplicate keys.
- **Idea:** Prove A-before-B.
- **What it does:** Exact comparison.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Always for stable merges.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
