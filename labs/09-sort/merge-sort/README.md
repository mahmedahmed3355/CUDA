# Device-wide merge sort

Sort 16M keys with merge passes over block-sorted tiles; parallelize each merge by splitting the OUTPUT (merge path). Plus a struct sort with a custom comparator.

Program: `srt_merge_sort_optimized` (file `srt_merge_sort_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo srt_merge_sort_optimized.cu -o srt_merge_sort_optimized
./srt_merge_sort_optimized
```

Every strategy is validated against a CPU reference (std::sort / std::stable_sort) and timed with CUDA events (the copy that restores the unsorted input is excluded); the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Thread per merge

- **Definition:** One thread merges two runs.
- **Idea:** Naive parallelization.
- **What it does:** Threads halve each pass.
- **Advantages:** Simple.
- **Disadvantages:** Last passes are serial.
- **Use when:** Never.

### 2. Rank merge

- **Definition:** Position = own index + binary-search rank in the other run.
- **Idea:** Thread per element.
- **What it does:** lower_bound / upper_bound for stability.
- **Advantages:** Balanced, simple.
- **Disadvantages:** O(N log w) memory work per pass.
- **Use when:** Short runs.

### 3. Merge path

- **Definition:** Diagonal binary search splits outputs into equal chunks; smem staging.
- **Idea:** Split the output, not the inputs.
- **What it does:** 8 outputs per thread, coalesced store.
- **Advantages:** Balanced, O(N) per pass.
- **Disadvantages:** Two-level search; more code.
- **Use when:** Default hand-written.

### 4. CUB DeviceMergeSort

- **Definition:** Library merge sort.
- **Idea:** Production comparator sort.
- **What it does:** —
- **Advantages:** Any comparator.
- **Disadvantages:** Slower than radix for ints.
- **Use when:** Custom orders.

### 5. CUB radix (comparison)

- **Definition:** Radix sort of the same keys.
- **Idea:** Integer alternative.
- **What it does:** 4 passes.
- **Advantages:** Faster for ints.
- **Disadvantages:** Needs bit-encodable keys.
- **Use when:** Integer keys.

### 6. Custom comparator

- **Definition:** Records by score desc, id asc.
- **Idea:** No key encoding needed.
- **What it does:** CUB merge sort with functor.
- **Advantages:** General.
- **Disadvantages:** —
- **Use when:** Struct / multi-key orders.

## Results

_Fill in after running: GPU, best strategy, time, Mkeys/s, and why it won._
