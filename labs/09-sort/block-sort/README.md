# Block-level sort (many small arrays)

Sort many independent arrays of 256 / 1,024 / 4,096 keys, one block per array, entirely in shared memory and registers. The building block of every device-wide sort.

Program: `srt_block_sort_optimized` (file `srt_block_sort_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo srt_block_sort_optimized.cu -o srt_block_sort_optimized
./srt_block_sort_optimized
```

Every strategy is validated against a CPU reference (std::sort / std::stable_sort) and timed with CUDA events (the copy that restores the unsorted input is excluded); the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Odd-even transposition

- **Definition:** N rounds of neighbour compare-exchanges in smem.
- **Idea:** Simplest network.
- **What it does:** One barrier per round.
- **Advantages:** Trivial, branch-free.
- **Disadvantages:** N^2 compares, N barriers.
- **Use when:** Teaching only.

### 2. Bitonic in shared memory

- **Definition:** log^2 N stages of i <-> i^j compare-exchanges.
- **Idea:** Parallel stages.
- **What it does:** One barrier per stage.
- **Advantages:** 78 stages for 4,096.
- **Disadvantages:** Every stage via smem + barrier.
- **Use when:** Simple, any comparator.

### 3. Bitonic in registers + shuffles + smem

- **Definition:** Small strides in registers, warp strides via __shfl_xor_sync, large strides via smem.
- **Idea:** Most stages need no smem and no barrier.
- **What it does:** Keep-min/max formulation.
- **Advantages:** Far fewer barriers and smem accesses.
- **Disadvantages:** More code; static register indexing.
- **Use when:** Default hand-written block sort.

### 4. CUB BlockRadixSort

- **Definition:** Digit passes with block histogram + scan + exchange.
- **Idea:** Data-independent O(N) per pass.
- **What it does:** 8 passes of 4 bits.
- **Advantages:** Fast for integer keys.
- **Disadvantages:** Limited key types.
- **Use when:** Integer/float keys.

### 5. CUB BlockMergeSort

- **Definition:** Register sort + merge-path merges.
- **Idea:** Comparison sort with any comparator.
- **What it does:** log2(BLOCK) merge rounds.
- **Advantages:** Custom orders.
- **Disadvantages:** O(N log N).
- **Use when:** Custom comparators.

### 6. Size sweep

- **Definition:** N = 256 / 1,024 / 4,096.
- **Idea:** Strategy ranking changes with N.
- **What it does:** Three tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Picking a method.

## Results

_Fill in after running: GPU, best strategy, time, Mkeys/s, and why it won._
