# Small-bin histogram (4..32 bins)

Count class labels in a segmentation mask (4-32 classes, 70% background). Few bins = extreme contention, but also an opportunity: counters fit in REGISTERS.

Program: `histogram_small_bins_optimized` (file `histogram_small_bins_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_small_bins_optimized.cu -o histogram_small_bins_optimized
./histogram_small_bins_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the program ends with the results table and a FINAL COMPARISON TABLE comment.

## Strategies

### 1. One thread, sequential

- **Definition:** Single thread.
- **Idea:** Reference.
- **What it does:** Loop.
- **Advantages:** Correct.
- **Disadvantages:** No parallelism.
- **Use when:** Validation.

### 2. Global atomics

- **Definition:** One global atomic per label.
- **Idea:** Baseline.
- **What it does:** Thread per label.
- **Advantages:** Simple.
- **Disadvantages:** All threads on ~4-32 addresses: worst contention possible.
- **Use when:** Never.

### 3. Shared privatization

- **Definition:** Block-private B bins.
- **Idea:** Move contention on chip.
- **What it does:** Grid-stride, merge.
- **Advantages:** Much better than 2.
- **Disadvantages:** Still 256 threads on B addresses.
- **Use when:** Baseline for small B.

### 4. Per-warp sub-histograms

- **Definition:** One copy per warp.
- **Idea:** Remove inter-warp collisions.
- **What it does:** 8 copies of B bins.
- **Advantages:** Cheap with small B.
- **Disadvantages:** Intra-warp collisions remain.
- **Use when:** Moderate skew.

### 5. Warp aggregation

- **Definition:** __match_any_sync on the label.
- **Idea:** Merge equal labels in a warp.
- **What it does:** One atomic per distinct label per warp.
- **Advantages:** Big win with few classes.
- **Disadvantages:** Match cost.
- **Use when:** Skewed masks.

### 6. Ballot counting

- **Definition:** For each bin b: m = __ballot_sync(key == b); lane b adds __popc(m).
- **Idea:** Counting by voting: no atomics at all in the loop, counts live in registers.
- **What it does:** B ballots per 32 labels.
- **Advantages:** Zero contention by construction.
- **Disadvantages:** Cost grows linearly with B.
- **Use when:** B <= 32.

### 7. Ballot + uint4

- **Definition:** Each lane loads 16 labels, ballots over them.
- **Idea:** Amortize the loop over vector loads.
- **What it does:** Template sb_ballot<B, VEC>.
- **Advantages:** Bandwidth-bound for small B.
- **Disadvantages:** Only for B <= 32.
- **Use when:** Small class counts.

### 8. Packed 8-bit counters (SWAR)

- **Definition:** 4 counters of 8 bits in one 32-bit register; flushed every 240 labels before overflow.
- **Idea:** Count 4 bins with one add instruction.
- **What it does:** words[w] += (key>>2 == w) ? inc : 0, periodic flush.
- **Advantages:** Fewest instructions per label.
- **Disadvantages:** Overflow bookkeeping; B/4 registers.
- **Use when:** Very small B (4-16).

### 9. CUB HistogramEven

- **Definition:** Library call.
- **Idea:** Baseline.
- **What it does:** —
- **Advantages:** Maintained.
- **Disadvantages:** Not specialized for tiny B.
- **Use when:** Production baseline.

### 10. Bin-count sweep

- **Definition:** B = 4, 8, 16, 32.
- **Idea:** The best strategy changes with B.
- **What it does:** Templated runs.
- **Advantages:** Shows the crossover.
- **Disadvantages:** —
- **Use when:** Choose by B.

## Results

_Fill in after running: GPU, best strategy, time, GB/s (or Mitems/s), and why it won._
