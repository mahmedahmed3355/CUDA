# Basic histogram (256 bins, uint8)

Count how many times each byte value 0..255 appears in 64M bytes (image intensities, byte statistics, the first pass of compression and of radix sort). The textbook histogram: many threads update few bins, so the whole optimization story is about ATOMIC CONTENTION.

Program: `histogram_basic_optimized` (file `histogram_basic_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_basic_optimized.cu -o histogram_basic_optimized
./histogram_basic_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the program ends with the results table and a FINAL COMPARISON TABLE comment.

## Strategies

### 1. One thread, sequential

- **Definition:** A single GPU thread loops over all bytes.
- **Idea:** Reference and lower bound of parallelism.
- **What it does:** hist[v]++ for every byte.
- **Advantages:** Trivially correct.
- **Disadvantages:** Uses 1 of ~100K threads.
- **Use when:** Never; validation only.

### 2. Global atomics

- **Definition:** Thread per byte, atomicAdd on the global histogram.
- **Idea:** Let the hardware serialize the updates.
- **What it does:** One L2 atomic per byte.
- **Advantages:** Simplest parallel version.
- **Disadvantages:** 256 addresses hammered by millions of threads: same-address atomics serialize in L2; worst on images with large flat regions.
- **Use when:** Baseline only.

### 3. Shared-memory privatization

- **Definition:** Each block owns a private 256-bin copy in shared memory, merged into global at the end.
- **Idea:** Move contention from global L2 to on-chip shared atomics and divide it by the number of blocks.
- **What it does:** Zero shared bins, count with shared atomics, one global atomic per non-empty bin per block.
- **Advantages:** Typically an order of magnitude faster than 2.
- **Disadvantages:** Merge cost per block; contention inside a block remains.
- **Use when:** The basic pattern for any histogram that fits on chip.

### 4. + grid-stride loop

- **Definition:** Launch only as many blocks as fit at once; each loops over the input.
- **Idea:** Fewer blocks = fewer merges; each block amortizes its zero+merge over more data.
- **What it does:** Grid sized from occupancy; strided loop.
- **Advantages:** Fewer global merge atomics.
- **Disadvantages:** None significant.
- **Use when:** Always combine with privatization.

### 5. Per-warp sub-histograms

- **Definition:** 8 private copies per block, one per warp (8 KB).
- **Idea:** Warps no longer collide with each other; only lanes of the same warp do.
- **What it does:** Warp w updates copy w; the copies are summed at the end.
- **Advantages:** Less intra-block contention.
- **Disadvantages:** 8x shared memory and merge work.
- **Use when:** Skewed data (few hot values).

### 6. Replicated, interleaved copies

- **Definition:** 8 copies laid out as s[v*8 + lane%8].
- **Idea:** Lanes with the same value hit different addresses AND different banks.
- **What it does:** Copy chosen by lane, interleaved layout.
- **Advantages:** Cuts same-address collisions inside a warp.
- **Disadvantages:** More shared memory; interleaved merge.
- **Use when:** Very low-entropy data (constant regions).

### 7. Warp aggregation

- **Definition:** __match_any_sync finds lanes with the same value; the leader adds the group size.
- **Idea:** Turn k equal updates into one atomic of +k.
- **What it does:** Match, popc, one atomic per distinct value per warp.
- **Advantages:** Huge win when values repeat inside a warp.
- **Disadvantages:** Match instruction overhead on random data.
- **Use when:** Smooth images, masks, skewed data.

### 8. Run aggregation in registers

- **Definition:** Each thread counts runs of equal consecutive bytes before issuing an atomic.
- **Idea:** Neighbouring pixels are often equal: one atomic per run instead of per byte.
- **What it does:** Keep (value, run length) in registers, flush on change.
- **Advantages:** Very cheap, big win on smooth data.
- **Disadvantages:** No gain on noise.
- **Use when:** Image data, sorted/clustered keys.

### 9. Vectorized uint4 + per-warp

- **Definition:** 16 bytes per 128-bit load, unpacked in registers.
- **Idea:** Fewer load instructions; full memory bandwidth.
- **What it does:** uint4 loads, byte extraction with shifts.
- **Advantages:** Removes the load-instruction bottleneck.
- **Disadvantages:** Needs alignment and a tail path.
- **Use when:** Always for byte data.

### 10. Two-level deterministic merge

- **Definition:** Each block writes its full private histogram to a partials array; a second kernel sums the partials.
- **Idea:** No global atomics at all; the summation order is fixed.
- **What it does:** partials[block][256] then a reduce kernel.
- **Advantages:** Deterministic, no global atomics.
- **Disadvantages:** Extra kernel and partials traffic.
- **Use when:** When reproducibility or atomics-free code matters.

### 11. CUB HistogramEven

- **Definition:** Library call with 257 levels over [0, 256).
- **Idea:** Production baseline.
- **What it does:** Privatized histogram tuned by NVIDIA.
- **Advantages:** Robust, maintained.
- **Disadvantages:** Less control; may not use run aggregation.
- **Use when:** Production code.

### 12. Best combination

- **Definition:** uint4 loads + per-warp copies + run aggregation.
- **Idea:** Stack the wins that do not conflict.
- **What it does:** Template h_vec<RUNS, PERWARP>.
- **Advantages:** Fastest across data types.
- **Disadvantages:** More code.
- **Use when:** The reference implementation.

### 13. Data sweep

- **Definition:** Uniform noise / smooth image / constant image.
- **Idea:** Contention depends on the data, not only the code.
- **What it does:** Runs every strategy on all three.
- **Advantages:** Shows which trick helps where.
- **Disadvantages:** —
- **Use when:** Always benchmark with realistic data.

## Results

_Fill in after running: GPU, best strategy, time, GB/s (or Mitems/s), and why it won._
