# Joint histogram (256 x 256) + mutual information

The 2D histogram of two aligned images and the mutual information computed from it: the inner loop of multimodal medical image registration (CT vs MRI). 65,536 uint32 bins (256 KB) do not fit in shared memory.

Program: `histogram_joint_optimized` (file `histogram_joint_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_joint_optimized.cu -o histogram_joint_optimized
./histogram_joint_optimized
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

- **Definition:** Thread per 4 pixels, global atomics on 65K bins.
- **Idea:** Baseline.
- **What it does:** uchar4 loads of both images.
- **Advantages:** Works for any size.
- **Disadvantages:** Correlated images hammer the diagonal.
- **Use when:** Independent/noisy images.

### 3. Reduced 64x64 bins

- **Definition:** Bin by (a>>2, b>>2): 16 KB in shared memory.
- **Idea:** Registration rarely needs 256 levels.
- **What it does:** Private copy, merge.
- **Advantages:** Fastest; smoother MI estimate.
- **Disadvantages:** Changes the result (coarser).
- **Use when:** Default for registration.

### 4. Multi-pass row ranges

- **Definition:** Pass p privatizes rows [p*R, (p+1)*R).
- **Idea:** Full resolution with uint32 counters.
- **What it does:** 256/R launches.
- **Advantages:** Any GPU.
- **Disadvantages:** Images reread per pass.
- **Use when:** Full resolution on small-smem GPUs.

### 5. 16-bit packed counters

- **Definition:** Two 16-bit counters per word, 128 KB opt-in smem; <= 65,280 pixels per block.
- **Idea:** Halve counter size so 256x256 fits on chip.
- **What it does:** atomicAdd(&w[k>>1], 1 << 16*(k&1)).
- **Advantages:** One pass, full resolution.
- **Disadvantages:** Needs >= 128 KB smem; heavy merges for independent images.
- **Use when:** A100/H100, correlated images.

### 6. Warp aggregation

- **Definition:** Match on the 16-bit key a*256+b.
- **Idea:** Correlated pairs repeat in a warp.
- **What it does:** Leader global atomics.
- **Advantages:** No smem limit.
- **Disadvantages:** Little gain on noise.
- **Use when:** Flat/correlated data.

### 7. Mutual information

- **Definition:** One block: marginals + sum p log(p/(pa pb)) in double.
- **Idea:** Consume the histogram on the GPU.
- **What it does:** Shuffle reduction.
- **Advantages:** No host round-trip.
- **Disadvantages:** Single block (fine for 65K bins).
- **Use when:** Registration loops.

### 8. Correlated vs independent

- **Definition:** CT/MRI-like vs random pair.
- **Idea:** Cost moves between contention and merge traffic.
- **What it does:** Two tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Benchmark both.

## Results

_Fill in after running: GPU, best strategy, time, GB/s (or Mitems/s), and why it won._
