# RGB histogram (3 x 256 bins)

Per-channel histograms of a 4096x4096 RGBA image (colour statistics, white balance, image search features). Three histograms per pixel, interleaved input.

Program: `histogram_rgb_optimized` (file `histogram_rgb_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_rgb_optimized.cu -o histogram_rgb_optimized
./histogram_rgb_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the program ends with the results table and a FINAL COMPARISON TABLE comment.

## Strategies

### 1. One thread, sequential

- **Definition:** Single thread, 3 increments per pixel.
- **Idea:** Reference.
- **What it does:** Loop over pixels.
- **Advantages:** Correct.
- **Disadvantages:** No parallelism.
- **Use when:** Validation.

### 2. Global atomics

- **Definition:** 3 global atomics per pixel.
- **Idea:** Baseline.
- **What it does:** Thread per pixel.
- **Advantages:** Simple.
- **Disadvantages:** 768 hot addresses; solid colour = worst case.
- **Use when:** Never.

### 3. Three passes

- **Definition:** One launch per channel, privatized.
- **Idea:** Reuse a single-channel kernel.
- **What it does:** Reads the image 3 times.
- **Advantages:** Simple reuse.
- **Disadvantages:** 3x the memory traffic.
- **Use when:** Never when one pass is possible.

### 4. One pass, privatized 3x256

- **Definition:** Block-private 768 bins.
- **Idea:** Read each pixel once, update three histograms.
- **What it does:** Shared atomics, merge 768 bins.
- **Advantages:** 1/3 the traffic of 3.
- **Disadvantages:** Contention within a block.
- **Use when:** Default starting point.

### 5. Per-warp copies

- **Definition:** 8 copies of 3x256 (24 KB).
- **Idea:** Remove inter-warp collisions.
- **What it does:** Warp-private copies summed at the end.
- **Advantages:** Helps on flat images.
- **Disadvantages:** More shared memory.
- **Use when:** Photos with flat regions.

### 6. + uint4 loads

- **Definition:** 4 RGBA pixels per 128-bit load.
- **Idea:** Fewer load instructions.
- **What it does:** Template rgb_private<COPIES, VEC>.
- **Advantages:** Best general performance.
- **Disadvantages:** Alignment needed.
- **Use when:** Default.

### 7. Warp aggregation per channel

- **Definition:** __match_any_sync per channel.
- **Idea:** Merge equal values inside a warp.
- **What it does:** 3 match operations per pixel.
- **Advantages:** Huge win on solid colours.
- **Disadvantages:** Overhead on noise.
- **Use when:** Synthetic / flat images.

### 8. Planar layout

- **Definition:** R, G, B stored as 3 separate planes.
- **Idea:** Skip the unused alpha byte: 3 bytes per pixel instead of 4.
- **What it does:** uint4 per plane, 16 pixels per load.
- **Advantages:** 25% fewer bytes.
- **Disadvantages:** Requires planar data (a layout decision upstream).
- **Use when:** When you control the layout (CV pipelines).

### 9. CUB MultiHistogramEven<4,3>

- **Definition:** Library multi-channel histogram.
- **Idea:** Baseline.
- **What it does:** 4 channels in, 3 active.
- **Advantages:** Maintained.
- **Disadvantages:** Less tunable.
- **Use when:** Production.

### 10. Image sweep

- **Definition:** Photo / noise / solid colour.
- **Idea:** Contention depends on data.
- **What it does:** All strategies on all images.
- **Advantages:** Reveals worst cases.
- **Disadvantages:** —
- **Use when:** Benchmark realistically.

## Results

_Fill in after running: GPU, best strategy, time, GB/s (or Mitems/s), and why it won._
