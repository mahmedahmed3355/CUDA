# Batched per-tile histograms + CLAHE

One 256-bin histogram per 64x64 tile of a 4096x4096 image (4,096 histograms), and the full CLAHE pipeline: clip, redistribute, CDF, LUT, bilinear interpolation between tile LUTs.

Program: `histogram_batched_clahe_optimized` (file `histogram_batched_clahe_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_batched_clahe_optimized.cu -o histogram_batched_clahe_optimized
./histogram_batched_clahe_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the program ends with the results table and a FINAL COMPARISON TABLE comment.

## Strategies

### 1. One thread per tile

- **Definition:** Thread t counts tile t into global memory.
- **Idea:** No atomics needed (single owner).
- **What it does:** Nested loops per thread.
- **Advantages:** No atomics.
- **Disadvantages:** 4,096 threads only; uncoalesced reads.
- **Use when:** Never.

### 2. Block per tile, byte loads

- **Definition:** Block owns a tile: shared bins, plain store of 256 results.
- **Idea:** One owner = no global atomics, no merge.
- **What it does:** Shared atomics.
- **Advantages:** Coalesced, parallel.
- **Disadvantages:** Byte loads.
- **Use when:** Tiles not multiple of 16 wide.

### 3. Warp per tile

- **Definition:** 8 tiles per block, per-warp shared histograms.
- **Idea:** Warp-level sync only.
- **What it does:** uint32 loads per lane.
- **Advantages:** Good for small tiles.
- **Disadvantages:** More work per thread.
- **Use when:** Tiles <= 32x32.

### 4. Block per tile, uint4

- **Definition:** 16 pixels per load.
- **Idea:** Cut load instructions.
- **What it does:** tile_hist_shared<true>.
- **Advantages:** Fastest.
- **Disadvantages:** T multiple of 16.
- **Use when:** Default.

### 5. CUB per tile

- **Definition:** HistogramEven (2D region form) once per tile.
- **Idea:** Show the cost of a launch per small problem.
- **What it does:** 4,096 library calls.
- **Advantages:** Easy to write.
- **Disadvantages:** Launch-bound.
- **Use when:** Never in a loop over many items.

### 6. CLAHE separate

- **Definition:** Histogram kernel -> clip/CDF/LUT kernel -> interpolation.
- **Idea:** Modular pipeline.
- **What it does:** 3 launches; histogram written to memory.
- **Advantages:** Histograms available for other uses.
- **Disadvantages:** Extra round trip.
- **Use when:** When histograms are also needed.

### 7. CLAHE fused

- **Definition:** Histogram + clip + CDF + LUT in one block per tile.
- **Idea:** Consume the histogram while it is in shared memory.
- **What it does:** 2 launches.
- **Advantages:** Fewer launches and bytes.
- **Disadvantages:** Less modular.
- **Use when:** Default CLAHE.

### 8. Tile-size sweep

- **Definition:** T = 32/64/128.
- **Idea:** Fewer larger tiles vs more smaller ones.
- **What it does:** Fused pipeline per T.
- **Advantages:** Shows occupancy/size trade-off.
- **Disadvantages:** —
- **Use when:** Pick T for the image.

## Results

_Fill in after running: GPU, best strategy, time, GB/s (or Mitems/s), and why it won._
