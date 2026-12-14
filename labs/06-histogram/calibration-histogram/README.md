# Calibration histogram for INT8/FP8 quantization

Post-training quantization picks a clipping threshold from the histogram of |activations| collected over calibration batches: absmax, percentile, or entropy/KL (TensorRT's calibrator).

Program: `histogram_calibration_optimized` (file `histogram_calibration_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo histogram_calibration_optimized.cu -o histogram_calibration_optimized
./histogram_calibration_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the program ends with the results table and a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Global atomics

- **Definition:** Global atomic per activation, 16 batches accumulated.
- **Idea:** Baseline.
- **What it does:** Thread per value.
- **Advantages:** Simple.
- **Disadvantages:** Near-zero activations hammer the first bins.
- **Use when:** Never.

### 2. Shared privatized (8 KB)

- **Definition:** 2048 shared bins per block.
- **Idea:** Standard privatization.
- **What it does:** Grid-stride, merge.
- **Advantages:** Fast.
- **Disadvantages:** Hot low bins still contended in-block.
- **Use when:** Default.

### 3. Per-warp copies (64 KB)

- **Definition:** 8 copies of 2048 bins, opt-in smem.
- **Idea:** Split the hot bins across warps.
- **What it does:** Sum copies at the end.
- **Advantages:** Less contention.
- **Disadvantages:** Lower occupancy; 8x merge.
- **Use when:** Very peaked activations.

### 4. Last-block-done percentile

- **Definition:** After merging, blocks take tickets; the last one scans the 2048 bins and writes the percentile bin.
- **Idea:** Fuse a small dependent step into the same launch.
- **What it does:** __threadfence + atomic ticket + block scan.
- **Advantages:** Saves a launch and a pass.
- **Disadvantages:** Last block works while the GPU idles.
- **Use when:** Percentile calibration.

### 5. absmax

- **Definition:** Warp-shuffle max + atomicMax on float bits.
- **Idea:** Non-negative float bits sort like integers.
- **What it does:** One atomic per block.
- **Advantages:** One pass, exact.
- **Disadvantages:** —
- **Use when:** Always the first pass.

### 6. KL search: CPU vs GPU

- **Definition:** 1,921 candidates; GPU uses one block per candidate.
- **Idea:** The search is embarrassingly parallel.
- **What it does:** P with folded outliers vs 128-level Q; KL in double.
- **Advantages:** Orders of magnitude faster than the CPU loop.
- **Disadvantages:** Double-precision math.
- **Use when:** Entropy calibration.

### 7. Threshold comparison

- **Definition:** absmax vs 99.99% vs KL -> int8 MSE.
- **Idea:** Show why calibration matters.
- **What it does:** MSE over all activations.
- **Advantages:** Concrete quality numbers.
- **Disadvantages:** —
- **Use when:** Choosing a calibrator.

## Results

_Fill in after running: GPU, best strategy, time, GB/s (or Mitems/s), and why it won._
