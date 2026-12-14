# Segmented sort

Sort 65,536 independent segments with lengths from 1 to 70K. The length distribution decides the worker size.

Program: `srt_segmented_sort_optimized` (file `srt_segmented_sort_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo srt_segmented_sort_optimized.cu -o srt_segmented_sort_optimized
./srt_segmented_sort_optimized
```

Every strategy is validated against a CPU reference (std::sort / std::stable_sort) and timed with CUDA events (the copy that restores the unsorted input is excluded); the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Global sort of (seg << 32 | key)

- **Definition:** One 49-bit radix sort.
- **Idea:** Fold the segment into the key.
- **What it does:** 7 passes of 8-byte keys.
- **Advantages:** Insensitive to lengths.
- **Disadvantages:** Global sort work.
- **Use when:** Simple, any distribution.

### 2. Two stable sorts

- **Definition:** Sort by key, then stable by segment id.
- **Idea:** LSD idea.
- **What it does:** 4 + 3 passes of pairs.
- **Advantages:** 32-bit keys only.
- **Disadvantages:** Two sorts.
- **Use when:** Alternative to 1.

### 3. CUB SegmentedRadixSort

- **Definition:** Block per segment.
- **Idea:** Independent segments.
- **What it does:** Library.
- **Advantages:** Good for medium segments.
- **Disadvantages:** Wasteful for tiny segments.
- **Use when:** Uniform medium segments.

### 4. CUB SegmentedSort

- **Definition:** Size-aware warp/block/device.
- **Idea:** Match worker to segment.
- **What it does:** Library.
- **Advantages:** Robust.
- **Disadvantages:** —
- **Use when:** Default.

### 5. Hand-made size bins

- **Definition:** Select by length, warp/block/device kernels.
- **Idea:** Binning is a compaction.
- **What it does:** 3 selects + 3 kernel kinds.
- **Advantages:** Customizable.
- **Disadvantages:** More code.
- **Use when:** Custom keys/fused work.

### 6. Distribution sweep

- **Definition:** Mixed vs uniform 384.
- **Idea:** Show sensitivity.
- **What it does:** Two tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Picking a method.

## Results

_Fill in after running: GPU, best strategy, time, Mkeys/s, and why it won._
