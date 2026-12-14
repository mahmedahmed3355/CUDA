# Score filter + non-maximum suppression

Detection post-processing: filter 20K boxes by score, sort, NMS (greedy, sequential by definition), compact kept boxes.

Program: `cmp_box_nms_optimized` (file `cmp_box_nms_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_box_nms_optimized.cu -o cmp_box_nms_optimized
./cmp_box_nms_optimized
```

Every strategy is validated against a CPU reference (exact order for ordered strategies, an order-independent fingerprint for unordered ones) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1a. Filter, warp-aggregated

- **Definition:** Unordered survivor indices.
- **Idea:** Plain compaction.
- **What it does:** One atomic per warp.
- **Advantages:** Fast.
- **Disadvantages:** Unordered (sort needed anyway).
- **Use when:** Order irrelevant.

### 1b. Ordered filter + sort

- **Definition:** CUB Flagged + SortPairsDescending.
- **Idea:** Prepare greedy order.
- **What it does:** Library calls.
- **Advantages:** Ordered, stable.
- **Disadvantages:** —
- **Use when:** Default before NMS.

### 2. Greedy serial

- **Definition:** One thread runs the definition.
- **Idea:** Reference.
- **What it does:** O(kept x n).
- **Advantages:** Exact.
- **Disadvantages:** One thread.
- **Use when:** Never.

### 3. Bitmask + serial sweep

- **Definition:** Parallel 64x64 IoU tiles -> 64-bit masks; one thread ORs.
- **Idea:** Parallelize the quadratic part.
- **What it does:** torchvision-style.
- **Advantages:** Exact, mostly parallel.
- **Disadvantages:** n^2/8 bytes masks.
- **Use when:** Exact NMS.

### 4. Bitmask + warp sweep

- **Definition:** 32 lanes OR mask rows; removed bits in smem.
- **Idea:** Parallelize the sweep's inner loop.
- **What it does:** __syncwarp per box.
- **Advantages:** Faster exact NMS.
- **Disadvantages:** Still sequential over boxes.
- **Use when:** Default exact.

### 5. Fast-NMS

- **Definition:** Keep if no higher box overlaps.
- **Idea:** Drop the dependency.
- **What it does:** Warp per box, __any_sync.
- **Advantages:** Fully parallel.
- **Disadvantages:** Suppresses more (approximate).
- **Use when:** Real-time detectors.

### 6. Compact kept boxes

- **Definition:** CUB Flagged on keep flags.
- **Idea:** Final output.
- **What it does:** Ordered.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Always.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
