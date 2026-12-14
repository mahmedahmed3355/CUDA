# Stream compaction (filter)

Keep x > t from 64M floats and pack them densely. The output position is a counter (atomics, unordered) or a prefix sum (ordered).

Program: `cmp_basic_optimized` (file `cmp_basic_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_basic_optimized.cu -o cmp_basic_optimized
./cmp_basic_optimized
```

Every strategy is validated against a CPU reference (exact order for ordered strategies, an order-independent fingerprint for unordered ones) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Sequential

- **Definition:** One thread filters everything.
- **Idea:** Reference.
- **What it does:** Ordered loop.
- **Advantages:** Correct.
- **Disadvantages:** No parallelism.
- **Use when:** Validation.

### 2. Atomic per kept element

- **Definition:** out[atomicAdd(&count,1)] = x.
- **Idea:** Counter hands out slots.
- **What it does:** One atomic per kept element.
- **Advantages:** Trivial.
- **Disadvantages:** All atomics on one address; unordered.
- **Use when:** Very low selectivity.

### 3. Warp-aggregated atomics

- **Definition:** ballot + popc, leader atomicAdd, shuffle base.
- **Idea:** One atomic per warp.
- **What it does:** Ordered inside a warp.
- **Advantages:** Up to 32x fewer atomics.
- **Disadvantages:** Unordered across warps.
- **Use when:** Order irrelevant.

### 4. Warp-aggregated, float4

- **Definition:** 4 ballots per float4 step, one atomic.
- **Idea:** Vector loads + fewer atomics.
- **What it does:** 128 elements per warp step.
- **Advantages:** Faster loads.
- **Disadvantages:** Unordered.
- **Use when:** Order irrelevant.

### 5. Block-aggregated + staging

- **Definition:** BlockScan ranks, smem staging, one atomic per 2,048-element tile.
- **Idea:** Coalesced writes, ~2,000x fewer atomics.
- **What it does:** Tile = 2 float4 per thread.
- **Advantages:** Best unordered.
- **Disadvantages:** Tiles land in arbitrary order.
- **Use when:** Default unordered.

### 6. Ordered 3-phase

- **Definition:** Tile counts -> scan -> tile scatter.
- **Idea:** Stable output from a scan of tile counts.
- **What it does:** Input read twice.
- **Advantages:** Stable, simple.
- **Disadvantages:** 2 reads.
- **Use when:** Ordered output, simple code.

### 7. CUB DeviceSelect::If

- **Definition:** Decoupled look-back single pass.
- **Idea:** Order without a second read.
- **What it does:** Library.
- **Advantages:** Ordered, one pass.
- **Disadvantages:** Less control.
- **Use when:** Default ordered.

### 8. Selectivity sweep

- **Definition:** 1% / 50% / 99%.
- **Idea:** Atomic contention and write volume change.
- **What it does:** Three tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Choosing a strategy.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
