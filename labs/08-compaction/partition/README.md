# Partition (two-way and three-way, stable)

Compaction that keeps both sides (std::stable_partition) and three-way splits for pivots/bucketing. One scan can count several classes by packing counters.

Program: `cmp_partition_optimized` (file `cmp_partition_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_partition_optimized.cu -o cmp_partition_optimized
./cmp_partition_optimized
```

Every strategy is validated against a CPU reference (exact order for ordered strategies, an order-independent fingerprint for unordered ones) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Two compactions

- **Definition:** Select true, then select false.
- **Idea:** Reuse compaction.
- **What it does:** 2 passes.
- **Advantages:** Stable, simple.
- **Disadvantages:** Reads input twice + 2 scans.
- **Use when:** Simplest stable.

### 2. Two atomic counters

- **Definition:** Front counter up, back counter down, warp-aggregated.
- **Idea:** Fill from both ends.
- **What it does:** One pass.
- **Advantages:** Fast.
- **Disadvantages:** Unordered both sides.
- **Use when:** Order irrelevant.

### 3. Tile count -> scan -> scatter

- **Definition:** One scan gives both offsets (false = before - trues).
- **Idea:** Stable both sides.
- **What it does:** 2 reads.
- **Advantages:** Stable, no atomics.
- **Disadvantages:** Second read.
- **Use when:** Default stable 2-way.

### 4. CUB DevicePartition::If

- **Definition:** Single pass.
- **Idea:** Library.
- **What it does:** Rejected side reversed.
- **Advantages:** Fast.
- **Disadvantages:** Reverse order on side 2.
- **Use when:** Production.

### 5a. Packed two-counter scan

- **Definition:** c0 | c1<<16 scanned once in the block.
- **Idea:** Several class counts in one scan.
- **What it does:** 3-way stable scatter.
- **Advantages:** One BlockScan for 3 classes.
- **Disadvantages:** Counts must fit 16 bits (tiles <= 65K).
- **Use when:** 3-way / k-way partitions.

### 5b. CUB three-way

- **Definition:** DevicePartition::If with two predicates.
- **Idea:** Library.
- **What it does:** Three outputs.
- **Advantages:** Single pass.
- **Disadvantages:** —
- **Use when:** Production 3-way.

### 6a. Move records

- **Definition:** Partition 16-byte records directly.
- **Idea:** Payload moves with the keys.
- **What it does:** Tile scatter on Rec.
- **Advantages:** One structure.
- **Disadvantages:** Moves 16 B per element twice.
- **Use when:** Payload needed contiguous.

### 6b. Indices + gather

- **Definition:** Partition 4-byte indices, gather records.
- **Idea:** Move the smallest identifier.
- **What it does:** Keys SoA + gather.
- **Advantages:** Less data in the partition.
- **Disadvantages:** Extra gather pass.
- **Use when:** Payload used later or only partly.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
