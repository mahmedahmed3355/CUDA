# BFS frontier (work-queue compaction)

Level-synchronous BFS on 2M vertices: each level compacts newly discovered vertices into the next frontier, deduplicated by atomicCAS.

Program: `cmp_bfs_frontier_optimized` (file `cmp_bfs_frontier_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_bfs_frontier_optimized.cu -o cmp_bfs_frontier_optimized
./cmp_bfs_frontier_optimized
```

Every strategy is validated against a CPU reference (exact order for ordered strategies, an order-independent fingerprint for unordered ones) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Status array, no queue

- **Definition:** Scan all V per level.
- **Idea:** No compaction.
- **What it does:** Benign-race level writes.
- **Advantages:** Simple.
- **Disadvantages:** O(levels x V).
- **Use when:** Tiny graphs.

### 2. Thread per vertex + atomic

- **Definition:** CAS claims, atomic append.
- **Idea:** Basic queue.
- **What it does:** Per-discovery atomics.
- **Advantages:** Work ~ frontier.
- **Disadvantages:** Contention, degree imbalance.
- **Use when:** Baseline.

### 3. Warp per vertex + warp append

- **Definition:** Lanes share edges, ballot append.
- **Idea:** Balance + aggregation.
- **What it does:** One atomic per warp step.
- **Advantages:** Robust.
- **Disadvantages:** Idle lanes on low degree.
- **Use when:** Default top-down.

### 4. Hierarchical smem queue

- **Definition:** Block queue in smem, one global atomic per block.
- **Idea:** Two-level aggregation.
- **What it does:** Coalesced copy, overflow path.
- **Advantages:** Fewest atomics.
- **Disadvantages:** Smem capacity.
- **Use when:** Large frontiers.

### 5. Marks + ordered Flagged

- **Definition:** Plain stores, then CUB select level == d+1.
- **Idea:** Deterministic queue order.
- **What it does:** Scans V per level.
- **Advantages:** Reproducible, ordered.
- **Disadvantages:** V-sized scan per level.
- **Use when:** Reproducible traversal.

### 6. Direction-optimizing

- **Definition:** Bottom-up with early exit when the frontier is large.
- **Idea:** Search from the unvisited side.
- **What it does:** Heuristic switch.
- **Advantages:** Far fewer edge checks mid-BFS.
- **Disadvantages:** Heuristic tuning.
- **Use when:** Small-world graphs.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
