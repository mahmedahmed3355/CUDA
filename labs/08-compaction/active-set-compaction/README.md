# Active-set (wavefront) compaction

Iterative per-element work with heavy-tailed lifetimes (escape-time iterations, max 1,024): warps run until their slowest lane; compaction refills warps.

Program: `cmp_active_set_optimized` (file `cmp_active_set_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo cmp_active_set_optimized.cu -o cmp_active_set_optimized
./cmp_active_set_optimized
```

Every strategy is validated against a CPU reference (exact order for ordered strategies, an order-independent fingerprint for unordered ones) and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Iterate to completion

- **Definition:** One kernel, full loops.
- **Idea:** Baseline.
- **What it does:** Divergent tails.
- **Advantages:** No overhead.
- **Disadvantages:** Idle lanes.
- **Use when:** Uniform work.

### 2. Rounds over all elements

- **Definition:** 32 iterations per round, all N launched.
- **Idea:** Naive rounds.
- **What it does:** Done flags.
- **Advantages:** —
- **Disadvantages:** Launches finished threads every round.
- **Use when:** Never.

### 3. Active list, warp-aggregated

- **Definition:** Survivors appended each round.
- **Idea:** Refill warps.
- **What it does:** Unordered list.
- **Advantages:** Fewer idle lanes.
- **Disadvantages:** Compaction + host sync per round.
- **Use when:** Heavy-tailed work.

### 4. Active list, ordered

- **Definition:** CUB Flagged each round.
- **Idea:** Keep spatial coherence.
- **What it does:** Stable list.
- **Advantages:** Coherent warps.
- **Disadvantages:** CUB cost per round.
- **Use when:** Coherent workloads.

### 5. Compaction every 4 rounds

- **Definition:** Amortize compactions.
- **Idea:** Trade idle lanes for fewer compactions.
- **What it does:** Same list reused.
- **Advantages:** Less overhead.
- **Disadvantages:** More idle lanes.
- **Use when:** Cheap rounds.

### 6. Persistent + dynamic fetching

- **Definition:** Each thread grabs new elements with atomicAdd.
- **Idea:** Refill lanes without lists.
- **What it does:** One atomic per element.
- **Advantages:** No rounds, no syncs.
- **Disadvantages:** Lockstep divergence remains.
- **Use when:** State fits in registers.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
