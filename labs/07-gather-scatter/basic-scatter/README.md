# Basic scatter: out[dst[i]] = in[i]

Each input writes to a data-dependent address (permutations, sort scatter passes, bucketing). Permutations are race-free; duplicate destinations are a race with a hardware-chosen winner.

Program: `gs_scatter_basic_optimized` (file `gs_scatter_basic_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo gs_scatter_basic_optimized.cu -o gs_scatter_basic_optimized
./gs_scatter_basic_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Contiguous copy

- **Definition:** Roofline.
- **Idea:** Reference.
- **What it does:** Copy.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Reference.

### 2. Naive scatter

- **Definition:** Thread i writes out[dst[i]].
- **Idea:** Reads perfect, writes irregular.
- **What it does:** Plain store.
- **Advantages:** Stores do not stall.
- **Disadvantages:** Partial-sector writes.
- **Use when:** One-off permutations.

### 3. Gather with inverse

- **Definition:** inv[dst[i]] = i once; out[j] = in[inv[j]].
- **Idea:** Move irregularity to the cached read side.
- **What it does:** Invert + gather.
- **Advantages:** Faster when the permutation is reused.
- **Disadvantages:** Needs one-to-one dst + inverse storage.
- **Use when:** Repeated permutations.

### 4. ILP x4 scatter

- **Definition:** int4 dst/values, 4 stores.
- **Idea:** Vectorize the regular side.
- **What it does:** 4 per thread.
- **Advantages:** Cheap win.
- **Disadvantages:** n % 4.
- **Use when:** Default simple scatter.

### 5. Block-local sort by destination

- **Definition:** cub::BlockRadixSort SortBlockedToStriped on (dst, value), then store.
- **Idea:** Radix-sort scatter trick: sorted stores form contiguous runs.
- **What it does:** 1,024 pairs per block.
- **Advantages:** Coalesced writes for window/bucket destinations.
- **Disadvantages:** Useless for fully random dsts; sort cost.
- **Use when:** Bucketing, radix sort, window permutations.

### 6. Racy scatter (collisions)

- **Definition:** Duplicate destinations with plain stores.
- **Idea:** Show the race.
- **What it does:** One candidate wins per address.
- **Advantages:** Fastest.
- **Disadvantages:** Winner varies run to run.
- **Use when:** Any winner acceptable.

### 7. Deterministic owner

- **Definition:** atomicMax(owner[d], i) then only the owner writes.
- **Idea:** Define the winner explicitly.
- **What it does:** Two passes.
- **Advantages:** Reproducible.
- **Disadvantages:** Extra pass + owner array.
- **Use when:** Reproducible last-writer semantics.

### 8. Locality sweep

- **Definition:** shifted / window / random.
- **Idea:** Locality decides scatter speed too.
- **What it does:** Three tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Understanding a workload.

## Results

_Fill in after running: GPU, best strategy, time, GB/s, and why it won._
