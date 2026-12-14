# Basic gather: out[i] = src[idx[i]]

Every output reads from a data-dependent address (index_select, LUTs, x[col] in SpMV). DRAM moves 32-byte sectors: a random 4-byte gather uses 1/8 of each. Speed is decided by index LOCALITY; kernels can only hide latency, reorder work, or keep the source on chip.

Program: `gs_gather_basic_optimized` (file `gs_gather_basic_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo gs_gather_basic_optimized.cu -o gs_gather_basic_optimized
./gs_gather_basic_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Contiguous copy

- **Definition:** out[i] = src[i].
- **Idea:** Roofline: what a perfect gather would cost.
- **What it does:** Coalesced read + write.
- **Advantages:** Reference.
- **Disadvantages:** Not a gather.
- **Use when:** Always measure it first.

### 2. Naive gather

- **Definition:** Thread i loads idx[i], then src[idx[i]].
- **Idea:** Parallel over outputs: contiguous writes, no races.
- **What it does:** One dependent irregular load per thread.
- **Advantages:** Simple, race-free.
- **Disadvantages:** Latency-bound; 2 round trips.
- **Use when:** Baseline.

### 3. Read-only path (__ldg)

- **Definition:** Irregular load through the non-coherent read-only cache.
- **Idea:** Let L1/texture cache keep lines that neighbours reuse.
- **What it does:** const __restrict__ + __ldg.
- **Advantages:** Free.
- **Disadvantages:** No gain without reuse.
- **Use when:** Always.

### 4. ILP x4

- **Definition:** int4 index load, 4 independent gathers, float4 store.
- **Idea:** Little's law: more loads in flight hide DRAM latency.
- **What it does:** 4 elements per thread.
- **Advantages:** Fewer instructions, more memory parallelism.
- **Disadvantages:** n % 4, more registers.
- **Use when:** Default scalar gather.

### 5. Sorted gather

- **Definition:** Sort (idx, pos) once; read src in address order, write out[pos].
- **Idea:** Trade an irregular read (stalls) for an irregular write (fire-and-forget).
- **What it does:** CUB SortPairs + gather kernel.
- **Advantages:** Much faster when the index set is reused.
- **Disadvantages:** Sort costs more than one gather.
- **Use when:** Fixed index sets (SpMV structure, fixed permutations).

### 6. L2 persisting window

- **Definition:** cudaAccessPolicyWindow marks the source table as persisting in L2.
- **Idea:** Keep a hot table resident while other traffic streams.
- **What it does:** Stream attribute on Ampere+.
- **Advantages:** Fewer DRAM accesses for small hot tables.
- **Disadvantages:** Ampere+ only; L2 set-aside is limited.
- **Use when:** Small table, many lookups.

### 7. Locality sweep

- **Definition:** sequential / strided / window-random / random indices.
- **Idea:** Show that locality, not code, sets speed.
- **What it does:** Same kernels on 4 index sets.
- **Advantages:** Clear evidence.
- **Disadvantages:** —
- **Use when:** Understanding a workload.

### 8. Element-size sweep

- **Definition:** 4 B / 8 B / 16 B elements.
- **Idea:** Wider elements use more of each sector.
- **What it does:** Templated gather.
- **Advantages:** Explains why row gathers are fast.
- **Disadvantages:** —
- **Use when:** Choosing data layouts.

## Results

_Fill in after running: GPU, best strategy, time, GB/s, and why it won._
