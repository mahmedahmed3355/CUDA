# Optimized HGEMM: padding and double buffering

Take the WMMA GEMM towards cuBLAS: 128 x 128 x 32 block tiles, 64 x 32 warp tiles (8 fragments per warp), padded shared memory, and overlap of the next tile's loads with the current tile's math (register prefetch, or cp.async on Ampere+).

Program: `tc_hgemm_optimized` (file `tc_hgemm_optimized.cu`), needs sm_70+ (cp.async sm_80+).

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo tc_hgemm_optimized.cu -o tc_hgemm_optimized -lcublas
./tc_hgemm_optimized
```

Every strategy is validated against a CPU double-precision reference and timed with CUDA events. Strategies that need a newer GPU than the one running are printed as `skipped`. The file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Single buffer, no padding

- **Definition:** 128 x 128 tile, load, sync, math, sync.
- **Idea:** Baseline for the big tile.
- **What it does:** Rows are 64 B apart, so fragment loads hit the same banks.
- **Advantages:** Simple.
- **Disadvantages:** Bank conflicts; loads and math serialize.
- **Use when:** Baseline.

### 2. Single buffer, padded

- **Definition:** +8 halves per smem row.
- **Idea:** Spread rows over banks.
- **What it does:** Same loop as 1.
- **Advantages:** Removes conflicts for free.
- **Disadvantages:** Still no overlap.
- **Use when:** Always pad (or swizzle).

### 3. Register-prefetch double buffer

- **Definition:** Issue global loads of tile t+1 into registers before the math on tile t, then store them to the other buffer.
- **Idea:** Hide DRAM latency behind tensor-core work.
- **What it does:** Two smem buffers, one sync per tile.
- **Advantages:** Works on every GPU.
- **Disadvantages:** Uses registers for the staged tile.
- **Use when:** Default before sm_80.

### 4. cp.async double buffer

- **Definition:** Asynchronous global to shared copies (commit_group / wait_group).
- **Idea:** Overlap without staging registers.
- **What it does:** Next tile in flight while computing.
- **Advantages:** Fewer registers, more overlap.
- **Disadvantages:** sm_80+ only (skipped on T4).
- **Use when:** Default on Ampere/Ada/Hopper (3-4 stages).

### 5. cuBLAS GemmEx

- **Definition:** Library.
- **Idea:** Target.
- **What it does:** Multi-stage, swizzled, tuned.
- **Advantages:** Fastest.
- **Disadvantages:** Black box.
- **Use when:** Production.

### 6. Accuracy check

- **Definition:** 4,096 sampled outputs vs a double reference.
- **Idea:** Every strategy validated.
- **What it does:** Relative error < 1e-3.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Always.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
