# Layout transforms: transpose, AoS->SoA, head permute

Structured permutations: matrix transpose, AoS to SoA, and [B,S,H,D] -> [B,H,S,D]. Structure allows coalescing BOTH sides.

Program: `gs_layout_transpose_optimized` (file `gs_layout_transpose_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo gs_layout_transpose_optimized.cu -o gs_layout_transpose_optimized
./gs_layout_transpose_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Copy

- **Definition:** Roofline.
- **Idea:** Reference.
- **What it does:** —
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Reference.

### 2. Naive, scatter form

- **Definition:** Coalesced reads, strided writes.
- **Idea:** Baseline.
- **What it does:** out[x][y] = in[y][x].
- **Advantages:** Simple.
- **Disadvantages:** Sector per store.
- **Use when:** Never.

### 3. Naive, gather form

- **Definition:** Coalesced writes, strided reads.
- **Idea:** Reads are cached; writes are not.
- **What it does:** __ldg.
- **Advantages:** Faster than 2.
- **Disadvantages:** Still strided.
- **Use when:** Quick fallback.

### 4. Tiled, no padding

- **Definition:** 32 x 32 smem tile.
- **Idea:** Coalesce both sides.
- **What it does:** Column reads in smem.
- **Advantages:** Coalesced global.
- **Disadvantages:** 32-way bank conflicts.
- **Use when:** Never.

### 5. Tiled, padded

- **Definition:** tile[32][33].
- **Idea:** Shift columns across banks.
- **What it does:** Conflict-free.
- **Advantages:** Near copy speed.
- **Disadvantages:** 3% smem waste.
- **Use when:** Good.

### 6. Tiled, padded, 32 x 8

- **Definition:** 4 elements per thread.
- **Idea:** More work per thread, more tiles per SM.
- **What it does:** Classic transpose.
- **Advantages:** Best.
- **Disadvantages:** —
- **Use when:** Default.

### 7a. AoS->SoA naive

- **Definition:** Thread per record, 3 strided loads.
- **Idea:** Baseline.
- **What it does:** 12-byte stride.
- **Advantages:** Simple.
- **Disadvantages:** Relies on L1 merging.
- **Use when:** 16-byte records (use float4).

### 7b. AoS->SoA staged

- **Definition:** Coalesced flat load into smem, then SoA stores.
- **Idea:** Stage to coalesce both sides.
- **What it does:** Stride-3 smem reads conflict-free.
- **Advantages:** Copy-like speed.
- **Disadvantages:** Block sync.
- **Use when:** Odd record sizes.

### 8a. Permute element-wise

- **Definition:** Index math per element.
- **Idea:** Baseline.
- **What it does:** 4-byte accesses.
- **Advantages:** Generic.
- **Disadvantages:** Slow.
- **Use when:** Never when an inner dim is kept.

### 8b. Permute as row gather

- **Definition:** Warp per D-row, float4.
- **Idea:** Inner D stays contiguous: copy rows.
- **What it does:** 512 B runs both sides.
- **Advantages:** Copy bandwidth.
- **Disadvantages:** —
- **Use when:** Default for head permutes.

## Results

_Fill in after running: GPU, best strategy, time, GB/s, and why it won._
