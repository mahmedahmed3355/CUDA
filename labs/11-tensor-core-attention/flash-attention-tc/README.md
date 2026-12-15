# FlashAttention on tensor cores (WMMA), causal and non-causal

fp16 attention, 32 heads, L = 1,024, d = 64. Q K^T and P V run on tensor cores inside one kernel; warps own 16 query rows so the online-softmax statistics stay warp-local; causal attention skips key tiles above the diagonal.

Program: `tc_flash_attention_tc_optimized` (file `tc_flash_attention_tc_optimized.cu`), needs sm_70+.

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo tc_flash_attention_tc_optimized.cu -o tc_flash_attention_tc_optimized -lcublas
./tc_flash_attention_tc_optimized
```

Every strategy is validated against a CPU double-precision reference and timed with CUDA events. Strategies that need a newer GPU than the one running are printed as `skipped`. The file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Unfused cuBLAS tensor cores

- **Definition:** Batched GemmEx Q K^T to fp32 S, softmax to fp16 P, batched GemmEx P V.
- **Idea:** Library GEMMs on tensor cores.
- **What it does:** S (128 MB) and P (64 MB) in DRAM.
- **Advantages:** Fast GEMMs.
- **Disadvantages:** L^2 traffic.
- **Use when:** Short sequences / debugging.

### 2. FlashAttention WMMA

- **Definition:** Per 32-key tile: S = Q K^T (WMMA), online softmax (2 lanes per row), P as fp16 over S, O rows rescaled in smem, O += P V (WMMA).
- **Idea:** Fused attention on tensor cores.
- **What it does:** Q fragments in registers, 35.8 KB static smem.
- **Advantages:** No S in DRAM.
- **Disadvantages:** O round-trips through smem (opaque WMMA layout).
- **Use when:** Default non-causal (simple version).

### 3. Unfused, causal in softmax

- **Definition:** Full S computed, mask applied in the softmax.
- **Idea:** Baseline causal.
- **What it does:** Same as 1.
- **Advantages:** Simple.
- **Disadvantages:** Computes the masked half anyway.
- **Use when:** Baseline.

### 4. Flash causal, all tiles

- **Definition:** Every key tile computed and masked.
- **Idea:** Shows the cost of not skipping.
- **What it does:** Same work as non-causal.
- **Advantages:** Correct.
- **Disadvantages:** ~2x wasted work.
- **Use when:** Comparison.

### 5. Flash causal + tile skipping

- **Definition:** Key loop stops at the block's last query.
- **Idea:** Never load tiles above the diagonal.
- **What it does:** Rows always see key 0 first, so the max stays finite.
- **Advantages:** ~Half the work.
- **Disadvantages:** Blocks have unequal work.
- **Use when:** Default causal.

### 6. 5 + heaviest blocks first

- **Definition:** Query blocks launched in reverse order (grid y = query block).
- **Idea:** Long blocks start first.
- **What it does:** Shorter tail at the end of the grid.
- **Advantages:** Better balance.
- **Disadvantages:** Gain depends on waves per SM.
- **Use when:** Causal with many blocks.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
