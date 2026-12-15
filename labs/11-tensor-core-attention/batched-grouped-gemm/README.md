# Batched and grouped GEMM (attention heads, Mixture of Experts)

Many small GEMMs: 64 uniform 256^3 products (per-head attention), and an MoE layer where 16 experts get very different token counts. One launch per GEMM leaves the GPU idle and under-filled.

Program: `tc_batched_grouped_gemm_optimized` (file `tc_batched_grouped_gemm_optimized.cu`), needs sm_70+.

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo tc_batched_grouped_gemm_optimized.cu -o tc_batched_grouped_gemm_optimized -lcublas
./tc_batched_grouped_gemm_optimized
```

Every strategy is validated against a CPU double-precision reference and timed with CUDA events. Strategies that need a newer GPU than the one running are printed as `skipped`. The file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Loop of cublasGemmEx

- **Definition:** One call per GEMM.
- **Idea:** Baseline.
- **What it does:** 64 launches.
- **Advantages:** Any shapes.
- **Disadvantages:** Launch gaps, small grids.
- **Use when:** Few large GEMMs.

### 2. cublasGemmStridedBatchedEx

- **Definition:** One call, fixed strides.
- **Idea:** Batch in one launch.
- **What it does:** Same shape, evenly spaced.
- **Advantages:** Fast and simple.
- **Disadvantages:** Uniform shapes only.
- **Use when:** Default uniform batch.

### 3. cublasGemmBatchedEx

- **Definition:** One call, device pointer arrays.
- **Idea:** Matrices anywhere in memory.
- **What it does:** Pointer arrays copied once.
- **Advantages:** Flexible placement.
- **Disadvantages:** Pointer setup.
- **Use when:** Non-strided buffers.

### 4. MoE: loop per expert

- **Definition:** cublasGemmEx per expert with its token count.
- **Idea:** Naive grouped GEMM.
- **What it does:** E launches.
- **Advantages:** Exact work.
- **Disadvantages:** Small experts leave SMs idle.
- **Use when:** Very few experts.

### 5. MoE: grouped WMMA kernel

- **Definition:** tile_start prefix table; block -> (expert, tile); zero-filled rows beyond M_e; guarded stores via smem.
- **Idea:** One launch over all experts.
- **What it does:** CUTLASS-style grouped GEMM.
- **Advantages:** Every block does real work.
- **Disadvantages:** Partial last tile per expert.
- **Use when:** Default MoE.

### 6. MoE: pad + strided batched

- **Definition:** Scatter tokens to [E][Mmax][K], batched GEMM, gather back.
- **Idea:** Turn grouped into batched.
- **What it does:** 3 kernels.
- **Advantages:** Uses the library.
- **Disadvantages:** Pays for the largest expert everywhere.
- **Use when:** Nearly balanced experts.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
