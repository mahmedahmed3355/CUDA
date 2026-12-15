# GEMM epilogue fusion (bias + GELU + residual + fp16)

Y = act(X W + bias) + residual in fp16. The GEMM is compute-bound; every separate element-wise pass over the 4096 x 4096 output is pure memory traffic.

Program: `tc_gemm_epilogue_fusion_optimized` (file `tc_gemm_epilogue_fusion_optimized.cu`), needs sm_70+.

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo tc_gemm_epilogue_fusion_optimized.cu -o tc_gemm_epilogue_fusion_optimized -lcublas -lcublasLt
./tc_gemm_epilogue_fusion_optimized
```

Every strategy is validated against a CPU double-precision reference and timed with CUDA events. Strategies that need a newer GPU than the one running are printed as `skipped`. The file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. GEMM + 4 kernels

- **Definition:** bias, GELU, residual, cast as separate passes over fp32 C.
- **Idea:** What unfused frameworks do.
- **What it does:** 4 read+write passes.
- **Advantages:** Simple.
- **Disadvantages:** ~4 x 128 MB of extra traffic.
- **Use when:** Never (baseline).

### 2. GEMM + 1 fused kernel

- **Definition:** One element-wise kernel does all four (float4).
- **Idea:** Fuse the chain.
- **What it does:** 1 pass over fp32 C.
- **Advantages:** Easy, big win.
- **Disadvantages:** fp32 C still written and read.
- **Use when:** Any library GEMM.

### 3. fp16 C + fused half kernel

- **Definition:** cuBLAS writes fp16 C; kernel uses 16-byte accesses.
- **Idea:** Halve the intermediate.
- **What it does:** 1 pass, half the bytes.
- **Advantages:** Less traffic.
- **Disadvantages:** C rounded to fp16 before the epilogue.
- **Use when:** fp16 intermediate is fine.

### 4. cuBLASLt BIAS+GELU

- **Definition:** CUBLASLT_EPILOGUE_GELU_BIAS writes fp16; a residual kernel follows.
- **Idea:** Library epilogue.
- **What it does:** Only the residual pass remains.
- **Advantages:** Library speed plus fusion.
- **Disadvantages:** Residual after GELU cannot use beta*C.
- **Use when:** Default with NVIDIA libraries.

### 5. WMMA + fully fused epilogue

- **Definition:** Fragments -> smem -> bias, GELU, residual, fp16, 16-byte stores.
- **Idea:** Zero extra passes.
- **What it does:** Custom GEMM main loop.
- **Advantages:** Output written once.
- **Disadvantages:** Own GEMM slower than cuBLAS.
- **Use when:** Custom epilogues (CUTLASS EVT).

### 6. Same with ReLU

- **Definition:** Swap the activation.
- **Idea:** Activation cost is hidden once fused.
- **What it does:** Template parameter.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Shows activations are free when fused.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
