# INT8 quantized GEMM (W8A8)

Activations quantized per token, weights per output channel: Y = sa[m] sw[n] sum_k qA qW. The sum is an exact int32 GEMM; a dequant epilogue applies the scales. Weights are stored [N][K] (TN layout) like a linear layer.

Program: `tc_int8_gemm_optimized` (file `tc_int8_gemm_optimized.cu`), needs sm_61+ (int8 tensor cores sm_72+).

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo tc_int8_gemm_optimized.cu -o tc_int8_gemm_optimized -lcublas
./tc_int8_gemm_optimized
```

Every strategy is validated against a CPU double-precision reference and timed with CUDA events. Strategies that need a newer GPU than the one running are printed as `skipped`. The file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Naive

- **Definition:** Thread per output, byte loads.
- **Idea:** Reference.
- **What it does:** int32 multiply-add.
- **Advantages:** Obviously correct.
- **Disadvantages:** 1 MAC per instruction, no reuse.
- **Use when:** Reference only.

### 2. __dp4a tiled

- **Definition:** 4 int8 products per instruction, 64 x 64 tile, 4 x 4 outputs per thread, strided ownership to avoid bank conflicts.
- **Idea:** Packed int8 on CUDA cores.
- **What it does:** Shared-memory tiles of int32 words.
- **Advantages:** 4x MACs per instruction, sm_61+.
- **Disadvantages:** Far below int8 tensor cores.
- **Use when:** Pascal-class GPUs.

### 3. int8 WMMA + separate dequant

- **Definition:** signed char fragments (A row_major, W col_major = W[n][k]), int accumulators; smem laid out in 16-byte k-chunks so every fragment is 32-byte aligned.
- **Idea:** Tensor cores at 2x fp16 rate.
- **What it does:** int32 C, then a dequant kernel.
- **Advantages:** Fast GEMM.
- **Disadvantages:** Extra int32 round trip (8 B per output).
- **Use when:** When int32 output is needed.

### 4. int8 WMMA + fused dequant

- **Definition:** Accumulators -> per-warp smem -> y = acc * sa[m] * sw[n], coalesced float stores.
- **Idea:** Never write int32 C.
- **What it does:** Epilogue inside the GEMM.
- **Advantages:** Saves a full pass.
- **Disadvantages:** More smem.
- **Use when:** Default custom W8A8 kernel.

### 5. cuBLAS GemmEx int8 TN

- **Definition:** CUBLAS_COMPUTE_32I, OP_T on the weights.
- **Idea:** Library int8 path.
- **What it does:** Probe first: skipped if unsupported.
- **Advantages:** Tuned.
- **Disadvantages:** Separate dequant (cuBLASLt can fuse scales).
- **Use when:** Production.

### 6. Exactness + quantization error

- **Definition:** int32 results compared exactly; float result vs the fp32 GEMM.
- **Idea:** Separate kernel bugs from rounding.
- **What it does:** Reports max error / rms.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Always for quantized kernels.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
