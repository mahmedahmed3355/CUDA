# Tensor cores with WMMA: fp16 GEMM basics

C (fp32) = A (fp16) x B (fp16), 4096^3. Tensor cores do a 16 x 16 x 16 matrix product per warp instruction; WMMA (nvcuda::wmma) exposes them as fragments. Moving from CUDA cores to tensor cores raises the compute roof, and feeding them becomes the problem.

Program: `tc_wmma_basics_optimized` (file `tc_wmma_basics_optimized.cu`), needs sm_70+.

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo tc_wmma_basics_optimized.cu -o tc_wmma_basics_optimized -lcublas
./tc_wmma_basics_optimized
```

Every strategy is validated against a CPU double-precision reference and timed with CUDA events. Strategies that need a newer GPU than the one running are printed as `skipped`. The file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Naive (CUDA cores)

- **Definition:** Thread per output, fp16 to fp32 multiply-add over K.
- **Idea:** Baseline.
- **What it does:** Reads A and B from global for every product.
- **Advantages:** Simple.
- **Disadvantages:** Memory-bound, no tensor cores.
- **Use when:** Reference only.

### 2. Shared-memory tiled 32 x 32

- **Definition:** Classic SGEMM tiling on CUDA cores.
- **Idea:** Reuse every loaded element 32 times.
- **What it does:** Tiles of A and B staged in smem.
- **Advantages:** Much less DRAM traffic.
- **Disadvantages:** Still CUDA-core math.
- **Use when:** GPUs without tensor cores.

### 3. WMMA from global

- **Definition:** One warp per 16 x 16 output; load_matrix_sync from global.
- **Idea:** First use of tensor cores.
- **What it does:** Fragments, mma_sync, store_matrix_sync.
- **Advantages:** Tensor-core math with very little code.
- **Disadvantages:** No reuse between warps, so it is load-bound.
- **Use when:** Learning the API.

### 4. WMMA block-tiled

- **Definition:** 4 warps compute 64 x 64, tiles staged in padded smem, 2 x 2 fragments per warp.
- **Idea:** Reuse plus padding.
- **What it does:** Vector (uint4) tile loads, 32-byte aligned fragments.
- **Advantages:** Big step towards cuBLAS.
- **Disadvantages:** No double buffering, small tiles.
- **Use when:** A first custom tensor-core GEMM.

### 5. cuBLAS GemmEx (tensor op)

- **Definition:** Library with fp16 in, fp32 compute.
- **Idea:** The target.
- **What it does:** Row-major trick C^T = B^T A^T.
- **Advantages:** Near peak.
- **Disadvantages:** Black box.
- **Use when:** Production.

### 6. cuBLAS SGEMM fp32

- **Definition:** The same product on CUDA cores.
- **Idea:** Shows the tensor-core gain.
- **What it does:** fp32 copies.
- **Advantages:** fp32 accuracy.
- **Disadvantages:** Several times slower.
- **Use when:** When fp32 inputs are required.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
