# Tensor cores with PTX mma.sync and ldmatrix

The instruction under WMMA is PTX mma.sync, whose register layouts are documented: a kernel can build fragments itself, apply element-wise work on registers (epilogues, FlashAttention softmax) and use ldmatrix to load fragments from shared memory. This is how CUTLASS and FlashAttention are written.

Program: `tc_mma_ptx_optimized` (file `tc_mma_ptx_optimized.cu`), needs sm_75+ (m16n8k16 sm_80+).

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo tc_mma_ptx_optimized.cu -o tc_mma_ptx_optimized -lcublas
./tc_mma_ptx_optimized
```

Every strategy is validated against a CPU double-precision reference and timed with CUDA events. Strategies that need a newer GPU than the one running are printed as `skipped`. The file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. WMMA, same tiling

- **Definition:** 64 x 64 block, 4 warps of 32 x 32.
- **Idea:** API reference point.
- **What it does:** Opaque fragments.
- **Advantages:** Portable and simple.
- **Disadvantages:** No access to the element layout.
- **Use when:** Simple kernels.

### 2. mma.sync m16n8k8, scalar loads

- **Definition:** Inline PTX; a0/a1 from rows g and g+8, b0 from two scalar loads (g = lane/4, t = lane%4).
- **Idea:** Learn the fragment layout.
- **What it does:** 4 smem loads per mma.
- **Advantages:** Full control of registers.
- **Disadvantages:** Bank conflicts on B, many load instructions.
- **Use when:** Learning.

### 3. mma k8 + ldmatrix

- **Definition:** ldmatrix.x2 for A, ldmatrix.x1.trans for the row-major B tile.
- **Idea:** One instruction loads a whole fragment.
- **What it does:** Lanes give the row addresses.
- **Advantages:** Far fewer load instructions.
- **Disadvantages:** Still k8: two mmas per 16 k.
- **Use when:** Turing (sm_75).

### 4. mma k16 + ldmatrix.x4

- **Definition:** ldmatrix.x4 (lane l -> row l%16, column block l/16) and .x2.trans for B; one mma covers k = 16.
- **Idea:** Ampere's native shape.
- **What it does:** Half the mma count of k8.
- **Advantages:** Fastest hand-written path.
- **Disadvantages:** sm_80+ only.
- **Use when:** Default for custom kernels before wgmma.

### 5. cuBLAS GemmEx

- **Definition:** Library.
- **Idea:** Target.
- **What it does:** —
- **Advantages:** Fastest.
- **Disadvantages:** —
- **Use when:** Production.

### 6. Correctness of each path

- **Definition:** Sampled outputs vs double.
- **Idea:** Fragment layouts are easy to get wrong.
- **What it does:** Rel. error < 1e-3.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Always when writing PTX.

## Results

_Fill in after running: GPU, best strategy, time, throughput, and why it won._
