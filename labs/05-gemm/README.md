# GEMM

Matrix multiplication from a naive kernel to warptiling with double buffering, compared with cuBLAS.

| Application | Program | What it shows | Best strategy | GPU | Result |
| --- | --- | --- | --- | --- | --- |
| [`sgemm`](sgemm) | `sgemm_optimized` | coalescing, shared and register tiling, float4, warptiling, cuBLAS FP32/TF32 | | | |

Run one: `./build/bin/<program>` · run all: `bash scripts/run_all.sh optimized`

## Analysis

_For each application, after measuring: which strategy won, by how much, and why
(bandwidth or FLOP/s vs peak, what Nsight Compute showed)._
