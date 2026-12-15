# Tensor-core GEMM + Attention

Tensor cores from the WMMA API down to PTX `mma.sync` / `ldmatrix`, the GEMM variants used in LLM inference
(optimized HGEMM, int8 W8A8, batched / grouped MoE, fused epilogues), and attention built on top of them:
softmax, fused FlashAttention on CUDA cores and on tensor cores, and decode attention with a KV cache, GQA and split-K.

| Application | Program | What it shows | Best strategy (expected) | GPU | Result |
| --- | --- | --- | --- | --- | --- |
| [`wmma-basics`](wmma-basics) | `tc_wmma_basics_optimized` | CUDA-core naive and tiled, WMMA from global, WMMA block-tiled, cuBLAS GemmEx vs SGEMM | 5 (library), 4 (own) | | |
| [`hgemm-optimized`](hgemm-optimized) | `tc_hgemm_optimized` | padding on/off, single vs double buffering, register prefetch vs cp.async, cuBLAS | 4 (sm_80+), 3 (older) | | |
| [`mma-ptx`](mma-ptx) | `tc_mma_ptx_optimized` | WMMA vs mma.sync m16n8k8 (scalar loads, ldmatrix) vs m16n8k16 + ldmatrix.x4, cuBLAS | 4 (sm_80+), 3 (sm_75) | | |
| [`int8-gemm`](int8-gemm) | `tc_int8_gemm_optimized` | naive, __dp4a, int8 WMMA + separate vs fused dequant, cuBLAS int8, exactness and quantization error | 4 (own), 5 (library) | | |
| [`batched-grouped-gemm`](batched-grouped-gemm) | `tc_batched_grouped_gemm_optimized` | loop vs StridedBatched vs Batched (pointers), MoE loop vs grouped kernel vs padding | 2 (uniform), 5 (MoE) | | |
| [`gemm-epilogue-fusion`](gemm-epilogue-fusion) | `tc_gemm_epilogue_fusion_optimized` | 4 kernels vs 1 fused kernel, fp16 C, cuBLASLt GELU_BIAS epilogue, fully fused WMMA epilogue (GELU / ReLU) | 4 (library), 5 (custom) | | |
| [`softmax`](softmax) | `tc_softmax_optimized` | thread vs block vs warp per row, 3-pass vs online vs registers, separate vs fused scale + mask | 4 / 6 | | |
| [`attention-fused`](attention-fused) | `tc_attention_fused_optimized` | naive and cuBLAS unfused, fused global / smem tiles / 4 threads per query / per-tile rescale | 6 (fused), 2 (unfused) | | |
| [`flash-attention-tc`](flash-attention-tc) | `tc_flash_attention_tc_optimized` | unfused cuBLAS vs flash WMMA, causal masking vs tile skipping vs heavy-first scheduling | 2 (non-causal), 6 (causal) | | |
| [`decode-attention`](decode-attention) | `tc_decode_attention_optimized` | unfused, per-head vs GQA blocks, split-K + combine, 16-byte loads, adaptive splits | 5 / 6 | | |

Run one: `./build/bin/<program>` · run all: `bash scripts/run_all.sh tc_`

## Architecture requirements

| Feature | Needs | On a T4 (sm_75) |
| --- | --- | --- |
| WMMA fp16 | sm_70+ | yes |
| `mma.sync` m16n8k8, `ldmatrix` | sm_75+ | yes |
| int8 WMMA / int8 tensor cores | sm_72+ | yes |
| `mma.sync` m16n8k16, `cp.async` | sm_80+ | printed as `skipped` |
| FP8 tensor cores (not used here) | sm_89+ | no |

The programs link cuBLAS (`-lcublas`); `gemm-epilogue-fusion` also uses cuBLASLt (`-lcublasLt`). The CMake target `CUDA::cublas` already pulls in cuBLASLt.

## Analysis

_For each application, after measuring: which strategy won, by how much, and why
(tensor-core utilization vs cuBLAS, bytes moved vs the bandwidth roof, Nsight Compute)._
