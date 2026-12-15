# CUDA Kernel Labs

Hand-optimized CUDA C++ kernels organized by parallel pattern. Each program implements one
application several ways, from a naive baseline to advanced strategies, validates every
strategy against a CPU reference, and prints its time, bandwidth or FLOP/s.

> **Status:** sources complete for Map, Reduction, Scan, Stencil, SGEMM, Histogram, Gather & Scatter, Compaction, Sort, Merge and Tensor-core GEMM + Attention.
> Measured results are being collected; a number appears in this README only after it
> was measured on the GPU named next to it.

## What is inside

| Pattern | Applications | Folder |
| --- | --- | --- |
| Map | vector add (memory and concurrency variants), ReLU, GELU, sigmoid, SAXPY, INT8 quantization, RGB to gray, data-layout challenges | [`labs/01-map`](labs/01-map) |
| Reduction | sum, max/min, argmax, dot, L2 norm, count/any/all, mean/variance, row/column sum, absmax, softmax, LayerNorm/RMSNorm, cross-entropy | [`labs/02-reduction`](labs/02-reduction) |
| Scan | prefix sum, custom operators, compaction, variable-length output, segmented scan, radix sort, CSR construction, histogram CDF, RLE, top-p sampling, MoE routing, selective scan (Mamba) | [`labs/03-scan`](labs/03-scan) |
| Stencil | 1D, 2D convolution, separable convolution, Jacobi heat, 3D 7-point, high-order 3D, FDTD, Game of Life, red-black Gauss-Seidel, causal conv1d | [`labs/04-stencil`](labs/04-stencil) |
| GEMM | SGEMM: naive to warptiling with double buffering, vs cuBLAS | [`labs/05-gemm`](labs/05-gemm) |
| Histogram | 256-bin, RGB, small-bin (ballot/SWAR), float/weighted, token counts, large-bin (cluster DSMEM), joint histogram + mutual information, per-tile + CLAHE, INT8 calibration (KL), spatial binning (cell lists) | [`labs/06-histogram`](labs/06-histogram) |
| Gather & Scatter | gather, scatter, scatter-reduce (index_add), embedding lookup/bag, embedding backward, paged KV cache, MoE dispatch/combine, image remap (texture), GNN aggregation (push vs pull), transpose / AoS-SoA / head permute | [`labs/07-gather-scatter`](labs/07-gather-scatter) |
| Compaction | stream compaction, stable 2/3-way partition, nonzero/argwhere, unique/dedup (hash, bitmap), dense-to-CSR + 2:4 sparsity, box NMS, point-cloud filtering, BFS frontier queues, unpad/pad (varlen), active-set compaction | [`labs/08-compaction`](labs/08-compaction) |
| Sort | block sort (networks), LSD radix sort, merge sort (merge path), bitonic sort, key encoding (float/desc/composite), segmented sort, top-k (radix select), argsort, GROUP BY (sort vs hash), counting sort | [`labs/09-sort`](labs/09-sort) |
| Merge | merge path, stable key-value merge, set operations, sorted search (Eytzinger, merge-based), k-way merge, sort-merge join, sparse vector ops, sorted insert/delete (LSM), load-balanced search, co-rank selection | [`labs/10-merge`](labs/10-merge) |
| Tensor-core GEMM + Attention | WMMA, optimized HGEMM (cp.async), PTX mma.sync + ldmatrix, int8 W8A8 GEMM, batched/grouped MoE GEMM, epilogue fusion (cuBLASLt), softmax, fused attention, FlashAttention on tensor cores, decode attention (GQA, split-K) | [`labs/11-tensor-core-attention`](labs/11-tensor-core-attention) |

Study notes (GPU architecture, memory hierarchy, concurrency, profiling) are in [`docs/`](docs).

## Build and run

Requirements: CUDA Toolkit 12.x, CMake 3.24+, an NVIDIA GPU (compute capability 7.0+).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/bin/stencil3d_7pt_optimized          # run one lab
bash scripts/run_all.sh                       # run all, save results per GPU
bash scripts/run_all.sh stencil               # only programs whose name contains "stencil"
```

### On Google Colab (free GPU)

```bash
!git clone https://github.com/mahmedahmed3355/CUDA.git && cd CUDA && bash scripts/run_all.sh
```

## Results

| Lab | Best strategy | GPU | Time | Achieved | % of peak / of library |
| --- | --- | --- | --- | --- | --- |
| _to be measured_ | | | | | |

Raw outputs, with the GPU, driver and CUDA version, are saved in [`benchmarks/results/`](benchmarks/results).

## Benchmarking policy

- Every result records the GPU model, CUDA toolkit, driver, compiler flags, input size and timing method.
- Correctness is checked against a CPU reference before any time is reported.
- One optimization is changed at a time when measuring its effect.
- Estimated or theoretical performance is never labeled as measured.

## How this repository was built

The reference implementations were developed with the help of an AI assistant and then
built, run, profiled and analyzed by me; the analysis and measured numbers in each lab's
README are my own.

## License

See [`LICENSE`](LICENSE).
