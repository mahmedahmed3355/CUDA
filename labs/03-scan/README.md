# Scan

Prefix sums and the algorithms built on them, from block scans to decoupled look-back.

| Application | Program | What it shows | Best strategy | GPU | Result |
| --- | --- | --- | --- | --- | --- |
| [`prefix-sum`](prefix-sum) | `prefix_sum_optimized` | Hillis-Steele, Blelloch, warp scan, decoupled look-back, CUB | | | |
| [`scan-operators`](scan-operators) | `scan_operators_optimized` | generic operators: max, min, product, argmax, fused | | | |
| [`stream-compaction`](stream-compaction) | `stream_compaction_optimized` | flags + scan + scatter, ballot ranking, stable partition | | | |
| [`variable-length-output`](variable-length-output) | `variable_length_output_optimized` | offsets by scan, merge-path load balancing | | | |
| [`segmented-scan`](segmented-scan) | `segmented_scan_optimized` | segmented operator, layout sweep | | | |
| [`radix-sort`](radix-sort) | `radix_sort_optimized` | LSD radix sort, onesweep, key-value pairs, floats | | | |
| [`csr-construction`](csr-construction) | `csr_construction_optimized` | COO to CSR by count or sort, vs cuSPARSE | | | |
| [`histogram-cdf`](histogram-cdf) | `histogram_cdf_optimized` | histogram equalization, cooperative kernel | | | |
| [`run-length-encoding`](run-length-encoding) | `run_length_encoding_optimized` | pair-operator look-back, encode/decode | | | |
| [`top-p-sampling`](top-p-sampling) | `top_p_sampling_optimized` | sort-free nucleus sampling, radix select | | | |
| [`moe-routing`](moe-routing) | `moe_routing_optimized` | top-k routing, GEMM-aligned dispatch, permute/combine | | | |
| [`selective-scan`](selective-scan) | `selective_scan_mamba_optimized` | linear recurrence scan (Mamba), chunked state passing | | | |

Run one: `./build/bin/<program>` · run all: `bash scripts/run_all.sh optimized`

## Analysis

_For each application, after measuring: which strategy won, by how much, and why
(bandwidth or FLOP/s vs peak, what Nsight Compute showed)._
