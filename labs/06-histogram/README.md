# Histogram

Many threads update a few shared bins: atomics, contention, privatization, aggregation, and what to do when the bins do not fit on chip.

| Application | Program | What it shows | Best strategy (expected) | GPU | Result |
| --- | --- | --- | --- | --- | --- |
| [`basic-histogram`](basic-histogram) | `histogram_basic_optimized` | privatization, per-warp/replicated copies, warp & run aggregation, uint4, deterministic merge | 12 (uint4 + per-warp + run aggregation) | | |
| [`rgb-histogram`](rgb-histogram) | `histogram_rgb_optimized` | one pass vs three, per-warp copies, uint4 pixels, planar layout, CUB MultiHistogramEven | 6 (one pass, per-warp, uint4) / 8 when planar data is available | | |
| [`small-bin-histogram`](small-bin-histogram) | `histogram_small_bins_optimized` | ballot counting, packed 8-bit SWAR counters, bin-count sweep | 7/8 (ballot + uint4, packed counters) | | |
| [`float-histogram`](float-histogram) | `histogram_float_optimized` | binary search placement (global/shared/constant), float atomics vs 64-bit fixed point determinism | 3 (even), 5 (range), 8 (weighted, deterministic) | | |
| [`token-counts`](token-counts) | `histogram_token_counts_optimized` | partial privatization (multi-pass, hot range), sort+RLE, sparse vs dense outputs | 3/5 (global), 9 (per-row sparse) | | |
| [`large-bin-histogram`](large-bin-histogram) | `histogram_large_bins_optimized` | multi-pass opt-in smem, hot range, sort-based, cluster DSMEM (sm_90+) | 1 (uniform), 4/6 (skewed) | | |
| [`joint-histogram`](joint-histogram) | `histogram_joint_optimized` | reduced bins, 16-bit packed counters, row-range passes, MI on the GPU, correlated vs independent | 3 (registration), 5 on A100/H100 | | |
| [`batched-histogram`](batched-histogram) | `histogram_batched_clahe_optimized` | one owner per histogram (no atomics across blocks), launch overhead, fusion | 4 (histograms), 7 (CLAHE) | | |
| [`calibration-histogram`](calibration-histogram) | `histogram_calibration_optimized` | hot low bins, last-block-done fusion, GPU KL search (block per candidate), threshold quality | 2/4 (histogram), 6 GPU (KL search) | | |
| [`spatial-binning`](spatial-binning) | `histogram_spatial_binning_optimized` | rank capture from atomicAdd, sort-based build, Morton vs linear order, uniform vs clustered | 3 (build), 5+7 when the query dominates | | |

Run one: `./build/bin/<program>` · run all: `bash scripts/run_all.sh histogram`

## Analysis

_For each application, after measuring: which strategy won, by how much, and why
(bandwidth vs peak, atomic throughput, what Nsight Compute showed)._
