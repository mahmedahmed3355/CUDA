# Compaction (Filtering)

Keep the elements that pass a predicate and pack them densely: counters vs prefix sums, aggregation of atomics, order/stability, structure in masks, and dynamic work queues.

| Application | Program | What it shows | Best strategy (expected) | GPU | Result |
| --- | --- | --- | --- | --- | --- |
| [`basic-compaction`](basic-compaction) | `cmp_basic_optimized` | atomic, warp/block aggregation, smem staging, ordered 3-phase, CUB look-back, selectivity sweep | 5 (unordered), 7 (ordered) | | |
| [`partition`](partition) | `cmp_partition_optimized` | two atomic counters, one scan for both sides, packed multi-counter scan, CUB partition, payload vs indices | 3 / 5a (stable), 4 / 5b (library) | | |
| [`nonzero-indices`](nonzero-indices) | `cmp_nonzero_optimized` | positions as output, row-wise ordered emission, bit-packed masks with popc/ffs | 5 (bits), 4 (bytes) | | |
| [`unique-dedup`](unique-dedup) | `cmp_unique_optimized` | sort+unique, GPU hash set, bitmap set, sorted output without sorting, stable dedup | 4/5 (small domain), 2 (any domain) | | |
| [`dense-to-sparse`](dense-to-sparse) | `cmp_dense_to_sparse_optimized` | thread/warp/block per row, cuSPARSE DenseToSparse, structured sparsity without scans | 2 (CSR), 5 (2:4) | | |
| [`box-nms`](box-nms) | `cmp_box_nms_optimized` | dependent filtering, IoU bitmasks, warp sweep, Fast-NMS relaxation | 4 (exact), 5 (approximate) | | |
| [`point-cloud-filter`](point-cloud-filter) | `cmp_point_cloud_filter_optimized` | record compaction, smem staging, SoA flags, fused filter + dedup | 3 (unordered), 4 (ordered), 6 (fused) | | |
| [`bfs-frontier`](bfs-frontier) | `cmp_bfs_frontier_optimized` | queue appends with warp/block aggregation, deterministic queues, direction-optimizing BFS | 3/4 (top-down), 6 (small-world) | | |
| [`unpad-varlen`](unpad-varlen) | `cmp_unpad_varlen_optimized` | structured masks, small scans, segmented memcpy, fused padding | 4a (unpad), 5b (pad), 6b (dropping) | | |
| [`active-set-compaction`](active-set-compaction) | `cmp_active_set_optimized` | SIMT divergence vs compaction frequency, ordered vs unordered lists, dynamic fetching | 6 or 3/4 depending on state size | | |

Run one: `./build/bin/<program>` · run all: `bash scripts/run_all.sh cmp_`

## Analysis

_For each application, after measuring: which strategy won, by how much, and why
(atomic throughput, bytes moved vs copy roofline, divergence, Nsight Compute)._
