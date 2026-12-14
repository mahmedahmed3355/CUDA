# Gather & Scatter

Data-dependent reads (gather) and writes (scatter): locality, latency hiding, collisions, determinism, push vs pull, and layout.

| Application | Program | What it shows | Best strategy (expected) | GPU | Result |
| --- | --- | --- | --- | --- | --- |
| [`basic-gather`](basic-gather) | `gs_gather_basic_optimized` | ILP, sorted gather, L2 persistence, locality and element-size sweeps | 4 (ILP x4); 5b when indices are reused | | |
| [`basic-scatter`](basic-scatter) | `gs_scatter_basic_optimized` | scatter/gather duality, block-local sort for coalesced writes, deterministic winners | 3 (reused permutation), 5 (bucketed) | | |
| [`scatter-reduce`](scatter-reduce) | `gs_scatter_reduce_optimized` | atomics, privatization, warp aggregation, sort+reduce-by-key, fixed point, push->pull | 1 (rare collisions), 2/3 (heavy), 6 (reused structure) | | |
| [`embedding-lookup`](embedding-lookup) | `gs_embedding_lookup_optimized` | row gathers with 16-byte vectors, warp-per-row, fusion | 4 (lookup), 5 (fused input layer), 6b (bags) | | |
| [`embedding-backward`](embedding-backward) | `gs_embedding_backward_optimized` | vector atomics (sm_90), sort + segments, balanced chunks, sparse gradients | 4 (Zipf), 3/5 (deterministic) | | |
| [`paged-kv-cache`](paged-kv-cache) | `gs_paged_kv_cache_optimized` | record scatter/gather through an indirection table, cache layout, fusing the gather into the consumer | 2 (write), 5c (decode) | | |
| [`moe-permute`](moe-permute) | `gs_moe_permute_optimized` | counting-sort slots, gather vs scatter vs fan-out, deterministic combine | 2+5 (dispatch), 7 (combine) | | |
| [`image-remap`](image-remap) | `gs_image_remap_optimized` | 2D blocks, texture hardware filtering, shared-memory footprint staging, coordinate maps | 4 (texture), 3/5 (bit-exact) | | |
| [`gnn-aggregation`](gnn-aggregation) | `gs_gnn_aggregation_optimized` | push vs pull, index broadcast via shuffles, edge-balanced chunks, cuSPARSE, node ordering | 3 (regular), 4 (power-law) | | |
| [`layout-transpose`](layout-transpose) | `gs_layout_transpose_optimized` | scatter vs gather form, shared tiles + padding, staging, row gathers | 6 (transpose), 7b, 8b | | |

Run one: `./build/bin/<program>` · run all: `bash scripts/run_all.sh gs_`

## Analysis

_For each application, after measuring: which strategy won, by how much, and why
(effective bandwidth vs copy roofline, sector efficiency, atomic throughput, Nsight Compute)._
