# Merge

Merging sorted sequences and everything built on the merge-path idea: balanced partitions of the output, set operations, sorted search, k-way merges, joins, sparse vector operations, incremental updates, load-balanced search and co-rank selection.

| Application | Program | What it shows | Best strategy (expected) | GPU | Result |
| --- | --- | --- | --- | --- | --- |
| [`merge-basic`](merge-basic) | `mrg_merge_basic_optimized` | sequential, rank merge, merge path (8 / 16 per thread), thrust, input sweep | 3 / 4 | | |
| [`merge-pairs`](merge-pairs) | `mrg_merge_pairs_optimized` | payload staging, record moves, merge-then-gather, thrust::merge_by_key, stability check | 1 (small), 3 (wide) | | |
| [`set-operations`](set-operations) | `mrg_set_operations_optimized` | search + flags, merge-path set ops (count + write), thrust, small-in-large search, bitmap | 2 (balanced), 4 (unbalanced), 5 (dense) | | |
| [`sorted-search`](sorted-search) | `mrg_sorted_search_optimized` | random vs sorted queries, smem splitters, Eytzinger layout, merge-based search, thrust | 3 / 4 (few queries), 5 (many) | | |
| [`k-way-merge`](k-way-merge) | `mrg_k_way_merge_optimized` | sort vs merge tree, launch per pair vs per round, thrust per pair, multi-way selection | 3 (small K), 1 (large K) | | |
| [`merge-join`](merge-join) | `mrg_merge_join_optimized` | binary-search vs merge-based bounds, per-row vs load-balanced expansion, hash join | 2 / 3 (skew), 4 (unsorted R) | | |
| [`sparse-vector-ops`](sparse-vector-ops) | `mrg_sparse_vector_ops_optimized` | thread vs warp per pair, binary search vs in-warp merge path, two-pass union | 1 (short), 3 / 5 (long) | | |
| [`sorted-insert`](sorted-insert) | `mrg_sorted_insert_optimized` | re-sort vs merge, batch-size sweep, LSM amortization, batch delete | 2 (insert), 3b (streams), 4 (delete) | | |
| [`load-balanced-search`](load-balanced-search) | `mrg_load_balanced_search_optimized` | thread/warp per row, binary search per item, merge-path LBS, cuSPARSE csr2coo | 4 | | |
| [`corank-selection`](corank-selection) | `mrg_corank_selection_optimized` | merge + gather vs co-rank vs value bisection, batched small pairs | 2 / 5 | | |

Run one: `./build/bin/<program>` · run all: `bash scripts/run_all.sh mrg_`

## Analysis

_For each application, after measuring: which strategy won, by how much, and why
(bytes moved vs copy roofline, searches per element, balance, Nsight Compute)._
