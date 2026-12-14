# Sort

Networks (bitonic), digit-based (radix, counting) and comparison-based (merge) sorting, plus the applications built on them: key encoding, segmented sorts, top-k selection, argsort and GROUP BY.

| Application | Program | What it shows | Best strategy (expected) | GPU | Result |
| --- | --- | --- | --- | --- | --- |
| [`block-sort`](block-sort) | `srt_block_sort_optimized` | sorting networks, registers + shuffles + smem stages, CUB block sorts | 3 or 4 | | |
| [`radix-sort`](radix-sort) | `srt_radix_sort_optimized` | 1-bit split, 4/8-bit digits with tile-local sort, onesweep, bit ranges, pairs, DoubleBuffer | 4 (CUB), 3 (hand-written) | | |
| [`merge-sort`](merge-sort) | `srt_merge_sort_optimized` | thread-per-merge vs rank merge vs merge path, CUB merge sort, comparators | 3 (hand-written), 4 (library) | | |
| [`bitonic-sort`](bitonic-sort) | `srt_bitonic_sort_optimized` | stage fusion in smem/registers, fused global stage pairs, padding | 4 | | |
| [`key-encoding`](key-encoding) | `srt_key_encoding_optimized` | float bit trick, ~bits for descending, composite 64-bit keys, narrow keys | 3 / 5b / 6 | | |
| [`segmented-sort`](segmented-sort) | `srt_segmented_sort_optimized` | segment id in the key, two stable sorts, CUB segmented sorts, size binning | 4 (CUB size-aware), 1 (simple) | | |
| [`top-k`](top-k) | `srt_top_k_optimized` | full sort vs tile top-k vs radix select (block per row and device-wide) | 4 (batched), 5b (large array) | | |
| [`argsort`](argsort) | `srt_argsort_optimized` | payload cost, permutation reuse, ranks (inverse permutation) | 3 / 4 | | |
| [`groupby-aggregation`](groupby-aggregation) | `srt_groupby_optimized` | sort-based vs hash-based plans, smem pre-aggregation, dense keys | 5 (dense), 4 (few groups), 3 / 2 (many) | | |
| [`counting-sort`](counting-sort) | `srt_counting_sort_optimized` | 1-pass radix, atomic vs warp-aggregated slots, stable tile counting sort, run fill | 1 (pairs), 5 (keys only) | | |

Run one: `./build/bin/<program>` · run all: `bash scripts/run_all.sh srt_`

## Analysis

_For each application, after measuring: which strategy won, by how much, and why
(passes over memory, bytes per pass, Mkeys/s vs copy bandwidth, Nsight Compute)._
