#!/usr/bin/env python3
"""Adds Histogram (06), Gather & Scatter (07), Compaction (08), Sort (09), Merge (10) and Tensor-core GEMM + Attention (11) to README.md and labs/README.md.
Run from the repository root. Safe to run any number of times: rows already present are skipped."""
import re
import sys

ROOT_ROWS = [
    ("labs/06-histogram",
     "| Histogram | 256-bin, RGB, small-bin (ballot/SWAR), float/weighted, token counts, large-bin (cluster DSMEM), "
     "joint histogram + mutual information, per-tile + CLAHE, INT8 calibration (KL), spatial binning (cell lists) "
     "| [`labs/06-histogram`](labs/06-histogram) |"),
    ("labs/07-gather-scatter",
     "| Gather & Scatter | gather, scatter, scatter-reduce (index_add), embedding lookup/bag, embedding backward, "
     "paged KV cache, MoE dispatch/combine, image remap (texture), GNN aggregation (push vs pull), "
     "transpose / AoS-SoA / head permute | [`labs/07-gather-scatter`](labs/07-gather-scatter) |"),
    ("labs/08-compaction",
     "| Compaction | stream compaction, stable 2/3-way partition, nonzero/argwhere, unique/dedup (hash, bitmap), "
     "dense-to-CSR + 2:4 sparsity, box NMS, point-cloud filtering, BFS frontier queues, unpad/pad (varlen), "
     "active-set compaction | [`labs/08-compaction`](labs/08-compaction) |"),
    ("labs/09-sort",
     "| Sort | block sort (networks), LSD radix sort, merge sort (merge path), bitonic sort, key encoding (float/desc/composite), "
     "segmented sort, top-k (radix select), argsort, GROUP BY (sort vs hash), counting sort | [`labs/09-sort`](labs/09-sort) |"),
    ("labs/10-merge",
     "| Merge | merge path, stable key-value merge, set operations, sorted search (Eytzinger, merge-based), k-way merge, "
     "sort-merge join, sparse vector ops, sorted insert/delete (LSM), load-balanced search, co-rank selection | [`labs/10-merge`](labs/10-merge) |"),
    ("labs/11-tensor-core-attention",
     "| Tensor-core GEMM + Attention | WMMA, optimized HGEMM (cp.async), PTX mma.sync + ldmatrix, int8 W8A8 GEMM, batched/grouped MoE GEMM, "
     "epilogue fusion (cuBLASLt), softmax, fused attention, FlashAttention on tensor cores, decode attention (GQA, split-K) | [`labs/11-tensor-core-attention`](labs/11-tensor-core-attention) |"),
]
LABS_ROWS = [
    ("(06-histogram)", "| [`06-histogram`](06-histogram) | Histogram and atomics |"),
    ("(07-gather-scatter)", "| [`07-gather-scatter`](07-gather-scatter) | Gather, scatter and data movement |"),
    ("(08-compaction)", "| [`08-compaction`](08-compaction) | Compaction (filtering) and work queues |"),
    ("(09-sort)", "| [`09-sort`](09-sort) | Sorting and selection |"),
    ("(10-merge)", "| [`10-merge`](10-merge) | Merging, merge path and its applications |"),
    ("(11-tensor-core-attention)", "| [`11-tensor-core-attention`](11-tensor-core-attention) | Tensor cores and attention |"),
]
STATUS = "sources complete for Map, Reduction, Scan, Stencil, SGEMM, Histogram, Gather & Scatter, Compaction, Sort, Merge and Tensor-core GEMM + Attention."


def add_rows(text, row_marker, rows):
    """Append missing rows after the last table row that matches the regex row_marker."""
    added = 0
    for key, row in rows:
        if key in text:
            continue
        lines = text.split("\n")
        idx = max((i for i, l in enumerate(lines) if l.startswith("|") and re.search(row_marker, l)), default=None)
        if idx is None:
            sys.exit(f"could not find a table row containing {row_marker!r}")
        lines.insert(idx + 1, row)
        text = "\n".join(lines)
        added += 1
    return text, added


with open("README.md", encoding="utf-8") as f:
    t = f.read()
t, n1 = add_rows(t, r"\]\(labs/\d\d-", ROOT_ROWS)
t = re.sub(r"sources complete for [^\n]*?\.(?=\s*\n)", STATUS, t, count=1)
with open("README.md", "w", encoding="utf-8") as f:
    f.write(t)

with open("labs/README.md", encoding="utf-8") as f:
    t = f.read()
t, n2 = add_rows(t, r"\]\(\d\d-", LABS_ROWS)
with open("labs/README.md", "w", encoding="utf-8") as f:
    f.write(t)

print(f"README.md: {n1} rows added; labs/README.md: {n2} rows added")
