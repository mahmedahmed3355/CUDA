# Reduction

Many inputs combined into one value (or one per row) with an associative operator.

| Application | Program | What it shows | Best strategy | GPU | Result |
| --- | --- | --- | --- | --- | --- |
| [`sum`](sum) | `sum_reduction_optimized, sum_combined_advanced_strategies` | tree reduction ladder, warp shuffle, single-pass atomics, ILP | | | |
| [`max-min`](max-min) | `max_min_reduction_optimized` | non-additive operators, NaN handling | | | |
| [`argmax`](argmax) | `argmax_reduction_optimized` | reduction over (value, index) pairs | | | |
| [`dot-product`](dot-product) | `dot_product_optimized` | fused multiply + reduce vs cuBLAS | | | |
| [`l2-norm`](l2-norm) | `l2_norm_optimized` | overflow-safe scaling vs cuBLAS | | | |
| [`count-any-all`](count-any-all) | `count_any_all_optimized` | ballot / popc predicates, early exit | | | |
| [`mean-variance`](mean-variance) | `mean_variance_optimized` | Welford merge, numerical stability | | | |
| [`row-col-sum`](row-col-sum) | `row_col_sum_optimized` | row vs column reductions, layouts | | | |
| [`absmax-quant`](absmax-quant) | `absmax_quant_optimized` | per-tensor / per-channel / per-group scales | | | |
| [`softmax`](softmax) | `softmax_optimized` | online softmax, row-size dispatch | | | |
| [`layernorm-rmsnorm`](layernorm-rmsnorm) | `layernorm_rmsnorm_optimized` | fused normalization, vectorized rows | | | |
| [`cross-entropy`](cross-entropy) | `cross_entropy_optimized` | fused log-softmax + loss | | | |

Run one: `./build/bin/<program>` · run all: `bash scripts/run_all.sh optimized`

## Analysis

_For each application, after measuring: which strategy won, by how much, and why
(bandwidth or FLOP/s vs peak, what Nsight Compute showed)._
