# Labs

One folder per parallel pattern; inside, one folder per application. Every `*_optimized.cu`
file follows the same layout:

1. A header that states the problem, the data sizes and the strategy list (Basic, Advanced, Combined).
2. One kernel per strategy, each with a comment block: definition, idea, what it does,
   advantages, disadvantages.
3. A CPU reference, a correctness check for every strategy, and a timing table.
4. A FINAL COMPARISON TABLE comment at the end of the file.

Build everything from the repository root (`cmake -S . -B build && cmake --build build -j`);
binaries land in `build/bin/`, named after the source file.

| Folder | Pattern |
| --- | --- |
| [`00-cpp-basics`](00-cpp-basics) | C++ prerequisites |
| [`01-map`](01-map) | Map / transformation |
| [`02-reduction`](02-reduction) | Reduction |
| [`03-scan`](03-scan) | Scan (prefix sum) and its applications |
| [`04-stencil`](04-stencil) | Stencil and convolution |
| [`05-gemm`](05-gemm) | Matrix multiplication |
| [`06-histogram`](06-histogram) | Histogram and atomics |
| [`07-gather-scatter`](07-gather-scatter) | Gather, scatter and data movement |
| [`08-compaction`](08-compaction) | Compaction (filtering) and work queues |
| [`09-sort`](09-sort) | Sorting and selection |
| [`10-merge`](10-merge) | Merging, merge path and its applications |
| [`11-tensor-core-attention`](11-tensor-core-attention) | Tensor cores and attention |
