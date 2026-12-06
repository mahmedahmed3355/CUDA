# CUDA — Programming & GPU Performance Engineering

A practical repository for CUDA C++, parallel algorithms, GPU optimization,
correctness testing, benchmarking, and profiling.

## Main areas

- `docs/` — study notes and conceptual documentation.
- `parallel-algorithms/` — applications organized by parallel algorithm pattern.
- `memory-optimization/` — memory access and memory hierarchy techniques.
- `execution-optimization/` — execution, synchronization, streams, fusion, and occupancy.
- `benchmarks/` — benchmark harnesses and measured results.
- `profiling/` — profiling workflows and analysis.
- `resources/` — roadmap, glossary, and references.

## Parallel algorithm workflow

Each pattern gets its own directory. Add applications, implementations, tests,
and benchmarks as the work progresses. Keep baseline and optimized variants
separate so performance comparisons remain meaningful.

## Benchmarking policy

Record the GPU model, CUDA Toolkit/compiler version, compiler flags, input sizes,
measurement method, and correctness validation with every reported result.
Do not label estimated performance as measured performance.
