# CUDA Labs

Practical CUDA implementations organized by parallel algorithm pattern.

## Structure

- `00-cpp-basics/` — C++ prerequisites and retained build artifacts.
- `01-Map-Transformation/` — elementwise transformations and Map applications.
- `02-Reduction/` through `18-Parallel-Merge/` — dedicated folders for the remaining parallel algorithm patterns.
- `.vscode/` — editor build-task configuration.

## Map / Transformation applications

| Application | Folder |
|---|---|
| Vector Add | `01-Map-Transformation/vector-add/` |
| Vector Scale | `01-Map-Transformation/vector-scale/` |
| ReLU | `01-Map-Transformation/relu/` |
| Sigmoid | `01-Map-Transformation/sigmoid/` |
| GELU | `01-Map-Transformation/gelu/` |
| SAXPY | `01-Map-Transformation/saxpy/` |
| INT8 Quantization | `01-Map-Transformation/quantization/` |
| RGB to Grayscale | `01-Map-Transformation/image-transformation/` |

Vector Add variants are separated by implementation strategy: baseline, host/device transfer, pinned/unified/zero-copy/hugepage memory, asynchronous execution, multi-stream execution, optimized kernel, and benchmark source.

## Benchmarking discipline

- Keep a clear baseline for each operation.
- Change one optimization at a time when measuring its effect.
- Record GPU model, CUDA version, compiler flags, input size, warm-up policy, repetitions, and timing method.
- Validate correctness before comparing performance.
- Distinguish measured results from expected/theoretical benefits.

Build artifacts are retained under `00-cpp-basics/build-artifacts/` for now; source files remain the primary lab material.
