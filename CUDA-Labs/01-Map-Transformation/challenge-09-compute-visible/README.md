# Challenge 09 — Compute Becomes Visible

Compare a baseline math-heavy Map with explicit FMA and two-elements-per-thread ILP. The example reports CUDA-event time and max absolute error versus a host reference. Inspect generated SASS and profile instruction count, FP pipeline utilization, registers, occupancy, stalls, and memory throughput with Nsight Compute.

Build: `cmake -S . -B build && cmake --build build -j && ./build/compute_visible`

Do not assume this workload is compute-bound on every GPU. `--use_fast_math` changes numerical behavior and should be treated as a separate accuracy/performance experiment, not an automatic optimization.
