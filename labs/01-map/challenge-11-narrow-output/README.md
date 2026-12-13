# Challenge 11 — Narrow Output

Keep the transform arithmetic in FP32 and store the result as FP32, FP16, BF16, or symmetric INT8. This isolates output-width and conversion effects.

Build: `cmake -S . -B build && cmake --build build -j && ./build/narrow_output`

INT8 uses a demonstration scale based on this generated test input and clamps to [-127,127]. It is not a production calibration policy. Report output bytes and numerical error, and include conversion/downstream costs in end-to-end comparisons. BF16 support depends on CUDA toolkit and target architecture.
