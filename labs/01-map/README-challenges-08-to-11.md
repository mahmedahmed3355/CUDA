# Map Transformation — Challenges 08–11

| # | Challenge | Main concern | Included experiments |
|---|---|---|---|
| 08 | Data Layout | Memory access patterns | AoS, SoA, AoSoA |
| 09 | Compute Becomes Visible | Arithmetic/instruction cost | Baseline, explicit FMA, ILP-2 |
| 10 | Numerical Exactness | Floating-point correctness | Separate multiply/add vs FMA, tolerance report |
| 11 | Narrow Output | Output storage and traffic | FP32, FP16, BF16, symmetric INT8 |

Each challenge is an independent CMake project with its own README, CUDA source, and build file. Build from inside the selected challenge directory:

```bash
cmake -S . -B build
cmake --build build -j
./build/<target-name>
```

Performance is GPU-, compiler-, and input-dependent. No speedup claims are assumed. Run correctness checks first, then profile with Nsight Compute. Report kernel-only timings separately from preprocessing, conversion, host-device transfer, and downstream consumer costs.
