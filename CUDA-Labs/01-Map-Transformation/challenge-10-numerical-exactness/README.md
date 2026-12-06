# Challenge 10 — Numerical Exactness

Validate floating-point changes instead of requiring bitwise equality. This project compares separate multiply/add with explicit FMA against a host double-precision reference.

Build: `cmake -S . -B build && cmake --build build -j && ./build/numerical_exactness`

Per element, use `abs(actual-reference) <= atol + rtol*abs(reference)`. The executable reports maximum absolute/relative error and failed elements. Tolerances must come from the application contract. FMA can be closer to the exact expression while differing from a separately rounded FP32 reference.
