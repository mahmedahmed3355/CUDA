# Challenge 08 — Data Layout

Compare AoS, SoA, and AoSoA for a point-wise squared-norm Map. AoS stores x/y/z per record; SoA stores each field contiguously; AoSoA groups fields into tiles. AoS can be appropriate when each thread consumes every field. Measure conversion cost separately.

Build: `cmake -S . -B build && cmake --build build -j && ./build/data_layout`

Report CUDA-event kernel time, approximate bandwidth, correctness, and end-to-end time when converting layouts.