# Stencil

Each output reads a fixed neighborhood: halos, tiling, register windows and temporal blocking.

| Application | Program | What it shows | Best strategy | GPU | Result |
| --- | --- | --- | --- | --- | --- |
| [`stencil-1d`](stencil-1d) | `stencil_1d_optimized` | halo, coarsening, warp-shuffle halo | | | |
| [`conv2d`](conv2d) | `conv2d_optimized` | constant memory, coarsened 2D tiles, texture border | | | |
| [`separable-conv`](separable-conv) | `separable_conv_optimized` | separable filters, fused two-pass, FP16 | | | |
| [`jacobi2d-heat`](jacobi2d-heat) | `jacobi2d_heat_optimized` | temporal blocking, persistent kernel | | | |
| [`stencil3d-7pt`](stencil3d-7pt) | `stencil3d_7pt_optimized` | 2.5D blocking, register tiling (PMPP ch. 8) | | | |
| [`stencil3d-high-order`](stencil3d-high-order) | `stencil3d_high_order_optimized` | 25-point stencil, register queue | | | |
| [`fdtd2d-wave`](fdtd2d-wave) | `fdtd2d_wave_optimized` | multi-field stencil, SoA vs AoS, fusion | | | |
| [`game-of-life`](game-of-life) | `game_of_life_optimized` | bit-packing, bit-sliced adders | | | |
| [`red-black-gauss-seidel`](red-black-gauss-seidel) | `red_black_gauss_seidel_optimized` | coloring, split layout, SOR | | | |
| [`causal-conv1d`](causal-conv1d) | `causal_conv1d_optimized` | Mamba conv, fused SiLU, decode state | | | |

Run one: `./build/bin/<program>` · run all: `bash scripts/run_all.sh optimized`

## Analysis

_For each application, after measuring: which strategy won, by how much, and why
(bandwidth or FLOP/s vs peak, what Nsight Compute showed)._
