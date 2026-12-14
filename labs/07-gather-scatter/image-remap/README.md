# Image remap / geometric warp

Each output pixel maps to a source position (rotation + scale) and interpolates bilinearly: a spatially coherent gather.

Program: `gs_image_remap_optimized` (file `gs_image_remap_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo gs_image_remap_optimized.cu -o gs_image_remap_optimized
./gs_image_remap_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Nearest neighbour

- **Definition:** One gather, no interpolation.
- **Idea:** Cheapest gather.
- **What it does:** floor of the source coordinate.
- **Advantages:** Fast, exact.
- **Disadvantages:** Aliasing.
- **Use when:** Label maps.

### 2. Bilinear, 1D blocks

- **Definition:** 4 taps, 256 x 1 blocks.
- **Idea:** Show the wrong block shape.
- **What it does:** A block maps to a long diagonal.
- **Advantages:** —
- **Disadvantages:** Poor cache reuse.
- **Use when:** Never.

### 3. Bilinear, 2D blocks

- **Definition:** Same kernel, 16 x 16 blocks.
- **Idea:** Compact source footprint per block.
- **What it does:** __ldg taps.
- **Advantages:** Cache-friendly, exact.
- **Disadvantages:** 4 loads per pixel.
- **Use when:** Default software path.

### 4. Texture, hardware bilinear

- **Definition:** tex2D with linear filtering + border mode.
- **Idea:** Texture unit gathers 2x2 and interpolates.
- **What it does:** One fetch per pixel.
- **Advantages:** Fewest instructions.
- **Disadvantages:** 8-bit weights (not bit-exact).
- **Use when:** Imaging, augmentation.

### 5. Shared-memory source tile

- **Definition:** Load the tile's source bounding box, interpolate from smem.
- **Idea:** Coalesced loads of the footprint.
- **What it does:** 48 x 48 box per 16 x 16 tile.
- **Advantages:** Bit-exact, cache-independent.
- **Disadvantages:** Only for bounded distortion.
- **Use when:** Exact warps.

### 6. Precomputed maps

- **Definition:** mapx/mapy arrays like cv::remap.
- **Idea:** Any mapping with one kernel.
- **What it does:** +8 B read per pixel.
- **Advantages:** General.
- **Disadvantages:** Map traffic.
- **Use when:** Lens/flow maps.

### 7. Accuracy

- **Definition:** Exact vs texture error.
- **Idea:** Quantify the hardware trade-off.
- **What it does:** Max |err| column.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Choosing texture or software.

## Results

_Fill in after running: GPU, best strategy, time, GB/s, and why it won._
