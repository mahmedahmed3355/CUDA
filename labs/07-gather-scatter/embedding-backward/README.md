# Embedding backward: row scatter-add

dW[token[t]] += dOut[t]: scatter-add of 4 KB rows. Zipf text makes a few rows extremely hot, most rows untouched.

Program: `gs_embedding_backward_optimized` (file `gs_embedding_backward_optimized.cu`)

```bash
nvcc -O3 -std=c++17 -arch=native -lineinfo gs_embedding_backward_optimized.cu -o gs_embedding_backward_optimized
./gs_embedding_backward_optimized
```

Every strategy is validated against a CPU reference and timed with CUDA events; the file ends with a FINAL COMPARISON TABLE comment.

## Strategies

### 1. Atomic rows, scalar

- **Definition:** Warp per token, 4 float atomics per float4.
- **Idea:** Simplest.
- **What it does:** Dense dW cleared first.
- **Advantages:** One pass.
- **Disadvantages:** Hot rows serialize; non-deterministic.
- **Use when:** Uniform tokens.

### 2. Atomic rows, float4 atomics

- **Definition:** atomicAdd(float4*) on sm_90 (scalar fallback otherwise).
- **Idea:** 4x fewer atomic instructions.
- **What it does:** Guarded by __CUDA_ARCH__.
- **Advantages:** Cheaper atomics on Hopper.
- **Disadvantages:** Needs CUDA 12.x + sm_90 for the native path.
- **Use when:** Hopper.

### 3. Sort + warp per segment

- **Definition:** Sort tokens, RLE, scan; warp sums each token's rows.
- **Idea:** No atomics, fixed order.
- **What it does:** One plain store per row.
- **Advantages:** Deterministic.
- **Disadvantages:** Hot token = one long serial warp.
- **Use when:** Reproducible training.

### 4. Sort + 32-row chunks

- **Definition:** Warp per 32 sorted rows, flush at token boundaries.
- **Idea:** Equal work per warp.
- **What it does:** Vector atomics per flush.
- **Advantages:** Balanced, few atomics.
- **Disadvantages:** Non-deterministic.
- **Use when:** Default for Zipf text.

### 5. Sparse output

- **Definition:** Like 3 but writes only the touched rows + ids.
- **Idea:** Skip the V x D clear.
- **What it does:** Compact [U x D].
- **Advantages:** Less traffic, deterministic.
- **Disadvantages:** Consumer must accept sparse grads.
- **Use when:** Sparse optimizers.

### 6. Token sweep + determinism

- **Definition:** Uniform vs Zipf, two runs compared.
- **Idea:** Show balance and reproducibility.
- **What it does:** Two tables.
- **Advantages:** —
- **Disadvantages:** —
- **Use when:** Evaluating choices.

## Results

_Fill in after running: GPU, best strategy, time, GB/s, and why it won._
