# Atomics, Reductions & Warp Shuffle — Study Notes

Nov 16, 2026 · @mohamed

Based on NVIDIA's CUDA Training Series, session 5 (Bob Crovella, 2020).

## The big picture

The whole lecture answers one question: **how do many threads combine their values into one result (a sum) correctly and fast?** Each step below fixes the problem the previous step created.

1. **Naive**: every thread does `*c += a[i]`. Wrong answer: a race condition loses updates.
2. **Atomics**: `atomicAdd(&c, a[i])`. Correct, but every thread hits the same address, so the hardware serializes them. Slow.
3. **Classical tree reduction in shared memory**: threads of a block add pairs in log₂(N) steps. Fast, but only works *inside one block*, because blocks cannot synchronize with each other.
4. **Global synchronization problem**: to combine the per-block results you need a sync across all blocks. Fix: launch a **second kernel** (a kernel boundary is a global sync).
5. **Grid-stride loop**: lets a fixed-size grid process an array of any size, and lets each thread pre-add many elements before the tree starts.
6. **Atomics at the end**: replace the second kernel with **one `atomicAdd` per block**. Contention is now tiny (one atomic per block, not per element).
7. **Warp shuffle**: replace most of the shared-memory tree with register-to-register exchanges inside each warp. Fewer instructions, less shared memory, fewer `__syncthreads()`.

The final kernel (Version C) combines 5 + 6 + 7: grid-stride loading → warp-shuffle reduction → a small shared-memory hand-off between warps → one warp-shuffle reduction → one `atomicAdd` per block.

## Glossary

| Term | Meaning |
| --- | --- |
| Transformation | An operation where each output depends on its own input(s): `c[i] = a[i] + 10`. N inputs → N outputs. |
| Reduction | An operation that combines many inputs into one (or few) outputs with an associative operator: sum, max, min, product, count. N inputs → 1 output. |
| Thread strategy | The decision of what each thread is responsible for: one thread per output, one per input, or several per thread. |
| Race condition | Two or more threads read-modify-write the same memory location without coordination, so the final value depends on timing and updates get lost. |
| Read-Modify-Write (RMW) | The three steps `load → compute → store`. Without protection another thread can interleave between them. |
| Atomic operation | An RMW done as one indivisible operation: no other thread can see or change the location in the middle. |
| Contention | Many threads hitting the same address at once. Atomics on the same address are serialized, so throughput drops. |
| SASS | The real machine instructions the GPU executes (what `LD`, `ADD`, `ST`, `RED` on the slides are). |
| RED / ATOM | SASS atomic instructions. `RED` = reduction, used when the returned old value is not needed (fire-and-forget). `ATOM` = returns the old value. |
| L2 cache | The GPU-wide cache shared by all SMs. Global atomics are executed by special units there. |
| Tree-based reduction | Combine pairs, then pairs of results, and so on: log₂(N) steps instead of N. |
| Stride | The distance between the two elements a thread adds in one step (8, 4, 2, 1 in the slide example). |
| Sequential addressing | Active threads are `0..s-1` and they read `sdata[tid]` and `sdata[tid+s]`: contiguous threads, contiguous addresses. |
| Shared memory bank conflict | Shared memory is split into 32 banks. When threads of a warp access different addresses in the same bank, the accesses are serialized. |
| `__syncthreads()` | Barrier for all threads of one block. Nobody passes until everyone arrives, and shared memory writes before it are visible after it. |
| Global synchronization | A barrier across all blocks of a grid. Does not exist in a normal kernel launch. |
| Kernel decomposition | Splitting work into several kernel launches so the launch boundary acts as a global sync. |
| Threadblock draining / threadFenceReduction | The last block to finish (detected with `__threadfence()` + an atomic counter) does the final combination. |
| Cooperative groups / cooperative launch | API that allows `grid.sync()`, a real grid-wide barrier, when the kernel is launched with `cudaLaunchCooperativeKernel`. |
| Grid-stride loop | A loop where each thread processes `idx, idx + gridSize, idx + 2·gridSize, …`, so any N works with any grid size. |
| Coalesced access | The 32 threads of a warp access consecutive addresses, so the hardware serves them with the fewest memory transactions. |
| Warp | 32 threads that execute together on an SM. |
| Lane | A thread's index inside its warp, 0–31 (`threadIdx.x % 32`). |
| Warp shuffle | Instructions that let threads in a warp read each other's registers directly, without shared memory. |
| Mask | 32-bit value (one bit per lane) naming the threads that take part in a `*_sync` warp operation. `0xFFFFFFFF` = all 32 lanes. |
| Intra-warp communication | Data exchange between threads of the same warp. |
| Prefix sum (scan) | Output `i` = sum of inputs `0..i`. |
| Atomic aggregation | Combine the atomic updates of a warp into one atomic done by one leader thread. |

## Transformation vs reduction

The first design question for any kernel is the **thread strategy**, and it depends on the shape of the operation.

The motivating CPU example is a plain sum:

```cpp
const int size = 100000;
float a[size] = {…};
float sum = 0;
for (int i = 0; i < size; i++) sum += a[i];
```

|  | Transformation | Reduction |
| --- | --- | --- |
| Example | `c[i] = a[i] + 10` | `*c = Σ a[i]` |
| Input → output | N → N | N → 1 |
| Dependency between threads | None: each output is independent | Every input contributes to the same output |
| Natural thread strategy | One thread per output point | Not obvious: that is the whole problem of this lecture |
| Parallelism | Trivial ("embarrassingly parallel") | Needs coordination between threads |

Vector add from our earlier exercise is a transformation. A sum is a reduction, and the CPU loop above has a **loop-carried dependency**: iteration `i` needs the `sum` from iteration `i-1`. Parallelizing it requires either protecting the shared `sum` (atomics) or restructuring the computation (tree).

## Problem 1: the race condition

The first idea is one thread per input point, each adding its element into the result: `*c += a[i];`. **This produces a wrong answer.** One line of C becomes four machine instructions:

```
LD  R2, a[i]      // thread-independent: each thread loads its own element
LD  R1, c         // READ   the current sum
ADD R3, R1, R2    // MODIFY in a register
ST  c, R3         // WRITE  the new sum back
```

The CUDA programming model **does not guarantee any order** between threads. So two threads can interleave like this:

| Time | Thread 0 (a\[0\] = 5) | Thread 1 (a\[1\] = 3) | c in memory |
| --- | --- | --- | --- |
| t1 | LD R1, c → R1 = 0 |  | 0 |
| t2 |  | LD R1, c → R1 = 0 | 0 |
| t3 | ADD → R3 = 5 | ADD → R3 = 3 | 0 |
| t4 | ST c ← 5 |  | 5 |
| t5 |  | ST c ← 3 | **3** (should be 8) |

Thread 0's update is **lost**: thread 1 read the old value before thread 0 wrote. With 100,000 threads this happens constantly, and the result changes from run to run. Note that it is not a crash and not an error code: the program runs and silently gives garbage. That is what makes races dangerous.

## Solution 1: atomics

An atomic turns the read-modify-write into **one indivisible operation**:

```cpp
atomicAdd(&c, a[i]);
```

The LD / ADD / ST sequence becomes a single SASS instruction, `RED.E.ADD.F32.FTZ.RN [c], R2;`. Reading it: `RED` = reduction atomic (the old value is not returned to the thread), `E` = 64-bit address, `ADD.F32` = float add, `FTZ` = flush denormals to zero, `RN` = round to nearest. If your code uses the return value, the compiler emits `ATOM` instead.

**Where it runs:** global-memory atomics are executed by special hardware **in the L2 cache**, not in the SM. The SM sends the request, and the L2 unit does the read-add-write on the cache line. Because every SM shares one L2, all threads see one consistent order of updates. (Shared-memory atomics run inside the SM.)

**The cost ("may have performance implications"):** atomics to the **same address** are serialized at the L2: one update completes before the next starts. 100,000 threads adding into one `c` means 100,000 updates in a row. Atomics to **different** addresses run in parallel and are cheap. So the problem is never "atomics are slow", it is **contention**.

### The atomic family

| Function | What it does | Typical use |
| --- | --- | --- |
| `atomicAdd` / `atomicSub` | Add to / subtract from the value | Sums, counters, histograms |
| `atomicMax` / `atomicMin` | Keep the larger / smaller value | Max/min reductions, bounding boxes |
| `atomicInc` / `atomicDec` | Increment / decrement with wrap-around at a limit you pass | Ring-buffer indices |
| `atomicExch` | Swap in a new value, return the old one | Simple locks, flags |
| `atomicCAS` | Compare-and-swap: write the new value only if the current value equals `expected` | Building any custom atomic (e.g. atomic multiply, double max), lock-free structures |
| `atomicAnd` / `atomicOr` / `atomicXor` | Bitwise operations | Bit sets, flags |

They work on several data types (`int`, `unsigned`, `unsigned long long`, `float`, and `double`/`half` for some functions on newer GPUs). Check the programming guide's atomic functions section for which type is supported by which function.

## Atomic tips and tricks

The key fact behind both tricks: **most atomics return the old value** that was in memory just before this thread's update. Since the updates are serialized, every thread gets a **different** old value, so the return value works as a unique ticket.

### Trick 1: determine my place in an order

```cpp
int my_position = atomicAdd(order, 1);
```

If `*order` starts at 0, the threads receive 0, 1, 2, 3, … in whatever order they arrive, with no duplicates and no gaps. Uses: taking the next work item from a queue (dynamic load balancing, the basis of persistent-thread kernels), getting a unique slot in an output array, numbering events.

### Trick 2: reserve space in a buffer

The problem: each thread produces a **variable** amount of output (e.g. a filter keeps 0, 3 or 7 items) and all of it must go into **one packed buffer**, in parallel.

```cpp
int my_dsize = var;                                  // how many items I produced
float local_buffer[my_dsize] = {…};                 // (conceptual: real code needs a fixed max size)
int my_offset = atomicAdd(buffer_idx, my_dsize);     // reserve my_dsize slots, get where they start
// buffer_ptr + my_offset is now mine, for my_dsize elements
memcpy(buffer_ptr + my_offset, local_buffer, my_dsize * sizeof(float));
```

The atomic moves the shared "end of buffer" pointer forward by `my_dsize` and returns where it was, so each thread owns a private, non-overlapping range. This is **stream compaction**. The output order is not deterministic (it depends on which thread reached the atomic first), which is fine when order does not matter. When it does, use a prefix sum (scan) to compute offsets instead.

## Problem 2: atomic throughput → the classical tree reduction

Atomics fix correctness but **do not run at full memory bandwidth** when everyone targets one address. The goals for a better method, from the slides:

- not limited by atomic throughput;
- use all threads as much as possible;
- avoid the bottlenecks naive versions hit (divergence, bank conflicts, too many syncs).

Reduction is one of the most common **data-parallel primitives** (sum, max, norm, softmax denominator, loss, histogram), so it is worth doing well.

### The tree idea

Add neighbours in pairs, then the pair results, and so on. Example from the slides (8 values):

```
 3   1   7   0   4   1   6   3      8 values
   4       7       5       9        4 partial sums
       11              14           2 partial sums
               25                   result
```

N values need **log₂(N) steps** instead of N sequential additions. At each step half the threads go idle, but each step is fully parallel.

### Sequential addressing (the version used in the lecture)

Inside a block, the values live in shared memory `sdata[]`, one per thread:

```cpp
for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s)
        sdata[tid] += sdata[tid + s];
    __syncthreads();   // outside the if: every thread must reach it
}
```

- `s` is the **stride**: it starts at half the block and halves every step.
- Only threads `0..s-1` work. Thread `tid` adds the element `s` positions to its right into its own slot.
- `__syncthreads()` ensures step k has finished writing before step k+1 reads.

**Worked example from the slides** (16 values, so 8 threads at the start):

| Step | Stride | Active threads | sdata after the step (first 8 slots) |
| --- | --- | --- | --- |
| Start | — | — | 10, 1, 8, −1, 0, −2, 3, 5 (and −2, −3, 2, 7, 0, 11, 0, 2) |
| 1 | 8 | 0–7 | 8, −2, 10, 6, 0, 9, 3, 7 |
| 2 | 4 | 0–3 | 8, 7, 13, 13, … |
| 3 | 2 | 0–1 | 21, 20, … |
| 4 | 1 | 0 | **41** |

For example in step 1, thread 0 computes `sdata[0] + sdata[8] = 10 + (−2) = 8`. The answer always ends in `sdata[0]`.

### Why "sequential" addressing? (what the slides imply)

The older version, **interleaved addressing**, used `if (tid % (2*s) == 0) sdata[tid] += sdata[tid + s];` with `s` growing 1, 2, 4, …. It has two problems that sequential addressing fixes:

| Problem | Interleaved addressing | Sequential addressing |
| --- | --- | --- |
| Warp divergence | Active threads are scattered (0, 2, 4… then 0, 4, 8…), so almost every warp has a mix of active and idle lanes | Active threads are contiguous (0..s-1), so whole warps are either fully active or fully idle |
| Bank conflicts | Threads access addresses spaced by 2s, many land in the same bank | Consecutive threads access consecutive words, one per bank: **bank-conflict free** |

The limit of this whole approach: `__syncthreads()` only synchronizes **one block**, so the tree can only reduce what one block holds.

## Problem 3: no global synchronization

A large array needs many blocks. Each block can reduce its own chunk to one number, but then **someone must combine the per-block results**, and that requires knowing that *all* blocks have finished. If we had a barrier across all blocks we could just: sync after each block writes its result, then continue the tree recursively.

**Why there is no such barrier:** blocks are not guaranteed to run at the same time. If the grid has more blocks than fit on the GPU at once, the later blocks only start after earlier ones **exit**. A block waiting at a global barrier would never exit, the later blocks would never start, and the GPU would **deadlock**.

The four ways around it:

| Solution | How it works | Trade-off |
| --- | --- | --- |
| 1. Kernel decomposition | Kernel 1 writes one partial sum per block. Kernel 2 (one block) reduces those partials. The **kernel launch boundary is a global sync**: kernel 2 starts only after every block of kernel 1 finished. | Simple and deterministic. Costs a second launch (a few µs: low, but not zero). |
| 2. Atomics at the end | Each block reduces in shared memory, then thread 0 does **one** `atomicAdd` into the final result. | One kernel. Only one atomic per block, so contention is negligible. Float results can vary slightly between runs. |
| 3. Threadblock draining (`threadFenceReduction` sample) | Each block writes its partial, calls `__threadfence()` so the write is visible GPU-wide, then increments an atomic counter. The block that sees it is the **last** one does the final reduction. | One kernel, deterministic order, a bit more code. |
| 4. Cooperative groups (cooperative launch) | Launch with `cudaLaunchCooperativeKernel` so all blocks are guaranteed to be resident; then `grid.sync()` is a real grid-wide barrier. | Grid size limited to what fits on the GPU at once. |

The lecture develops solution 1 (Version A) and then solution 2 (Version B).

## Grid-stride loops (a detour the lecture needs)

**Problem:** with "one thread per element" the grid size is tied to N. A 1-billion-element array would need 1 billion threads, and the shared-memory tree only reduces `blockDim.x` values per block.

**Solution:** launch a fixed grid and let each thread walk the array in jumps of the **whole grid width**:

```cpp
int idx = threadIdx.x + blockDim.x * blockIdx.x;   // my starting element
while (idx < N) {
    sdata[tid] += gdata[idx];                       // accumulate into my slot
    idx += gridDim.x * blockDim.x;                  // jump by the total number of threads
}
```

Example: 4 blocks × 256 threads = 1024 threads, N = 10,000. Thread 0 adds elements 0, 1024, 2048, …, 9216. Thread 1 adds 1, 1025, …. Every element is visited exactly once.

Why it is good:

- **Any N** works with any grid size.
- **Coalesced:** in each iteration the 32 threads of a warp read 32 consecutive floats, the best possible access pattern.
- **Less tree work:** each thread adds many elements serially in a register-cheap loop before the expensive tree with `__syncthreads()` starts. The tree then only reduces `blockDim.x` values per block.
- **Tuning ("ninja-level"):** you can choose the number of blocks to match the GPU (e.g. a few blocks per SM, from the occupancy API) instead of letting N decide.

## Version A: two-kernel reduction ("putting it all together")

```cpp
__global__ void reduce(float *gdata, float *out) {
    __shared__ float sdata[BLOCK_SIZE];          // (1)
    int tid = threadIdx.x;
    sdata[tid] = 0.0f;                           // (2)
    size_t idx = threadIdx.x + blockDim.x * blockIdx.x;

    while (idx < N) {                            // (3) grid-stride loop to load data
        sdata[tid] += gdata[idx];
        idx += gridDim.x * blockDim.x;
    }

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();                         // (4)
        if (tid < s)                             // (5) parallel sweep reduction
            sdata[tid] += sdata[tid + s];
    }
    if (tid == 0) out[blockIdx.x] = sdata[0];    // (6)
}
```

1. One shared-memory slot per thread. `BLOCK_SIZE` must equal `blockDim.x` and be a **power of two** (the halving loop assumes it).
2. Clear my slot. Threads whose `idx` starts beyond N add nothing, so they must contribute 0.
3. Grid-stride accumulation: each thread sums many elements into its slot. This phase does almost all the memory traffic, fully coalesced.
4. The barrier sits **at the top** of the loop. The first time, it waits for phase 3 to finish in every thread. Each later time, it waits for the previous step's writes. After the last step (s = 1) no barrier is needed because thread 0 only reads `sdata[0]`, which it wrote itself.
5. Sequential addressing tree: log₂(BLOCK\_SIZE) steps (8 steps for 256 threads).
6. One thread writes the block's result to `out[blockIdx.x]`. After the kernel, `out` holds `gridDim.x` partial sums.

**The second kernel:** call the same kernel again with **one block**, using `out` as input:

```cpp
reduce<<<numBlocks, BLOCK_SIZE>>>(d_data, d_partial);  // N elements → numBlocks partials
reduce<<<1, BLOCK_SIZE>>>(d_partial, d_sum);            // numBlocks partials → 1 result
```

The gap between the two launches is the global synchronization. Note that the slide code reads a global constant `N`, so as written the second call would still loop to `N`. Real code passes the length as a parameter (`reduce(float* in, float* out, size_t n)`) so the same kernel works for both calls.

## Version B: removing the second kernel with atomics

The code is identical to Version A except the last line:

```cpp
if (tid == 0) atomicAdd(out, sdata[0]);   // was: out[blockIdx.x] = sdata[0];
```

Instead of storing a per-block partial and launching another kernel, each block adds its partial **directly into the final result** with one atomic.

Why this is now fine, when atomics were the problem in Solution 1:

|  | Naive atomics (Solution 1) | Version B |
| --- | --- | --- |
| Atomics to the same address | N (one per element: 100,000s or millions) | gridDim.x (one per block: tens to a few thousand) |
| Who does most of the adding | The L2 atomic unit, serialized | Registers and shared memory, in parallel |
| Kernel launches | 1 | 1 |

The contention drops by a factor of `blockDim.x × (elements per thread)`, so the atomic cost becomes negligible.

**Two requirements the slide does not show:**

- `*out` must be **zeroed before the launch** (`cudaMemset(d_out, 0, sizeof(float))`), because the blocks add into whatever is there. Forgetting this is the most common bug with this pattern, and when the kernel runs in a loop the sums keep piling up.
- The order in which blocks' atomics arrive changes from run to run, and float addition is **not associative** ((a + b) + c can differ from a + (b + c) in the last bits). So the result can differ slightly between runs. For integer sums the result is exact.

## Warp shuffle

### The problem it solves

So far, threads talk **through shared memory**: thread A writes a value (`STS`), everyone waits at a barrier, thread B reads it (`LDS`). That is two memory instructions plus a sync for every exchange, and it costs shared-memory space and bandwidth.

The slide's "wouldn't this be convenient": thread B simply **reads thread A's register directly**, in one step. Warp shuffle does exactly that, for threads **in the same warp** (intra-warp communication).

### The four shuffle functions

All have the form `T __shfl_xxx_sync(unsigned mask, T var, int arg, int width = 32)` and return the value of `var` held by **another lane**.

| Function | Source lane for lane i | Pattern | Typical use |
| --- | --- | --- | --- |
| `__shfl_sync(mask, v, srcLane)` | `srcLane` (any lane you choose) | Arbitrary ("gather") | Broadcast lane 0 to everyone, arbitrary permutations |
| `__shfl_up_sync(mask, v, delta)` | `i - delta` (a lower lane) | Shift up | Prefix sum (scan) |
| `__shfl_down_sync(mask, v, delta)` | `i + delta` (a higher lane) | Shift down | Reduction, result lands in lane 0 |
| `__shfl_xor_sync(mask, v, laneMask)` | `i XOR laneMask` | Butterfly (calculated) | Reduction where every lane ends with the result |

If the source lane is out of range (e.g. `i + delta > 31` for `shfl_down`), the thread gets **its own value back** unchanged.

### The two rules on the slide

- **Both source and destination threads must participate**: the source lane must also execute the same shuffle call, or the value it "provides" is undefined. You cannot read the register of a thread that is not executing that instruction.
- **The sync mask** lists which lanes participate (one bit per lane). Since Volta, threads in a warp can diverge and are not guaranteed to be executing together (independent thread scheduling). The `_sync` suffix and the mask make the hardware **reconverge** those lanes before the exchange. `0xFFFFFFFF` = all 32 lanes, valid only if all 32 really reach the call. The old functions without `_sync` (`__shfl_down`) are deprecated since CUDA 9 and cannot be used when compiling for Volta or newer, for this reason.

## Version C: warp-shuffle reduction

```cpp
__global__ void reduce_ws(float *gdata, float *out) {
    __shared__ float sdata[32];                    // (1) one slot per WARP, not per thread
    int tid = threadIdx.x;
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    float val = 0.0f;                              // (2) partial sum lives in a REGISTER
    unsigned mask = 0xFFFFFFFFU;                   // all 32 lanes participate
    int lane   = threadIdx.x % warpSize;           // 0..31: my position in my warp
    int warpID = threadIdx.x / warpSize;           // which warp of the block I am in

    while (idx < N) {                              // (3) grid-stride loop, into the register
        val += gdata[idx];
        idx += gridDim.x * blockDim.x;
    }

    // (4) 1st warp-shuffle reduction: each warp reduces its 32 values
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        val += __shfl_down_sync(mask, val, offset);
    if (lane == 0) sdata[warpID] = val;            // (5) lane 0 holds the warp's sum
    __syncthreads();                               // (6) the ONLY block barrier

    if (warpID == 0) {                             // (7) from here on, warp 0 only
        val = (tid < blockDim.x / warpSize) ? sdata[lane] : 0;   // (8)
        for (int offset = warpSize / 2; offset > 0; offset >>= 1)
            val += __shfl_down_sync(mask, val, offset);          // (9)
        if (tid == 0) atomicAdd(out, val);                         // (10)
    }
}
```

1. Shared memory shrinks from `BLOCK_SIZE` floats to **32 floats**: just enough to hand one value per warp to warp 0 (a block has at most 1024 / 32 = 32 warps).
2. Each thread's running sum is kept in a register instead of `sdata[tid]`: no shared-memory traffic in the loading phase.
3. Same grid-stride loop as before.
4. Five shuffle steps (offsets 16, 8, 4, 2, 1) reduce 32 values to 1 inside each warp. **No `__syncthreads()` is needed**: the `_sync` shuffle synchronizes the lanes itself. (Trace below.)
5. After step 4 only lane 0 has the full warp sum, so it publishes it to `sdata[warpID]`.
6. One barrier, so warp 0 sees every warp's result. Version A needed one barrier per tree level (8 for 256 threads).
7. Only warp 0 continues; the others are done.
8. Lane i of warp 0 picks up the result of warp i. With 256 threads there are 8 warps, so lanes 0–7 load real values and lanes 8–31 load 0 so they do not disturb the sum.
9. The same 5-step shuffle reduces those values to one.
10. Thread 0 adds the block's total into the global result: one atomic per block, as in Version B.

### Trace of one warp's shuffle reduction (step 4)

Call the 32 starting values v0…v31. `__shfl_down_sync(mask, val, offset)` gives lane i the `val` of lane i + offset:

| Offset | Lanes holding a useful result afterwards | What lane i holds |
| --- | --- | --- |
| 16 | 0–15 | v\[i\] + v\[i+16\] (sum of 2 values) |
| 8 | 0–7 | sum of 4 values |
| 4 | 0–3 | sum of 8 values |
| 2 | 0–1 | sum of 16 values |
| 1 | 0 | **sum of all 32 values** |

The higher lanes keep computing (they add values that are no longer needed, or their own value when the source is out of range), but only lane 0's final value is used. log₂(32) = 5 instructions, no shared memory, no barrier.

## Warp shuffle: benefits and other uses

### Benefits (from the slides)

| Benefit | Why |
| --- | --- |
| Reduce or eliminate shared memory | Version C uses 32 floats instead of one per thread. Less shared memory per block can also raise occupancy. |
| One instruction instead of two or more | A shuffle (`SHFL`) replaces store-to-shared + load-from-shared (`STS` + `LDS`), and the barrier between them. |
| Less explicit synchronization | Inside a warp the `_sync` shuffle is enough. Version C has 1 `__syncthreads()`, Version A has one per tree level. |

### Other uses ("tips and tricks")

**1. Broadcast a value to the whole warp in one instruction**

```cpp
float x = (lane == 0) ? load_something() : 0.0f;
x = __shfl_sync(0xFFFFFFFF, x, 0);   // every lane now has lane 0's x
```

Useful when one thread does an expensive load or computation that the whole warp needs.

**2. Warp-level prefix sum (inclusive scan)**

```cpp
for (int offset = 1; offset < 32; offset <<= 1) {
    float y = __shfl_up_sync(0xFFFFFFFF, val, offset);
    if (lane >= offset) val += y;    // lanes below offset have no source, keep their value
}
// lane i now holds v0 + v1 + ... + vi
```

Same 5 steps, but with `shfl_up` so each lane accumulates everything to its left. This is the building block of stream compaction with a deterministic order, and of radix sort.

**3. Atomic aggregation**

Instead of 32 threads each doing `atomicAdd(counter, 1)`, the warp counts its active threads and **one leader** does a single atomic, then shares the result:

```cpp
unsigned active = __activemask();
int leader = __ffs(active) - 1;                 // lowest active lane
int n = __popc(active);                         // how many lanes want a slot
int base;
if (lane == leader) base = atomicAdd(counter, n);
base = __shfl_sync(active, base, leader);       // broadcast the leader's old value
int my_slot = base + __popc(active & ((1u << lane) - 1));   // my rank among active lanes
```

This combines both tricks from the atomics section with shuffles, and cuts atomic contention by up to 32×.

## Comparison of all versions

For a block of 256 threads (8 warps) reducing N elements over G blocks:

| Version | Correct? | Atomics on the result | Kernel launches | `__syncthreads()` per block | Shared memory per block | Main weakness |
| --- | --- | --- | --- | --- | --- | --- |
| Naive `*c += a[i]` | No (race) | 0 | 1 | 0 | 0 | Lost updates |
| Naive `atomicAdd` per element | Yes | N | 1 | 0 | 0 | Contention: N serialized atomics |
| A: tree + second kernel | Yes, deterministic | 0 | 2 | 8 (one per tree level) | 1 KB (256 floats) | Extra launch, many barriers |
| B: tree + atomic per block | Yes | G | 1 | 8 | 1 KB | Many barriers; result order varies |
| C: shuffle + atomic per block | Yes | G | 1 | 1 | 128 B (32 floats) | Result order varies (float) |

All versions that use a grid-stride loop are dominated by the same phase: **reading N floats from global memory**. So a reduction is memory-bound, and a good one runs close to the GPU's memory bandwidth. The difference between A, B and C is mostly in the tail (the per-block reduction), which matters more as N gets smaller or the reduction is repeated many times.

## Pitfalls and what the slides don't say

| Pitfall | What goes wrong | Fix |
| --- | --- | --- |
| `__syncthreads()` inside `if (tid < s)` | Threads that skip the `if` never reach the barrier: undefined behaviour, often a hang | Keep the barrier outside any condition that not all threads take (the slide's comment says exactly this) |
| Block size not a power of two | The halving loop skips elements, wrong sum | Use 128/256/512, or pad |
| Block size not a multiple of 32 in Version C | The last warp is partial, `0xFFFFFFFF` names lanes that do not exist, and `blockDim.x / warpSize` drops the partial warp | Use multiples of 32, or build the mask and count with ceil |
| `*out` not zeroed before Version B/C | The atomics add onto old garbage, or onto the previous run's result | `cudaMemset(d_out, 0, sizeof(float))` before every launch |
| Comparing GPU float sum to CPU sum with `==` | Different addition order gives different rounding | Compare with a relative tolerance (e.g. 1e-5 × \|sum\|), or use `double` / Kahan summation on the CPU reference |
| Expecting identical results every run | Atomic arrival order changes, float addition is not associative | Use Version A (or threadfence draining) when bit-exact reproducibility matters |
| Using `N` as a global constant | The same kernel cannot be reused for the second pass | Pass the length as a kernel parameter |
| Mask `0xFFFFFFFF` inside divergent code | Some named lanes never reach the shuffle: undefined result | Use the mask of the lanes that really participate (`__activemask()` / `__ballot_sync`) |
| Too many blocks in Version B/C | More atomics and more tail work than needed | Use a grid of a few blocks per SM (from the occupancy API) and let the grid-stride loop do the rest |

### What modern CUDA adds since these slides (2020)

- `__reduce_add_sync(mask, value)` (compute capability 8.0+): an **integer** warp reduction in a single instruction.
- Cooperative Groups: `cg::reduce(tile, val, cg::plus<float>())` does the shuffle loop for you.
- **CUB** (part of the CUDA toolkit): `cub::WarpReduce`, `cub::BlockReduce`, `cub::DeviceReduce::Sum`. In production, start with these; write your own reduction to learn, or when you need to fuse it with other work.

## Further study and homework

**Further study listed in the lecture:**

- [Optimizing Parallel Reduction in CUDA (Mark Harris)](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf): the classic 7-step optimization of reduction, including the interleaved vs sequential addressing comparison.
- [Faster Parallel Reductions on Kepler](https://devblogs.nvidia.com/faster-parallel-reductions-kepler/): warp shuffle reductions.
- [Cooperative Groups](https://devblogs.nvidia.com/cooperative-groups/)
- [CUDA Pro Tip: Grid-Stride Loops](https://devblogs.nvidia.com/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/)
- [NVIDIA CUDA Floating Point whitepaper](https://developer.nvidia.com/sites/default/files/akamai/cuda/files/NVIDIA-CUDA-Floating-Point.pdf)
- CUDA samples: `reduction`, `threadFenceReduction`, `reductionMultiBlockCG`.

**Homework:** the exercises are in the [olcf/cuda-training-series repository, hw5](https://github.com/olcf/cuda-training-series/blob/master/exercises/hw5/readme.md). The lecture's instructions use ORNL's Summit machine, but the code runs on any NVIDIA GPU, including Colab.

**Suggested practice order:** write Version A, B and C yourself, check each against a CPU sum (with a tolerance), time them with CUDA events, and compute the achieved bandwidth (N × 4 bytes / time) against your GPU's peak, the same way as in the vector-add exercise.
