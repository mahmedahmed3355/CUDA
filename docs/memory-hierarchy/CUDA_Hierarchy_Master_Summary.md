===================================================================
 CUDA Execution & Memory Hierarchy — Master Summary
===================================================================

1. THE HIERARCHY (execution <-> memory scope)
-------------------------------------------------------------------
   Grid        (all blocks)      -> Global / L2
     Block     (<=1024 threads)  -> Shared / L1      [Tile lives here]
       Warp    (32 threads)      -> Registers + coalesced global
         Thread                  -> Registers (+ Local spill)

   Scope rule:  Registers = per-thread
                Shared    = per-block
                Global    = per-grid


2. EACH COMPONENT — what it handles + its optimizations
-------------------------------------------------------------------

THREAD
  Deals with : its own registers; one (or more) data elements
  Optimize   : keep register count low; avoid local-memory spills;
               grid-stride (one thread handles many elements)

WARP (32 threads)
  Deals with : the registers of its 32 threads; the global access pattern
  Optimize   : AVOID DIVERGENCE (uniform branches)
               COALESCING (thread i -> address i)
               WARP SHUFFLE (__shfl_down_sync) = intra-warp reduce,
               no shared memory needed

REGISTER
  Deals with : fastest on-chip, thread-private scalars
  Optimize   : keep hot values here; #pragma unroll; register blocking;
               watch occupancy (too many regs/thread -> fewer active warps)

BLOCK / TILE
  Deals with : shared memory; cooperation among its threads
  Optimize   : TILING (load a tile once, reuse); __syncthreads();
               AVOID BANK CONFLICTS (pad to [N+1]); double buffering

SHARED MEMORY
  Deals with : per-block scratchpad (~100x faster than global)
  Optimize   : tiling; bank-conflict padding; reuse before touching
               global; configure the L1/shared split

L1 CACHE
  Deals with : per-SM cache of global/local (shares HW with shared)
  Optimize   : exploit spatial/temporal locality; tune the carveout

L2 CACHE
  Deals with : device-wide cache of global for all SMs
  Optimize   : reuse data across blocks; access patterns that hit L2;
               (Ampere+) L2 residency control

GLOBAL MEMORY
  Deals with : DRAM; all threads; host<->device bridge; large & slow
  Optimize   : COALESCING; VECTORIZED LOADS (float4); minimize transfers;
               PINNED host memory; prefetch; 16-byte alignment

GRID
  Deals with : global memory; spans all blocks
  Optimize   : GRID-STRIDE LOOP (any N + reuse);
               launch enough blocks for occupancy


3. NATURAL SEQUENCE OF OPERATIONS (a typical kernel)
-------------------------------------------------------------------
   1. Host allocates + copies data  ->  Global      (cudaMemcpy H2D)
   2. Launch kernel (grid of blocks)
   3. Each thread computes its global index
   4. Coalesced load   Global -> Shared (tile) / Registers
   5. __syncthreads()                            (if using shared)
   6. Compute in Registers (reusing shared tiles)
   7. __syncthreads()
   8. Write results    Registers -> Global
   9. Copy results back                           (cudaMemcpy D2H)


4. HOW DATA FLOWS (where -> where)
-------------------------------------------------------------------
   Host RAM
     |  PCIe / DMA   (pinned = direct & async)
     v
   Global (DRAM) --> L2 --> L1 --> Shared / Registers
     ^                                   |
     |                                COMPUTE (in registers)
     +------------- results written back-+

   Latency ladder (fast -> slow):
   Registers -> Shared/L1 -> L2 -> Global -> Host


5. GOLDEN RULES
-------------------------------------------------------------------
   * Touch global as little as possible — load once (coalesced),
     work in shared/registers, write once.
   * Coalesce + vectorize (float4) your global accesses.
   * No warp divergence; use sequential addressing / shuffles in reductions.
   * Pad shared memory to kill bank conflicts.
   * Tile to reuse data; grid-stride to cover any N.
   * Balance registers/shared vs occupancy.
===================================================================
