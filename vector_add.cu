// vector_add.cu  —  C = A + B  on the GPU, with correctness check and bandwidth measurement
// Build:  nvcc -O3 -lineinfo -arch=native vector_add.cu -o vector_add
// Run:    ./vector_add            (optional: ./vector_add <num_elements>)
// Colab:  !nvcc -O3 -lineinfo -arch=native vector_add.cu -o vector_add && ./vector_add

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

// ---------------------------------------------------------------- [1] error checking
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d -> %s\n",                   \
                    cudaGetErrorName(err__), __FILE__, __LINE__,                \
                    cudaGetErrorString(err__));                                 \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------- [2] the kernel
// One thread computes one element.
__global__ void vector_add(const float* __restrict__ a,const float* __restrict__ b,float* __restrict__ c,int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // global index of this thread
    if (i < n) {                                      // the last block may have extra threads
        c[i] = a[i] + b[i];                           // 2 loads (LDG), 1 add (FADD), 1 store (STG)
    }
}

// ---------------------------------------------------------------- [3] CPU reference
static void vector_add_cpu(const float* a, const float* b, float* c, int n)
{
    for (int i = 0; i < n; ++i) c[i] = a[i] + b[i];
}

int main(int argc, char** argv)
{
    // ------------------------------------------------------------ [4] problem size
    int n = (argc > 1) ? atoi(argv[1]) : (1 << 24);    // 16,777,216 floats = 64 MB per array
    size_t bytes = (size_t)n * sizeof(float);

    // ------------------------------------------------------------ [5] device info + theoretical peak bandwidth
    int dev = 0;
    CUDA_CHECK(cudaSetDevice(dev));                     // also creates the CUDA context (lazy init)
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    int memClockKHz = 0, busWidthBits = 0;
    double peakGBs = 0.0;
    if (cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&busWidthBits, cudaDevAttrGlobalMemoryBusWidth, dev) == cudaSuccess &&
        memClockKHz > 0 && busWidthBits > 0) {
        // DDR: 2 transfers per clock.  bytes/s = 2 * clock(Hz) * busWidth(bytes)
        peakGBs = 2.0 * memClockKHz * 1e3 * (busWidthBits / 8.0) / 1e9;
    }
    cudaGetLastError();                                 // clear a possible non-sticky error from the queries
    printf("GPU: %s | CC %d.%d | SMs %d | theoretical DRAM BW: %.1f GB/s\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, peakGBs);
    printf("N = %d elements (%.1f MB per array)\n\n", n, bytes / 1e6);

    // ------------------------------------------------------------ [6] host memory (PINNED)
    float *h_a, *h_b, *h_c, *h_ref;
    CUDA_CHECK(cudaMallocHost(&h_a, bytes));           // page-locked -> DMA reads it directly
    CUDA_CHECK(cudaMallocHost(&h_b, bytes));
    CUDA_CHECK(cudaMallocHost(&h_c, bytes));
    h_ref = (float*)malloc(bytes);                      // CPU-only result, normal pageable memory is fine
    if (!h_ref) { fprintf(stderr, "malloc failed\n"); return 1; }

    for (int i = 0; i < n; ++i) {                       // CPU writes the inputs (first touch -> pages exist)
        h_a[i] = (float)(i % 1000) * 0.5f;
        h_b[i] = (float)(i % 777)  * 0.25f;
    }

    // ------------------------------------------------------------ [7] device memory (VRAM)
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    // ------------------------------------------------------------ [8] stream + events
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));

    // ------------------------------------------------------------ [9] launch configuration
    int block = 256;                                    // 8 warps per block
    int grid  = (n + block - 1) / block;                // ceil(n / block)

    // ------------------------------------------------------------ [10] H2D copy (timed)
    CUDA_CHECK(cudaEventRecord(e0, s));
    CUDA_CHECK(cudaMemcpyAsync(d_a, h_a, bytes, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_b, h_b, bytes, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaEventRecord(e1, s));

    // ------------------------------------------------------------ [11] warm-up launch (not timed)
    vector_add<<<grid, block, 0, s>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());                     // launch/config errors show up here

    // ------------------------------------------------------------ [12] timed kernel launches
    const int iters = 20;
    CUDA_CHECK(cudaEventRecord(e2, s));
    for (int it = 0; it < iters; ++it)
        vector_add<<<grid, block, 0, s>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaEventRecord(e3, s));
    CUDA_CHECK(cudaGetLastError());

    // ------------------------------------------------------------ [13] D2H copy
    CUDA_CHECK(cudaMemcpyAsync(h_c, d_c, bytes, cudaMemcpyDeviceToHost, s));

    // ------------------------------------------------------------ [14] wait (the only place the CPU blocks)
    CUDA_CHECK(cudaStreamSynchronize(s));               // execution errors (e.g. illegal address) appear here

    // ------------------------------------------------------------ [15] timing results
    float msH2D = 0.f, msKernelTotal = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&msH2D, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(&msKernelTotal, e2, e3));
    float msKernel = msKernelTotal / iters;

    double h2dGBs    = (2.0 * bytes) / (msH2D * 1e-3) / 1e9;        // 2 arrays copied
    double kernelGBs = (3.0 * bytes) / (msKernel * 1e-3) / 1e9;     // read a, read b, write c

    printf("H2D copy  : %8.3f ms  -> %6.1f GB/s  (PCIe)\n", msH2D, h2dGBs);
    printf("Kernel    : %8.3f ms  -> %6.1f GB/s  (DRAM)", msKernel, kernelGBs);
    if (peakGBs > 0) printf("  = %.0f%% of peak", 100.0 * kernelGBs / peakGBs);
    printf("\n");
    printf("Arithmetic intensity = 1 FLOP / 12 bytes = %.3f FLOP/B  -> memory-bound\n\n", 1.0 / 12.0);

    // ------------------------------------------------------------ [16] correctness check
    vector_add_cpu(h_a, h_b, h_ref, n);
    double maxErr = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = fabs((double)h_c[i] - (double)h_ref[i]);
        if (d > maxErr) maxErr = d;
    }
    printf("Max abs error vs CPU: %g  -> %s\n", maxErr, (maxErr <= 1e-5) ? "PASS" : "FAIL");

    // ------------------------------------------------------------ [17] cleanup
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaEventDestroy(e2)); CUDA_CHECK(cudaEventDestroy(e3));
    CUDA_CHECK(cudaStreamDestroy(s));
    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFreeHost(h_a)); CUDA_CHECK(cudaFreeHost(h_b)); CUDA_CHECK(cudaFreeHost(h_c));
    free(h_ref);
    return (maxErr <= 1e-5) ? 0 : 1;
}


الـ Pipeline: الداتا رايحة فين وجاية منين


[6] CPU writes h_a,h_b  →  Pinned RAM
        │  [10] cudaMemcpyAsync: CPU writes command to pushbuffer → doorbell
        ▼
   Copy Engine (DMA) reads pinned pages over PCIe
        ▼
   VRAM: d_a, d_b   (written via GPU virtual addresses → GMMU)
        │  [12] kernel<<<65536, 256>>>
        ▼
   Command Processor → GigaThread distributes 65,536 blocks over the SMs
        ▼
   Each SM: block → 8 warps → warp scheduler issues instructions
        ▼
   LDG a[i], b[i]:  register address → TLB/GMMU → L1 → L2 → VRAM
                    32 threads × 4 bytes = 128 bytes = 4 sectors, fully coalesced
        ▼
   FADD in registers (≈4 cycles)
        ▼
   STG c[i]:  register → L2 → VRAM
        │  [13] cudaMemcpyAsync D2H
        ▼
   Copy Engine: VRAM → PCIe → Pinned RAM (h_c)
        │  [14] cudaStreamSynchronize
        ▼
   CPU reads h_c and checks against h_ref  [16]
