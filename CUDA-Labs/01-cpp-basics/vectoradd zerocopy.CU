// ============================================================
// 05_vectoradd_zerocopy.cu
// Vector Add — Method 5: Zero-copy (Mapped Pinned Memory)
// مفيش cudaMemcpy خالص — الـ GPU يقرا من رام الهوست مباشرة (PCIe)
// مفيش cudaMalloc منفصل — نجيب بوينتر الديفيس بـ cudaHostGetDevicePointer
// ============================================================

#include <iostream>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            std::cerr << "CUDA error " << __FILE__ << ":"     \
                      << __LINE__ << " - "                    \
                      << cudaGetErrorString(err) << '\n';     \
            std::exit(EXIT_FAILURE);                          \
        }                                                     \
    } while (0)

__global__ void vectorAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    const int N = 1 << 24;
    const size_t bytes = N * sizeof(float);

    // 0) *** مهم: نفعّل mapped memory قبل أي تخصيص ***
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));

    // 1) تخصيص هوست — Pinned + Mapped (zero-copy)
    float *h_a, *h_b, *h_c;
    CUDA_CHECK(cudaHostAlloc(&h_a, bytes, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc(&h_b, bytes, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc(&h_c, bytes, cudaHostAllocMapped));

    for (int i = 0; i < N; i++) { h_a[i] = 1.0f; h_b[i] = 2.0f; }

    // 2) *** مفيش cudaMalloc! *** نجيب بوينتر الديفيس لنفس الذاكرة
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_a, h_a, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_b, h_b, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_c, h_c, 0));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    // 3) *** مفيش cudaMemcpy! *** على طول الـ kernel
    //     الـ GPU هيقرا a و b من رام الهوست مباشرة، ويكتب c في رام الهوست
    int threads = 256;
    int blocks  = (N + threads - 1) / threads;
    vectorAdd<<<blocks, threads>>>(d_a, d_b, d_c, N);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop));

    // 4) نقطة التزامن الإجبارية — لازم نستنى الـ kernel قبل قراءة h_c
    CUDA_CHECK(cudaDeviceSynchronize());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // 5) تحقق — h_c نفسها اتكتبت (مفيش نقل رجوع)
    bool ok = true;
    for (int i = 0; i < N; i++) {
        if (fabs(h_c[i] - 3.0f) > 1e-5) { ok = false; break; }
    }

    std::cout << "Method 5: Zero-copy (Mapped)\n";
    std::cout << "N = " << N << " elements ("
              << bytes / (1024.0 * 1024.0) << " MB per array)\n";
    std::cout << "Result: " << (ok ? "CORRECT (all 3.0)" : "WRONG") << '\n';
    std::cout << "Total GPU time (kernel, reads host mem via PCIe): "
              << ms << " ms\n";

    // 6) تنظيف — بوينتر واحد لكل مصفوفة (cudaFreeHost)
    //     مفيش cudaFree للديفيس — نفس الذاكرة!
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFreeHost(h_a); cudaFreeHost(h_b); cudaFreeHost(h_c);

    return 0;
}