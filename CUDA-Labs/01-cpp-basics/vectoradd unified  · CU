// ============================================================
// 06_vectoradd_unified.cu
// Vector Add — Method 6: Unified Memory (Managed)
// أبسط كود: بوينتر واحد للاتنين، مفيش cudaMalloc منفصل، مفيش cudaMemcpy
// CUDA بتنقل الصفحات تلقائيًا عند الحاجة (on-demand migration)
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

    // 1) *** تخصيص واحد للاتنين — بوينتر واحد! ***
    //    مفيش h_ و d_ منفصلين — ده هو السحر
    float *a, *b, *c;
    CUDA_CHECK(cudaMallocManaged(&a, bytes));
    CUDA_CHECK(cudaMallocManaged(&b, bytes));
    CUDA_CHECK(cudaMallocManaged(&c, bytes));

    // 2) الهوست يكتب مباشرة على نفس البوينتر (مفيش h_a)
    for (int i = 0; i < N; i++) { a[i] = 1.0f; b[i] = 2.0f; }

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // 3) تحسين (اختياري): prefetch — نقول لـ CUDA انقلي للـ GPU قبل الـ kernel
    //    بنتشيّك الأول إن الكارت بيدعم ده عشان الكود ميكسرش
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    int concurrentManaged = 0;
    cudaDeviceGetAttribute(&concurrentManaged,
                           cudaDevAttrConcurrentManagedAccess, device);
    if (concurrentManaged) {
        CUDA_CHECK(cudaMemPrefetchAsync(a, bytes, device));
        CUDA_CHECK(cudaMemPrefetchAsync(b, bytes, device));
    }

    CUDA_CHECK(cudaEventRecord(start));

    // 4) الـ kernel يستخدم نفس البوينترات مباشرة (مفيش d_a)
    int threads = 256;
    int blocks  = (N + threads - 1) / threads;
    vectorAdd<<<blocks, threads>>>(a, b, c, N);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop));

    // 5) نقطة التزامن الإجبارية قبل ما الهوست يقرا c
    CUDA_CHECK(cudaDeviceSynchronize());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // 6) تحقق — نقرا c مباشرة (نفس البوينتر)
    bool ok = true;
    for (int i = 0; i < N; i++) {
        if (fabs(c[i] - 3.0f) > 1e-5) { ok = false; break; }
    }

    std::cout << "Method 6: Unified Memory (Managed)\n";
    std::cout << "N = " << N << " elements ("
              << bytes / (1024.0 * 1024.0) << " MB per array)\n";
    std::cout << "Result: " << (ok ? "CORRECT (all 3.0)" : "WRONG") << '\n';
    std::cout << "Total GPU time: " << ms << " ms\n";

    // 7) تنظيف — cudaFree للبوينتر الواحد (مش cudaFreeHost!)
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(a); cudaFree(b); cudaFree(c);

    return 0;
}