// ============================================================
// 02_vectoradd_pinned.cu
// Vector Add — Method 2: Pinned (page-locked) Memory + Sync
// الفرق عن baseline: cudaMallocHost بدل malloc  →  نقل أسرع
// ============================================================

#include <iostream>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

// --- الماكرو المحسّن: do-while + file/line ---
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
    const int N = 1 << 24;              // ~16 مليون عنصر
    const size_t bytes = N * sizeof(float);

    // 1) تخصيص على الهوست — PINNED (الفرق الوحيد الجوهري)
    float *h_a, *h_b, *h_c;
    CUDA_CHECK(cudaMallocHost(&h_a, bytes));   // مثبّتة
    CUDA_CHECK(cudaMallocHost(&h_b, bytes));
    CUDA_CHECK(cudaMallocHost(&h_c, bytes));

    for (int i = 0; i < N; i++) {
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }

    // 2) تخصيص على الديفيس — زي ما هو (لسه ذاكرتين منفصلتين)
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    // 3) نقل H -> D (لسه SYNC — نفس cudaMemcpy)
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    // 4) الـ kernel
    int threads = 256;
    int blocks  = (N + threads - 1) / threads;
    vectorAdd<<<blocks, threads>>>(d_a, d_b, d_c, N);
    CUDA_CHECK(cudaGetLastError());

    // 5) رجّع النتيجة D -> H (نقطة التزامن)
    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // 6) تحقق
    bool ok = true;
    for (int i = 0; i < N; i++) {
        if (fabs(h_c[i] - 3.0f) > 1e-5) { ok = false; break; }
    }

    std::cout << "Method 2: Pinned + Sync\n";
    std::cout << "N = " << N << " elements ("
              << bytes / (1024.0 * 1024.0) << " MB per array)\n";
    std::cout << "Result: " << (ok ? "CORRECT (all 3.0)" : "WRONG") << '\n';
    std::cout << "Total GPU time (copy + kernel + copy): " << ms << " ms\n";

    // 7) تنظيف — PINNED يتحرّر بـ cudaFreeHost (مش free!)
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    cudaFreeHost(h_a); cudaFreeHost(h_b); cudaFreeHost(h_c);

    return 0;
}