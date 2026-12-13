// ============================================================
// 03_vectoradd_async.cu
// Vector Add — Method 3: Pinned + Async (stream واحد)
// الجديد: stream + cudaMemcpyAsync + kernel في الـ stream
// الهوست يرمي الأوامر ويمشي (مش هيستنى)
// شرط: لازم Pinned memory عشان الـ async يبقى حقيقي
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

    // 1) هوست Pinned (شرط الـ async)
    float *h_a, *h_b, *h_c;
    CUDA_CHECK(cudaMallocHost(&h_a, bytes));
    CUDA_CHECK(cudaMallocHost(&h_b, bytes));
    CUDA_CHECK(cudaMallocHost(&h_c, bytes));

    for (int i = 0; i < N; i++) { h_a[i] = 1.0f; h_b[i] = 2.0f; }

    // 2) ديفيس (زي ما هو)
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    // *** الجديد: نعمل stream ***
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // نسجّل الـ start على نفس الـ stream
    CUDA_CHECK(cudaEventRecord(start, stream));

    // 3) نقل H->D — ASYNC (الهوست يرمي ويمشي)
    CUDA_CHECK(cudaMemcpyAsync(d_a, h_a, bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b, h_b, bytes, cudaMemcpyHostToDevice, stream));

    // 4) الـ kernel في نفس الـ stream (الـ 4th param = 0 shared mem, ثم stream)
    int threads = 256;
    int blocks  = (N + threads - 1) / threads;
    vectorAdd<<<blocks, threads, 0, stream>>>(d_a, d_b, d_c, N);
    CUDA_CHECK(cudaGetLastError());

    // 5) رجّع النتيجة D->H — ASYNC كمان
    CUDA_CHECK(cudaMemcpyAsync(h_c, d_c, bytes, cudaMemcpyDeviceToHost, stream));

    CUDA_CHECK(cudaEventRecord(stop, stream));

    // *** هنا الهوست وصل بسرعة لحد هنا (رمى كل الأوامر ومشي) ***
    // لكن لازم نستنى الـ stream يخلّص قبل ما نقرا h_c
    CUDA_CHECK(cudaStreamSynchronize(stream));   // استنى كل أوامر الـ stream

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // 6) تحقق
    bool ok = true;
    for (int i = 0; i < N; i++) {
        if (fabs(h_c[i] - 3.0f) > 1e-5) { ok = false; break; }
    }

    std::cout << "Method 3: Pinned + Async (1 stream)\n";
    std::cout << "N = " << N << " elements ("
              << bytes / (1024.0 * 1024.0) << " MB per array)\n";
    std::cout << "Result: " << (ok ? "CORRECT (all 3.0)" : "WRONG") << '\n';
    std::cout << "Total GPU time: " << ms << " ms\n";

    // 7) تنظيف — لاحظ: cudaStreamDestroy كمان
    cudaStreamDestroy(stream);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    cudaFreeHost(h_a); cudaFreeHost(h_b); cudaFreeHost(h_c);

    return 0;
}