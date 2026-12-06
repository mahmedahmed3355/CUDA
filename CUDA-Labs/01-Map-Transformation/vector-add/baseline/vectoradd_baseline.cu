// ============================================================
// 01_vectoradd_baseline.cu
// Vector Add — Method 1: Pageable Memory + Synchronous
// الأساس (baseline) للمقارنة مع باقي الطرق
// ============================================================

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

// --- ماكرو بسيط يتشيّك على أخطاء CUDA ---
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err));          \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

// --- الـ kernel: كل thread يجمع عنصر واحد ---
__global__ void vectorAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // الفهرس العام
    if (i < n) {                                      // حارس الحدود
        c[i] = a[i] + b[i];
    }
}

int main() {
    const int N = 1 << 24;              // ~16 مليون عنصر
    const size_t bytes = N * sizeof(float);

    // 1) تخصيص على الهوست (Pageable — malloc عادي)
    float* h_a = (float*)malloc(bytes);
    float* h_b = (float*)malloc(bytes);
    float* h_c = (float*)malloc(bytes);

    for (int i = 0; i < N; i++) {       // تعبئة البيانات
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }

    // 2) تخصيص على الجهاز (GPU)
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    // --- أدوات قياس الزمن (events) ---
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));   // نبدأ العداد

    // 3) نقل البيانات Host -> Device (SYNC: الهوست يستنى)
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    // 4) تشغيل الـ kernel (async بطبعه، بس احنا في stream واحد)
    int threads = 256;
    int blocks  = (N + threads - 1) / threads;   // تغطية كل العناصر
    vectorAdd<<<blocks, threads>>>(d_a, d_b, d_c, N);
    CUDA_CHECK(cudaGetLastError());              // تشيّك على خطأ التشغيل

    // 5) رجّع النتيجة Device -> Host (SYNC: نقطة التزامن)
    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventRecord(stop));    // نوقف العداد
    CUDA_CHECK(cudaEventSynchronize(stop)); // نستنى الـ stop يتسجّل

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // 6) التحقق من صحة النتيجة (لازم كلها = 3.0)
    bool ok = true;
    for (int i = 0; i < N; i++) {
        if (fabs(h_c[i] - 3.0f) > 1e-5) { ok = false; break; }
    }

    printf("Method 1: Pageable + Sync\n");
    printf("N = %d elements (%.1f MB per array)\n", N, bytes / (1024.0*1024.0));
    printf("Result: %s\n", ok ? "CORRECT (all 3.0)" : "WRONG");
    printf("Total GPU time (copy + kernel + copy): %.3f ms\n", ms);

    // 7) تنظيف
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(h_a); free(h_b); free(h_c);

    return 0;
}
