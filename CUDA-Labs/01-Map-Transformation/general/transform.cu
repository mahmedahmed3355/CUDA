
#include <cuda_runtime.h>

#include <iostream>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <limits>

// ============================================================
// 1. CUDA ERROR CHECKING
// ============================================================

#define CUDA_CHECK(call)                                           \
do {                                                               \
    cudaError_t err = (call);                                      \
    if (err != cudaSuccess) {                                      \
        std::cerr << "CUDA Error: "                                \
                  << cudaGetErrorString(err)                      \
                  << "\nFile: " << __FILE__                       \
                  << "\nLine: " << __LINE__ << std::endl;          \
        std::exit(EXIT_FAILURE);                                   \
    }                                                              \
} while (0)


// ============================================================
// 2. CONFIGURATION
// ============================================================

constexpr int BLOCK_SIZE = 256;

// Try 1, 2, 4, 8, 16 for benchmarking.
// More blocks can help hide memory latency, but are not
// guaranteed to improve performance.
constexpr int GRID_WAVES = 4;


// ============================================================
// 3. SCALAR TRANSFORMATION KERNEL
// ============================================================

// Used for:
// - Alignment prefix
// - Tail elements
// - Complete scalar fallback
//
// Grid-Stride Loop supports arrays larger than the launched grid.
//
// __restrict__ requires input and output not to overlap.

__global__ void scalar_transform(
    const float* __restrict__ input,
    float* __restrict__ output,
    size_t begin,
    size_t end
) {
    size_t tid =
        static_cast<size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    size_t stride =
        static_cast<size_t>(blockDim.x) * gridDim.x;

    for (size_t i = begin + tid;
         i < end;
         i += stride) {

        output[i] = input[i] * 2.0f + 5.0f;
    }
}


// ============================================================
// 4. VECTORIZED TRANSFORMATION KERNEL
// ============================================================

// Each CUDA thread processes four float elements.
//
// Requirements:
// - Input address must be 16-byte aligned.
// - Output address must be 16-byte aligned.
// - vectorCount must represent complete groups of 4.
//
// The host code guarantees these requirements.

__global__ void vector_transform(
    const float* __restrict__ input,
    float* __restrict__ output,
    size_t vectorCount
) {
    size_t tid =
        static_cast<size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    size_t stride =
        static_cast<size_t>(blockDim.x) * gridDim.x;

    // Grid-Stride Loop: one thread can process multiple float4s.
    for (size_t v = tid;
         v < vectorCount;
         v += stride) {

        // Vectorized load: 4 floats
        const float4* input4 =
            reinterpret_cast<const float4*>(input);

        float4* output4 =
            reinterpret_cast<float4*>(output);

        float4 a = input4[v];

        // Transformation
        float4 b;

        b.x = a.x * 2.0f + 5.0f;
        b.y = a.y * 2.0f + 5.0f;
        b.z = a.z * 2.0f + 5.0f;
        b.w = a.w * 2.0f + 5.0f;

        // Vectorized store
        output4[v] = b;
    }
}


// ============================================================
// 5. OCCUPANCY-BASED GRID CONFIGURATION
// ============================================================

// Uses CUDA Occupancy API to estimate the maximum resident
// blocks per SM for the selected kernel and block size.
//
// GRID_WAVES controls how many resident-block waves we allow
// in the grid. This is a tuning parameter, not a guarantee
// of optimal performance.

template <typename Kernel>
unsigned int choose_grid(
    Kernel kernel,
    size_t workItems,
    int blockSize,
    int numSMs
) {
    if (workItems == 0)
        return 0;

    int activeBlocksPerSM = 0;

    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &activeBlocksPerSM,
        kernel,
        blockSize,
        0
    ));

    if (activeBlocksPerSM <= 0) {
        std::cerr << "No active blocks available.\n";
        std::exit(EXIT_FAILURE);
    }

    size_t occupancyGrid =
        static_cast<size_t>(numSMs)
        * activeBlocksPerSM
        * GRID_WAVES;

    // Overflow-safe ceiling division
    size_t requiredGrid =
        workItems / blockSize
        + (workItems % blockSize != 0);

    size_t selectedGrid =
        std::min(requiredGrid, occupancyGrid);

    // CUDA grid.x limit for modern CUDA devices.
    constexpr size_t MAX_GRID_X = 2147483647ULL;

    selectedGrid = std::min(selectedGrid, MAX_GRID_X);

    return static_cast<unsigned int>(selectedGrid);
}


// ============================================================
// 6. POINTER OVERLAP CHECK
// ============================================================

// __restrict__ pointers must not overlap in conflicting ways.
//
// This function checks whether two device memory ranges
// of equal length overlap.
//
// Pointer addresses are compared as integer addresses.
// This is a validation of the device virtual address ranges.

bool ranges_overlap(
    const void* ptrA,
    const void* ptrB,
    size_t bytes
) {
    uintptr_t a = reinterpret_cast<uintptr_t>(ptrA);
    uintptr_t b = reinterpret_cast<uintptr_t>(ptrB);

    if (a <= b)
        return (b - a) < bytes;

    return (a - b) < bytes;
}


// ============================================================
// 7. ALIGNMENT CHECK
// ============================================================

size_t alignment_offset_16(const void* ptr) {

    uintptr_t address =
        reinterpret_cast<uintptr_t>(ptr);

    return address % 16;
}


// ============================================================
// 8. TRANSFORMATION LAUNCHER
// ============================================================

void launch_transform(
    const float* d_input,
    float* d_output,
    size_t N
) {
    if (N == 0)
        return;

    if (d_input == nullptr || d_output == nullptr) {
        std::cerr << "Null device pointer.\n";
        std::exit(EXIT_FAILURE);
    }

    // Check byte-size multiplication.
    if (N > std::numeric_limits<size_t>::max() / sizeof(float)) {
        std::cerr << "Array size overflow.\n";
        std::exit(EXIT_FAILURE);
    }

    size_t bytes = N * sizeof(float);

    // --------------------------------------------------------
    // A. POINTER ALIASING VALIDATION
    // --------------------------------------------------------

    if (ranges_overlap(d_input, d_output, bytes)) {
        std::cerr
            << "ERROR: Input and output memory ranges overlap.\n"
            << "This violates the __restrict__ contract.\n";

        std::exit(EXIT_FAILURE);
    }

    // --------------------------------------------------------
    // B. GET GPU INFORMATION
    // --------------------------------------------------------

    int device = 0;

    CUDA_CHECK(cudaGetDevice(&device));

    int numSMs = 0;

    CUDA_CHECK(cudaDeviceGetAttribute(
        &numSMs,
        cudaDevAttrMultiProcessorCount,
        device
    ));

    // --------------------------------------------------------
    // C. CHECK ALIGNMENT
    // --------------------------------------------------------

    size_t inputMod =
        alignment_offset_16(d_input);

    size_t outputMod =
        alignment_offset_16(d_output);

    std::cout << "\n========== CUDA CONFIGURATION ==========\n";

    std::cout << "Array Size: " << N << "\n";
    std::cout << "Block Size: " << BLOCK_SIZE << "\n";
    std::cout << "SM Count: " << numSMs << "\n";

    std::cout << "Input Address Mod 16: "
              << inputMod << "\n";

    std::cout << "Output Address Mod 16: "
              << outputMod << "\n";

    // Both pointers must have the same offset modulo 16.
    // Otherwise, a common scalar prefix cannot align both.
    //
    // cudaMalloc normally provides 16-byte alignment.
    // Different pointer offsets may break this condition.

    if (inputMod != outputMod) {

        std::cout
            << "\nAlignment mismatch.\n"
            << "Using scalar fallback.\n";

        unsigned int grid = choose_grid(
            scalar_transform,
            N,
            BLOCK_SIZE,
            numSMs
        );

        scalar_transform<<<grid, BLOCK_SIZE>>>(
            d_input,
            d_output,
            0,
            N
        );

        CUDA_CHECK(cudaGetLastError());

        return;
    }

    // --------------------------------------------------------
    // D. CALCULATE SCALAR PREFIX
    // --------------------------------------------------------

    // Each float occupies 4 bytes.
    // Move forward until both pointers reach a 16-byte boundary.

    size_t prefix =
        ((16 - inputMod) % 16) / sizeof(float);

    // Safety: prefix cannot exceed N.
    prefix = std::min(prefix, N);

    // --------------------------------------------------------
    // E. CALCULATE VECTORIZED BODY
    // --------------------------------------------------------

    size_t remaining = N - prefix;

    size_t vectorCount = remaining / 4;

    size_t vectorElements = vectorCount * 4;

    // --------------------------------------------------------
    // F. CALCULATE TAIL
    // --------------------------------------------------------

    size_t vectorEnd = prefix + vectorElements;

    size_t tailCount = N - vectorEnd;

    std::cout << "\n========== MEMORY LAYOUT ==========\n";

    std::cout << "Prefix Elements: " << prefix << "\n";
    std::cout << "Vector Count: " << vectorCount << "\n";
    std::cout << "Vectorized Elements: "
              << vectorElements << "\n";

    std::cout << "Tail Elements: " << tailCount << "\n";

    // --------------------------------------------------------
    // G. PREFIX PROCESSING
    // --------------------------------------------------------

    if (prefix > 0) {

        unsigned int grid = choose_grid(
            scalar_transform,
            prefix,
            BLOCK_SIZE,
            numSMs
        );

        scalar_transform<<<grid, BLOCK_SIZE>>>(
            d_input,
            d_output,
            0,
            prefix
        );

        CUDA_CHECK(cudaGetLastError());
    }

    // --------------------------------------------------------
    // H. VECTORIZED PROCESSING
    // --------------------------------------------------------

    if (vectorCount > 0) {

        // Shift both pointers by prefix elements.
        //
        // The host checked that both pointers have the same
        // modulo-16 offset, so this prefix aligns both.

        const float* alignedInput =
            d_input + prefix;

        float* alignedOutput =
            d_output + prefix;

        unsigned int grid = choose_grid(
            vector_transform,
            vectorCount,
            BLOCK_SIZE,
            numSMs
        );

        vector_transform<<<grid, BLOCK_SIZE>>>(
            alignedInput,
            alignedOutput,
            vectorCount
        );

        CUDA_CHECK(cudaGetLastError());
    }

    // --------------------------------------------------------
    // I. TAIL PROCESSING
    // --------------------------------------------------------

    if (tailCount > 0) {

        unsigned int grid = choose_grid(
            scalar_transform,
            tailCount,
            BLOCK_SIZE,
            numSMs
        );

        scalar_transform<<<grid, BLOCK_SIZE>>>(
            d_input,
            d_output,
            vectorEnd,
            N
        );

        CUDA_CHECK(cudaGetLastError());
    }
}


// ============================================================
// 9. CPU REFERENCE IMPLEMENTATION
// ============================================================

void cpu_transform(
    const std::vector<float>& input,
    std::vector<float>& output
) {
    for (size_t i = 0; i < input.size(); i++) {
        output[i] = input[i] * 2.0f + 5.0f;
    }
}


// ============================================================
// 10. CORRECTNESS VALIDATION
// ============================================================

bool validate_results(
    const std::vector<float>& actual,
    const std::vector<float>& expected
) {
    if (actual.size() != expected.size())
        return false;

    for (size_t i = 0; i < actual.size(); i++) {

        float error =
            std::abs(actual[i] - expected[i]);

        if (error > 1e-5f) {

            std::cerr
                << "Mismatch at index " << i
                << " | Actual: " << actual[i]
                << " | Expected: " << expected[i]
                << "\n";

            return false;
        }
    }

    return true;
}


// ============================================================
// 11. BENCHMARKING WITH CUDA EVENTS
// ============================================================

float benchmark_transform(
    const float* d_input,
    float* d_output,
    size_t N,
    int iterations
) {
    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm-up
    launch_transform(d_input, d_output, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < iterations; i++) {
        launch_transform(d_input, d_output, N);
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float totalMs = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &totalMs,
        start,
        stop
    ));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return totalMs / iterations;
}


// ============================================================
// 12. MAIN
// ============================================================

int main() {

    // Test size deliberately not divisible by 4.
    // This exercises Tail Handling.
    const size_t N = 1'000'003;

    const size_t bytes = N * sizeof(float);

    const int iterations = 100;

    // --------------------------------------------------------
    // A. HOST MEMORY
    // --------------------------------------------------------

    std::vector<float> h_input(N);
    std::vector<float> h_output(N);
    std::vector<float> h_reference(N);

    for (size_t i = 0; i < N; i++) {
        h_input[i] = static_cast<float>(i % 1000);
    }

    // CPU reference
    cpu_transform(h_input, h_reference);

    // --------------------------------------------------------
    // B. DEVICE MEMORY
    // --------------------------------------------------------

    float* d_input = nullptr;
    float* d_output = nullptr;

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_input),
        bytes
    ));

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&d_output),
        bytes
    ));

    // --------------------------------------------------------
    // C. HOST TO DEVICE
    // --------------------------------------------------------

    CUDA_CHECK(cudaMemcpy(
        d_input,
        h_input.data(),
        bytes,
        cudaMemcpyHostToDevice
    ));

    // --------------------------------------------------------
    // D. KERNEL EXECUTION
    // --------------------------------------------------------

    launch_transform(
        d_input,
        d_output,
        N
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // --------------------------------------------------------
    // E. DEVICE TO HOST
    // --------------------------------------------------------

    CUDA_CHECK(cudaMemcpy(
        h_output.data(),
        d_output,
        bytes,
        cudaMemcpyDeviceToHost
    ));

    // --------------------------------------------------------
    // F. CORRECTNESS TEST
    // --------------------------------------------------------

    bool correct = validate_results(
        h_output,
        h_reference
    );

    std::cout << "\n========== CORRECTNESS ==========\n";

    std::cout << "Validation: "
              << (correct ? "PASSED" : "FAILED")
              << "\n";

    // --------------------------------------------------------
    // G. PERFORMANCE TEST
    // --------------------------------------------------------

    float averageMs = benchmark_transform(
        d_input,
        d_output,
        N,
        iterations
    );

    std::cout << "\n========== PERFORMANCE ==========\n";

    std::cout << "Average Kernel Pipeline Time: "
              << averageMs << " ms\n";

    // --------------------------------------------------------
    // H. CLEANUP
    // --------------------------------------------------------

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}

