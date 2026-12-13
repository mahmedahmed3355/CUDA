#include <iostream>
#include <vector>
#include <chrono>
#include <numeric>

using namespace std;
using namespace chrono;

void vector_add_cpu(
    const vector<float>& A,
    const vector<float>& B,
    vector<float>& C
) {
    const size_t N = A.size();

    for (size_t i = 0; i < N; ++i) {
        C[i] = A[i] + B[i];
    }
}

int main() {

    const size_t N = 1'000'000;

    vector<float> A(N);
    vector<float> B(N);
    vector<float> C(N);

    for (size_t i = 0; i < N; ++i) {
        A[i] = static_cast<float>(i);
        B[i] = static_cast<float>(i * 2);
    }

    // Warm-up
    vector_add_cpu(A, B, C);

    // Benchmark
    const int iterations = 100;

    auto start = high_resolution_clock::now();

    for (int i = 0; i < iterations; ++i) {
        vector_add_cpu(A, B, C);
    }

    auto end = high_resolution_clock::now();

    double total_ms =
        duration<double, milli>(end - start).count();

    double average_ms = total_ms / iterations;

    cout << "Vector Size: " << N << '\n';
    cout << "Iterations: " << iterations << '\n';
    cout << "Total Time: " << total_ms << " ms\n";
    cout << "Average Time: " << average_ms << " ms\n";

    cout << "Validation: " << C[100] << '\n';

    return 0;
}