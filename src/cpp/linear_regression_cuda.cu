/*
 * ==============================================================================
 * CUDA Linear Regression Benchmark (Native CUDA C++ vs. Serial CPU)
 * ==============================================================================
 * Model        : Linear Regression (y = w * x + b) via Batch Gradient Descent
 * Architecture : Heterogeneous Computing (Host CPU + NVIDIA CUDA Device GPU)
 * Target GPU   : NVIDIA Tesla T4 / Compute Capability >= 7.5
 * Author       : Hayqal Husein Alhabsyi (KyuraNyx)
 * License      : MIT
 * ==============================================================================
 * Overview:
 * Trains a Linear Regression model on 1,000,000 synthetic data points using
 * Batch Gradient Descent across 100 epochs, comparing:
 *   1. Serial CPU execution (single-threaded C++)
 *   2. Parallel GPU execution (NVIDIA CUDA C++)
 *
 * Key CUDA optimizations applied:
 *   - 1D Grid & Block thread mapping (256 threads/block = 8 warps)
 *   - Explicit heterogeneous memory management (cudaMalloc, cudaMemcpy, cudaFree)
 *   - On-chip Shared Memory (__shared__) for fast per-block accumulation
 *   - Barrier synchronization (__syncthreads) to prevent race conditions
 *   - Binary Tree Reduction O(log M) inside each thread block
 *   - Global aggregation via atomicAdd()
 *   - Precision timing using cudaEvent_t (compute-only vs. total with PCIe I/O)
 * ==============================================================================
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <random>
#include <cuda_runtime.h>

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
}

// 256 threads per block (8 warps) balances occupancy and shared memory usage.
#define THREADS_PER_BLOCK 256

/**
 * CUDA Kernel: Computes per-sample gradients and squared error, performs
 * shared-memory tree reduction per block, and atomically updates global accumulators.
 * d_accum layout: [0] = sum(dL/dw), [1] = sum(dL/db), [2] = sum(squared_error)
 */
__global__ void compute_gradients_kernel(
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    float* __restrict__ d_accum,
    float w,
    float b,
    int n
) {
    __shared__ float s_grad_w[THREADS_PER_BLOCK];
    __shared__ float s_grad_b[THREADS_PER_BLOCK];
    __shared__ float s_loss[THREADS_PER_BLOCK];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float local_gw = 0.0f;
    float local_gb = 0.0f;
    float local_loss = 0.0f;

    if (idx < n) {
        float x_val = d_x[idx];
        float y_val = d_y[idx];
        float y_pred = w * x_val + b;
        float err = y_pred - y_val;

        local_gw = err * x_val;
        local_gb = err;
        local_loss = err * err;
    }

    s_grad_w[tid] = local_gw;
    s_grad_b[tid] = local_gb;
    s_loss[tid] = local_loss;

    // Ensure all threads finish writing to shared memory before reduction.
    __syncthreads();

    // Parallel tree reduction in shared memory: O(log M) steps.
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_grad_w[tid] += s_grad_w[tid + stride];
            s_grad_b[tid] += s_grad_b[tid + stride];
            s_loss[tid] += s_loss[tid + stride];
        }
        __syncthreads();
    }

    // One thread per block commits the block's partial sum to global memory.
    if (tid == 0) {
        atomicAdd(&d_accum[0], s_grad_w[0]);
        atomicAdd(&d_accum[1], s_grad_b[0]);
        atomicAdd(&d_accum[2], s_loss[0]);
    }
}

/**
 * Serial CPU baseline implementing identical Batch Gradient Descent updates.
 */
void train_cpu_serial(
    const float* h_x,
    const float* h_y,
    int n,
    int epochs,
    float lr,
    float& final_w,
    float& final_b,
    std::vector<float>& cpu_loss_history
) {
    float w = 0.0f;
    float b = 0.0f;

    for (int epoch = 0; epoch < epochs; ++epoch) {
        float sum_grad_w = 0.0f;
        float sum_grad_b = 0.0f;
        float sum_loss = 0.0f;

        for (int i = 0; i < n; ++i) {
            float y_pred = w * h_x[i] + b;
            float err = y_pred - h_y[i];
            sum_grad_w += err * h_x[i];
            sum_grad_b += err;
            sum_loss += err * err;
        }

        w -= lr * (2.0f / n) * sum_grad_w;
        b -= lr * (2.0f / n) * sum_grad_b;

        cpu_loss_history.push_back(sum_loss / n);
    }

    final_w = w;
    final_b = b;
}

int main() {
    std::cout << "======================================================================================" << std::endl;
    std::cout << "      CUDA LINEAR REGRESSION BENCHMARK: SERIAL CPU VS. NVIDIA CUDA C++                " << std::endl;
    std::cout << "      Optimizer: Batch Gradient Descent | Loss: Mean Squared Error (MSE)              " << std::endl;
    std::cout << "======================================================================================" << std::endl;

    const int N = 1000000;      // 1M synthetic samples
    const int EPOCHS = 100;     // Training iterations
    const float LR = 0.2f;      // Learning rate
    const float TRUE_W = 3.5f;  // Ground-truth slope
    const float TRUE_B = 1.2f;  // Ground-truth intercept

    std::cout << "[Training Configuration]" << std::endl;
    std::cout << "  Dataset Size (N)       : " << N << std::endl;
    std::cout << "  Epochs                 : " << EPOCHS << std::endl;
    std::cout << "  Learning Rate (alpha)  : " << LR << std::endl;
    std::cout << "  Ground-Truth Params    : w = " << TRUE_W << ", b = " << TRUE_B << std::endl;
    std::cout << "--------------------------------------------------------------------------------------" << std::endl;

    // 1. Synthetic dataset generation on Host CPU
    std::cout << "[1/4] Generating synthetic dataset (N = " << N << ")..." << std::endl;
    std::vector<float> h_x(N);
    std::vector<float> h_y(N);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist_x(0.0f, 1.0f);
    std::normal_distribution<float> dist_noise(0.0f, 0.05f);

    for (int i = 0; i < N; ++i) {
        float x_val = dist_x(rng);
        float noise = dist_noise(rng);
        h_x[i] = x_val;
        h_y[i] = TRUE_W * x_val + TRUE_B + noise;
    }

    // 2. Serial CPU benchmark
    std::cout << "[2/4] Running Serial CPU baseline..." << std::endl;
    float cpu_w = 0.0f, cpu_b = 0.0f;
    std::vector<float> cpu_loss_history;
    cpu_loss_history.reserve(EPOCHS);

    auto cpu_start = std::chrono::high_resolution_clock::now();
    train_cpu_serial(h_x.data(), h_y.data(), N, EPOCHS, LR, cpu_w, cpu_b, cpu_loss_history);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    double cpu_duration_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();

    std::cout << "  -> CPU finished in     : " << std::fixed << std::setprecision(2)
              << cpu_duration_ms << " ms" << std::endl;

    // 3. Parallel GPU CUDA benchmark
    std::cout << "[3/4] Running Parallel GPU CUDA training..." << std::endl;

    cudaEvent_t start_total, stop_total;
    cudaEvent_t start_compute, stop_compute;
    CHECK_CUDA(cudaEventCreate(&start_total));
    CHECK_CUDA(cudaEventCreate(&stop_total));
    CHECK_CUDA(cudaEventCreate(&start_compute));
    CHECK_CUDA(cudaEventCreate(&stop_compute));

    CHECK_CUDA(cudaEventRecord(start_total));

    size_t bytes_data = N * sizeof(float);
    size_t bytes_accum = 3 * sizeof(float);

    float* d_x = nullptr;
    float* d_y = nullptr;
    float* d_accum = nullptr;

    CHECK_CUDA(cudaMalloc((void**)&d_x, bytes_data));
    CHECK_CUDA(cudaMalloc((void**)&d_y, bytes_data));
    CHECK_CUDA(cudaMalloc((void**)&d_accum, bytes_accum));

    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), bytes_data, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_y, h_y.data(), bytes_data, cudaMemcpyHostToDevice));

    int num_blocks = (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    float gpu_w = 0.0f;
    float gpu_b = 0.0f;
    std::vector<float> gpu_loss_history(EPOCHS);
    float h_accum[3];

    CHECK_CUDA(cudaEventRecord(start_compute));

    for (int epoch = 0; epoch < EPOCHS; ++epoch) {
        CHECK_CUDA(cudaMemset(d_accum, 0, bytes_accum));

        compute_gradients_kernel<<<num_blocks, THREADS_PER_BLOCK>>>(
            d_x, d_y, d_accum, gpu_w, gpu_b, N
        );
        CHECK_CUDA(cudaGetLastError());

        CHECK_CUDA(cudaMemcpy(h_accum, d_accum, bytes_accum, cudaMemcpyDeviceToHost));

        float sum_gw = h_accum[0];
        float sum_gb = h_accum[1];
        float sum_loss = h_accum[2];

        gpu_w -= LR * (2.0f / N) * sum_gw;
        gpu_b -= LR * (2.0f / N) * sum_gb;
        gpu_loss_history[epoch] = sum_loss / N;
    }

    CHECK_CUDA(cudaEventRecord(stop_compute));
    CHECK_CUDA(cudaEventSynchronize(stop_compute));

    CHECK_CUDA(cudaEventRecord(stop_total));
    CHECK_CUDA(cudaEventSynchronize(stop_total));

    float gpu_compute_time_ms = 0.0f;
    float gpu_total_time_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&gpu_compute_time_ms, start_compute, stop_compute));
    CHECK_CUDA(cudaEventElapsedTime(&gpu_total_time_ms, start_total, stop_total));

    std::cout << "  -> GPU finished in     : " << std::fixed << std::setprecision(2)
              << gpu_compute_time_ms << " ms (Compute) / " << gpu_total_time_ms << " ms (Total)" << std::endl;

    // 4. Comparative analysis and numerical equivalence verification
    std::cout << "\n[4/4] Comparing CPU vs. GPU performance..." << std::endl;
    double speedup_compute = cpu_duration_ms / (double)gpu_compute_time_ms;
    double speedup_total = cpu_duration_ms / (double)gpu_total_time_ms;
    double time_saved_compute = cpu_duration_ms - (double)gpu_compute_time_ms;
    double time_saved_pct = (time_saved_compute / cpu_duration_ms) * 100.0;
    double cpu_throughput = ((double)N * EPOCHS) / (cpu_duration_ms / 1000.0) / 1e6;
    double gpu_throughput = ((double)N * EPOCHS) / ((double)gpu_compute_time_ms / 1000.0) / 1e6;

    float diff_w = std::abs(cpu_w - gpu_w);
    float diff_b = std::abs(cpu_b - gpu_b);
    float diff_loss = std::abs(cpu_loss_history.back() - gpu_loss_history.back());

    std::cout << "\n======================================================================================" << std::endl;
    std::cout << "             BENCHMARK SUMMARY: SERIAL CPU VS. PARALLEL GPU (CUDA C++)                " << std::endl;
    std::cout << "======================================================================================" << std::endl;
    std::cout << std::left << std::setw(36) << "Metric" << " | "
              << std::setw(15) << "CPU (Serial)" << " | "
              << std::setw(15) << "GPU (CUDA)" << " | "
              << std::setw(22) << "Comparison / Speedup" << std::endl;
    std::cout << "--------------------------------------------------------------------------------------" << std::endl;
    std::cout << std::left << std::setw(36) << "Compute-Only Time" << " | "
              << std::right << std::setw(12) << std::fixed << std::setprecision(2) << cpu_duration_ms << " ms | "
              << std::setw(12) << gpu_compute_time_ms << " ms | "
              << std::setw(9) << speedup_compute << "x Faster" << std::endl;
    std::cout << std::left << std::setw(36) << "Total Time (incl. PCIe I/O)" << " | "
              << std::right << std::setw(12) << cpu_duration_ms << " ms | "
              << std::setw(12) << gpu_total_time_ms << " ms | "
              << std::setw(9) << speedup_total << "x Faster" << std::endl;
    std::cout << std::left << std::setw(36) << "Time Saved (Compute)" << " | "
              << std::right << std::setw(12) << "0.00 ms (0%)" << "   | "
              << std::setw(9) << time_saved_compute << " ms | "
              << "Saved " << std::fixed << std::setprecision(1) << time_saved_pct << "%" << std::endl;
    std::cout << std::left << std::setw(36) << "Throughput (M samples/sec)" << " | "
              << std::right << std::setw(12) << std::fixed << std::setprecision(2) << cpu_throughput << "    | "
              << std::setw(12) << gpu_throughput << "    | "
              << std::setw(9) << speedup_compute << "x Throughput" << std::endl;
    std::cout << "--------------------------------------------------------------------------------------" << std::endl;
    std::cout << std::left << std::setw(36) << "Estimated Weight (w)" << " | "
              << std::right << std::setw(15) << std::fixed << std::setprecision(4) << cpu_w << " | "
              << std::setw(15) << gpu_w << " | "
              << "Diff: " << std::scientific << std::setprecision(2) << diff_w << std::endl;
    std::cout << std::left << std::setw(36) << "Estimated Bias (b)" << " | "
              << std::right << std::setw(15) << std::fixed << std::setprecision(4) << cpu_b << " | "
              << std::setw(15) << gpu_b << " | "
              << "Diff: " << std::scientific << std::setprecision(2) << diff_b << std::endl;
    std::cout << std::left << std::setw(36) << "Final MSE Loss" << " | "
              << std::right << std::setw(15) << std::fixed << std::setprecision(6) << cpu_loss_history.back() << " | "
              << std::setw(15) << gpu_loss_history.back() << " | "
              << "Diff: " << std::scientific << std::setprecision(2) << diff_loss << std::endl;
    std::cout << "======================================================================================" << std::endl;
    std::cout << "SUMMARY:" << std::endl;
    std::cout << "1. Compute Speedup     : " << std::fixed << std::setprecision(2) << speedup_compute << "x faster than serial CPU." << std::endl;
    std::cout << "2. End-to-End Speedup  : " << speedup_total << "x faster (including Host<->Device transfers)." << std::endl;
    std::cout << "3. Time Reduction      : " << std::fixed << std::setprecision(1) << time_saved_pct << "% execution time saved." << std::endl;
    std::cout << "4. Numerical Parity    : "
              << ((diff_w < 1e-3 && diff_b < 1e-3) ? "[PASS] CPU and GPU converged to matching parameters." : "[CHECK] Divergence detected.")
              << std::endl;
    std::cout << "======================================================================================\n" << std::endl;

    // 5. Export benchmark artifacts for downstream plotting
    std::ofstream out_summary("benchmark_summary.csv");
    if (out_summary.is_open()) {
        out_summary << "metric,cpu,gpu_compute,gpu_total,speedup_compute,speedup_total,time_saved_pct\n";
        out_summary << "time_ms," << cpu_duration_ms << "," << gpu_compute_time_ms << ","
                    << gpu_total_time_ms << "," << speedup_compute << "," << speedup_total << ","
                    << time_saved_pct << "\n";
        out_summary << "w," << cpu_w << "," << gpu_w << "," << gpu_w << ",0,0,0\n";
        out_summary << "b," << cpu_b << "," << gpu_b << "," << gpu_b << ",0,0,0\n";
        out_summary << "final_loss," << cpu_loss_history.back() << ","
                    << gpu_loss_history.back() << "," << gpu_loss_history.back() << ",0,0,0\n";
        out_summary.close();
    }

    std::ofstream out_loss("loss_history.csv");
    if (out_loss.is_open()) {
        out_loss << "epoch,cpu_loss,gpu_loss\n";
        for (int e = 0; e < EPOCHS; ++e) {
            out_loss << (e + 1) << "," << cpu_loss_history[e] << "," << gpu_loss_history[e] << "\n";
        }
        out_loss.close();
    }

    std::ofstream out_samples("regression_samples.csv");
    if (out_samples.is_open()) {
        out_samples << "x,y_actual,y_pred_gpu\n";
        int step = N / 1000;
        for (int i = 0; i < N; i += step) {
            float pred = gpu_w * h_x[i] + gpu_b;
            out_samples << h_x[i] << "," << h_y[i] << "," << pred << "\n";
        }
        out_samples.close();
    }

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y));
    CHECK_CUDA(cudaFree(d_accum));
    CHECK_CUDA(cudaEventDestroy(start_total));
    CHECK_CUDA(cudaEventDestroy(stop_total));
    CHECK_CUDA(cudaEventDestroy(start_compute));
    CHECK_CUDA(cudaEventDestroy(stop_compute));

    return 0;
}
