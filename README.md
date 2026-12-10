# CUDA Linear Regression Benchmark

[![CUDA](https://img.shields.io/badge/CUDA-12.2%20%7C%20sm__75-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![C++](https://img.shields.io/badge/C%2B%2B-Native%20CUDA-00599C?style=flat-square&logo=cplusplus&logoColor=white)](src/cpp/linear_regression_cuda.cu)
[![Python](https://img.shields.io/badge/Python-Numba%20CUDA-3776AB?style=flat-square&logo=python&logoColor=white)](src/python/linear_regression_numba.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

A GPU-accelerated Machine Learning benchmark comparing **Native CUDA C++** and **Python Numba CUDA** against single-threaded CPU baselines for training **Linear Regression ($y = wx + b$)** via **Batch Gradient Descent** on **1,000,000 data samples**.

Designed to demonstrate low-level GPU systems engineering principles: heterogeneous host-device memory management, on-chip shared memory caching, warp-aware barrier synchronization, binary tree reduction, and race-condition-free atomic accumulation.

---

## Key Highlights

- **Dual GPU Implementations**: Identical parallel algorithm implemented in both **Native CUDA C++** (`nvcc -O3 -arch=sm_75`) and **Python Numba CUDA** (`@cuda.jit`).
- **On-Chip Shared Memory & Tree Reduction**: Reduces global DRAM contention by aggregating gradients across 256 threads per block in $O(\log M)$ steps inside `__shared__` memory before committing one `atomicAdd` per block.
- **Precision Benchmarking**: Separates pure kernel compute latency (`cudaEvent_t`) from end-to-end execution including PCIe Host-to-Device and Device-to-Host memory transfers.
- **Verified Numerical Parity**: Achieves identical parameter convergence ($w = 3.345021$, $b = 1.282904$, $\text{MSE} = 0.004645$) between CPU and GPU across 100 epochs with zero race conditions.

---

## Benchmark Results (NVIDIA Tesla T4 vs. Intel Xeon CPU)

### Test Environment
- **GPU**: NVIDIA Tesla T4 (16 GB GDDR6, 40 SMs, Compute Capability 7.5), CUDA `12.2` (`nvcc V12.2.140`), Driver `535.104.05`
- **CPU**: Intel(R) Xeon(R) CPU @ 2.20GHz
- **Workload**: $N = 1{,}000{,}000$ samples ($y = 3.5x + 1.2 + \mathcal{N}(0, 0.05^2)$), $100$ epochs, learning rate $\alpha = 0.2$, `256` threads/block (`3,907` blocks)

### Performance Comparison

| Implementation | Execution Mode | Compute Only (ms) | Total + PCIe I/O (ms) | Speedup | Time Saved | Final MSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Native C++** | Serial CPU | 149.98 | 149.98 | 1.00x (Baseline) | — | 0.004645 |
| **Native CUDA C++** | Parallel GPU (T4) | **13.68** | **16.96** | **11.0x** (Compute) | **90.9%** | 0.004645 |
| **Python NumPy** | Vectorized CPU | 970.42 | 970.42 | 1.00x (Baseline) | — | 0.004645 |
| **Python Numba CUDA** | Parallel GPU (T4) | — | **16.50** | **58.81x** (Total) | **98.3%** | 0.004645 |

### Visual Comparison

![Native CUDA C++ vs CPU Benchmark](assets/benchmark_comparison.png)

<details>
<summary>View Python Numba CUDA CLI Benchmark &amp; GPU Verification Output</summary>

![Python Numba CUDA Benchmark](assets/python_numba_benchmark.png)

![GPU Verification via nvidia-smi](assets/gpu_verification_nvidia_smi.png)

</details>

---

## Parallel Architecture & Algorithm

### Heterogeneous Execution Pipeline

```mermaid
flowchart LR
    H["Host CPU<br/>Generate 1M Samples (h_x, h_y)"] -->|cudaMemcpy HostToDevice| G["GPU Global Memory<br/>d_x, d_y, d_accum[3]"]
    G --> K["CUDA Kernel Grid<br/>3,907 Blocks × 256 Threads"]
    K --> S["On-Chip Shared Memory<br/>s_grad_w, s_grad_b, s_loss"]
    S -->|__syncthreads + Tree Reduction| A["Thread 0 per Block<br/>atomicAdd to d_accum"]
    A -->|cudaMemcpy DeviceToHost| U["Host CPU<br/>Update w, b & Record MSE"]
    U -->|Next Epoch| K
```

1. **Grid & Block Mapping**: Launches $\lceil 1{,}000{,}000 / 256 \rceil = 3{,}907$ blocks of $256$ threads (8 warps per block), mapping each sample $x_i, y_i$ to a dedicated thread `idx`.
2. **Per-Block Shared Memory**: Each thread writes its local partial gradient $((\hat{y}_i - y_i)x_i,\; \hat{y}_i - y_i)$ and squared error $(\hat{y}_i - y_i)^2$ into fast on-chip `__shared__` arrays.
3. **Tree-Based Parallel Reduction**: Using a halving stride (`128 -> 64 -> ... -> 1`) guarded by `__syncthreads()`, each block reduces 256 elements down to 1 partial sum in $8$ steps ($\mathcal{O}(\log M)$).
4. **Atomic Global Aggregation**: Only `tid == 0` from each block executes `atomicAdd` into `d_accum[0..2]`, eliminating inter-block race conditions and avoiding global atomic bottlenecks.

<details>
<summary>Architecture Diagrams (SIMT Execution Model &amp; Tree Reduction)</summary>

![CUDA SIMT Architecture](assets/cuda_simt_architecture.png)

![Shared Memory Tree Reduction](assets/shared_memory_tree_reduction.png)

</details>

---

## Repository Structure

```text
cuda-linear-regression-benchmark/
├── assets/
│   ├── benchmark_comparison.png         # Regression fit, latency comparison & MSE convergence
│   ├── cuda_simt_architecture.png       # Heterogeneous Host-Device & SIMT architecture diagram
│   ├── gpu_verification_nvidia_smi.png  # Tesla T4 & nvcc 12.2 verification output
│   ├── python_numba_benchmark.png       # Numba CUDA vs. NumPy benchmark CLI output
│   └── shared_memory_tree_reduction.png # Shared-memory binary tree reduction diagram
├── notebooks/
│   └── cuda_linear_regression_benchmark.ipynb  # End-to-end Google Colab notebook
├── src/
│   ├── cpp/
│   │   └── linear_regression_cuda.cu    # Native CUDA C++ implementation & CSV exporter
│   └── python/
│       ├── linear_regression_numba.py   # Standalone Python Numba CUDA benchmark CLI
│       └── plot_cpp_benchmark.py        # 3-panel matplotlib plotter for C++ CSV artifacts
├── .gitignore
├── LICENSE
├── Makefile
├── README.md
└── requirements.txt
```

---

## Quick Start

### Prerequisites
- NVIDIA GPU with CUDA Compute Capability $\ge 7.5$ (or adjust `ARCH` in `Makefile`, e.g., `sm_86` for RTX 30xx)
- NVIDIA CUDA Toolkit (`nvcc`) for C++
- Python 3.9+ with `numpy`, `numba`, `pandas`, and `matplotlib`

### 1. Run Native CUDA C++ Benchmark

```bash
# Compile with nvcc (-O3 -arch=sm_75) and execute
make run

# Override GPU architecture if needed (e.g., Ampere sm_86)
make run ARCH=sm_86

# Optional: generate comparison chart from exported CSVs
pip install -r requirements.txt
make plot
```

### 2. Run Python Numba CUDA Benchmark

```bash
pip install -r requirements.txt
python src/python/linear_regression_numba.py --samples 1000000 --epochs 100 --plot-out numba_benchmark.png
```

### 3. Run in Google Colab (No Local GPU Required)
Open [`notebooks/cuda_linear_regression_benchmark.ipynb`](notebooks/cuda_linear_regression_benchmark.ipynb) in Google Colab, select **Runtime -> Change runtime type -> T4 GPU**, and run all cells.

---

## Engineering Takeaways

- **PCIe Transfer Overhead Matters**: In the C++ CUDA run, pure GPU kernel execution across 100 epochs took `13.68 ms`, while memory allocation and Host-Device copies added `3.28 ms` (`16.96 ms` total). Keeping `d_x` and `d_y` resident on the GPU across epochs avoids repeated PCIe transfers of the 1M-element dataset.
- **Native C++ vs. Python Numba JIT**: Both GPU implementations converge to virtually identical GPU runtime (`13.68–16.96 ms` in C++ vs. `16.50 ms` in Numba after warm-up), proving that Numba's PTX compilation achieves near-native GPU performance once JIT overhead is isolated.
- **Why Shared Memory Reduction Beats Naive Atomics**: Calling `atomicAdd` from all $1{,}000{,}000$ threads directly into global memory would serialize memory writes. Per-block shared-memory reduction cuts global atomic operations by $256\times$ (down to $3{,}907$ updates per epoch).

---

## License

This project is licensed under the [MIT License](LICENSE).
