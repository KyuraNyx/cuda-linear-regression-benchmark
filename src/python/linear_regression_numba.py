"""
Python Numba CUDA Linear Regression Benchmark (NumPy CPU vs. Numba CUDA GPU).

Trains y = w*x + b via Batch Gradient Descent on 1,000,000 synthetic samples,
using shared-memory tree reduction and atomic operations on CUDA devices.
"""

import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from numba import cuda, float32

THREADS_PER_BLOCK = 256


@cuda.jit
def compute_gradients_kernel(d_x, d_y, d_accum, w, b, n):
    """Compute gradients and squared error per block with shared-memory tree reduction."""
    s_gw = cuda.shared.array(256, dtype=float32)
    s_gb = cuda.shared.array(256, dtype=float32)
    s_loss = cuda.shared.array(256, dtype=float32)

    tid = cuda.threadIdx.x
    idx = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x

    local_gw = 0.0
    local_gb = 0.0
    local_loss = 0.0

    if idx < n:
        x_val = d_x[idx]
        y_val = d_y[idx]
        y_pred = w * x_val + b
        err = y_pred - y_val
        local_gw = err * x_val
        local_gb = err
        local_loss = err * err

    s_gw[tid] = local_gw
    s_gb[tid] = local_gb
    s_loss[tid] = local_loss

    cuda.syncthreads()

    stride = 128
    while stride > 0:
        if tid < stride:
            s_gw[tid] += s_gw[tid + stride]
            s_gb[tid] += s_gb[tid + stride]
            s_loss[tid] += s_loss[tid + stride]
        cuda.syncthreads()
        stride //= 2

    if tid == 0:
        cuda.atomic.add(d_accum, 0, s_gw[0])
        cuda.atomic.add(d_accum, 1, s_gb[0])
        cuda.atomic.add(d_accum, 2, s_loss[0])


def train_cpu_serial(x: np.ndarray, y: np.ndarray, epochs: int, lr: float):
    """Train Linear Regression on CPU using vectorized NumPy operations."""
    n = len(x)
    w = 0.0
    b = 0.0
    loss_history = []

    for _ in range(epochs):
        y_pred = w * x + b
        err = y_pred - y
        grad_w = (2.0 / n) * np.sum(err * x)
        grad_b = (2.0 / n) * np.sum(err)
        loss = np.mean(err ** 2)

        w -= lr * grad_w
        b -= lr * grad_b
        loss_history.append(float(loss))

    return w, b, loss_history


def train_gpu_cuda(h_x: np.ndarray, h_y: np.ndarray, epochs: int, lr: float):
    """Train Linear Regression on GPU using Numba CUDA with JIT warm-up."""
    n = len(h_x)
    blocks_per_grid = (n + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK

    # Warm up Numba JIT compilation so compile latency is excluded from benchmark timing.
    d_dummy_x = cuda.device_array(256, dtype=np.float32)
    d_dummy_y = cuda.device_array(256, dtype=np.float32)
    d_dummy_acc = cuda.device_array(3, dtype=np.float32)
    compute_gradients_kernel[1, 256](d_dummy_x, d_dummy_y, d_dummy_acc, 0.0, 0.0, 256)
    cuda.synchronize()

    t_total_start = time.perf_counter()

    d_x = cuda.to_device(h_x)
    d_y = cuda.to_device(h_y)
    d_accum = cuda.device_array(3, dtype=np.float32)

    w = 0.0
    b = 0.0
    loss_history = []
    h_zeros = np.zeros(3, dtype=np.float32)

    start_event = cuda.event(timing=True)
    stop_event = cuda.event(timing=True)

    start_event.record()

    for _ in range(epochs):
        d_accum.copy_to_device(h_zeros)
        compute_gradients_kernel[blocks_per_grid, THREADS_PER_BLOCK](d_x, d_y, d_accum, w, b, n)
        h_accum = d_accum.copy_to_host()

        sum_gw = h_accum[0]
        sum_gb = h_accum[1]
        sum_loss = h_accum[2]

        w -= lr * (2.0 / n) * sum_gw
        b -= lr * (2.0 / n) * sum_gb
        loss_history.append(float(sum_loss / n))

    stop_event.record()
    stop_event.synchronize()

    t_total_end = time.perf_counter()

    gpu_compute_time_ms = cuda.event_elapsed_time(start_event, stop_event)
    gpu_total_time_ms = (t_total_end - t_total_start) * 1000.0

    return w, b, loss_history, gpu_compute_time_ms, gpu_total_time_ms


def save_comparison_plot(
    h_x, h_y, gpu_w, gpu_b, cpu_time_ms, gpu_compute_ms, gpu_total_ms,
    cpu_loss_hist, gpu_loss_hist, output_path: str
):
    """Generate and save a 3-panel regression fit, latency, and MSE convergence chart."""
    speedup_compute = cpu_time_ms / gpu_compute_ms
    time_saved_pct = ((cpu_time_ms - gpu_compute_ms) / cpu_time_ms) * 100.0

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig = plt.figure(figsize=(18, 5))

    ax1 = fig.add_subplot(1, 3, 1)
    sample_indices = np.linspace(0, len(h_x) - 1, 1000, dtype=int)
    ax1.scatter(h_x[sample_indices], h_y[sample_indices], alpha=0.3, color="dodgerblue", s=15,
                label=f"Samples (N={len(h_x):,})")
    x_line = np.linspace(0, 1, 100)
    ax1.plot(x_line, gpu_w * x_line + gpu_b, color="crimson", linewidth=2.5,
             label="GPU Regression Fit (y = w*x + b)")
    ax1.set_title("Linear Regression Model Fit", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Feature X", fontsize=10)
    ax1.set_ylabel("Target Y", fontsize=10)
    ax1.legend(loc="upper left", frameon=True)

    ax2 = fig.add_subplot(1, 3, 2)
    categories = ["CPU (NumPy)", "GPU CUDA\n(Compute Only)", "GPU CUDA\n(Total + I/O)"]
    times = [cpu_time_ms, gpu_compute_ms, gpu_total_ms]
    colors = ["tomato", "mediumseagreen", "royalblue"]
    bars = ax2.bar(categories, times, color=colors, width=0.55, edgecolor="black", linewidth=1)
    ax2.set_ylabel("Execution Time (ms)", fontsize=10)
    ax2.set_title(f"CPU vs. GPU Execution Time (Speedup: {speedup_compute:.1f}x)", fontsize=12, fontweight="bold")
    for bar in bars:
        h = bar.get_height()
        ax2.annotate(f"{h:.2f} ms", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                     fontweight="bold", fontsize=10)
    ax2.text(0.5, 0.90, f"GPU Compute Time Saved: {time_saved_pct:.1f}%",
             transform=ax2.transAxes, ha="center", fontsize=9, fontweight="bold",
             color="darkgreen", bbox=dict(boxstyle="round,pad=0.3", facecolor="honeydew",
                                          edgecolor="mediumseagreen", alpha=0.8))

    ax3 = fig.add_subplot(1, 3, 3)
    epochs_range = list(range(1, len(cpu_loss_hist) + 1))
    ax3.plot(epochs_range, cpu_loss_hist, label="CPU Loss", color="tomato", linestyle="--", linewidth=2)
    ax3.plot(epochs_range, gpu_loss_hist, label="GPU CUDA Loss", color="mediumseagreen", linewidth=2)
    ax3.set_title("MSE Loss Convergence Curve", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Epoch", fontsize=10)
    ax3.set_ylabel("Mean Squared Error (MSE)", fontsize=10)
    ax3.legend(frameon=True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f"Saved comparison chart to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark Linear Regression on CPU vs. Numba CUDA GPU.")
    parser.add_argument("--samples", type=int, default=1_000_000, help="Number of synthetic samples (default: 1,000,000)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs (default: 100)")
    parser.add_argument("--lr", type=float, default=0.2, help="Learning rate (default: 0.2)")
    parser.add_argument("--plot-out", type=str, default=None, help="Optional path to save benchmark plot PNG")
    args = parser.parse_args()

    if not cuda.is_available():
        raise RuntimeError("No CUDA-capable GPU detected. Ensure NVIDIA drivers and CUDA runtime are available.")

    true_w, true_b = 3.5, 1.2
    print(f"Dataset Size (N) : {args.samples:,}")
    print(f"Epochs           : {args.epochs}")
    print(f"Learning Rate    : {args.lr}")
    print(f"Target Params    : w = {true_w}, b = {true_b}")
    print("-" * 86)

    np.random.seed(42)
    h_x = np.random.uniform(0.0, 1.0, args.samples).astype(np.float32)
    noise = np.random.normal(0.0, 0.05, args.samples).astype(np.float32)
    h_y = (true_w * h_x + true_b + noise).astype(np.float32)

    cpu_start = time.perf_counter()
    cpu_w, cpu_b, cpu_loss_hist = train_cpu_serial(h_x, h_y, args.epochs, args.lr)
    cpu_time_ms = (time.perf_counter() - cpu_start) * 1000.0

    gpu_w, gpu_b, gpu_loss_hist, gpu_compute_ms, gpu_total_ms = train_gpu_cuda(h_x, h_y, args.epochs, args.lr)

    speedup_compute = cpu_time_ms / gpu_compute_ms
    speedup_total = cpu_time_ms / gpu_total_ms
    time_saved_ms = cpu_time_ms - gpu_compute_ms
    time_saved_pct = (time_saved_ms / cpu_time_ms) * 100.0
    diff_w = abs(cpu_w - gpu_w)
    diff_b = abs(cpu_b - gpu_b)
    diff_loss = abs(cpu_loss_hist[-1] - gpu_loss_hist[-1])
    cpu_throughput = (args.samples * args.epochs) / (cpu_time_ms / 1000.0) / 1e6
    gpu_throughput = (args.samples * args.epochs) / (gpu_compute_ms / 1000.0) / 1e6

    print("=" * 86)
    print("        BENCHMARK SUMMARY: NUMPY CPU VS. PYTHON NUMBA CUDA (GPU)")
    print("=" * 86)
    print(f"{'Metric':<35} | {'CPU (NumPy)':<14} | {'GPU (Numba)':<14} | {'Comparison / Speedup':<18}")
    print("-" * 86)
    print(f"{'Compute-Only Time':<35} | {cpu_time_ms:>10.2f} ms | {gpu_compute_ms:>10.2f} ms | {speedup_compute:>7.2f}x Faster")
    print(f"{'Total Time (incl. PCIe I/O)':<35} | {cpu_time_ms:>10.2f} ms | {gpu_total_ms:>10.2f} ms | {speedup_total:>7.2f}x Faster")
    print(f"{'Time Saved (Compute)':<35} | {'0.00 ms (0%)':<14} | {time_saved_ms:>7.2f} ms    | Saved {time_saved_pct:.1f}%")
    print(f"{'Throughput (M samples/sec)':<35} | {cpu_throughput:>10.2f}    | {gpu_throughput:>10.2f}    | {speedup_compute:>7.2f}x Throughput")
    print("-" * 86)
    print(f"{'Estimated Weight (w)':<35} | {cpu_w:>14.4f} | {gpu_w:>14.4f} | Diff: {diff_w:.2e}")
    print(f"{'Estimated Bias (b)':<35} | {cpu_b:>14.4f} | {gpu_b:>14.4f} | Diff: {diff_b:.2e}")
    print(f"{'Final MSE Loss':<35} | {cpu_loss_hist[-1]:>14.6f} | {gpu_loss_hist[-1]:>14.6f} | Diff: {diff_loss:.2e}")
    print("=" * 86)

    if args.plot_out:
        save_comparison_plot(
            h_x, h_y, gpu_w, gpu_b, cpu_time_ms, gpu_compute_ms, gpu_total_ms,
            cpu_loss_hist, gpu_loss_hist, args.plot_out
        )


if __name__ == "__main__":
    main()
