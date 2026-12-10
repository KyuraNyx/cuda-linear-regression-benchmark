"""
Visualize CSV benchmark artifacts exported by the Native CUDA C++ executable.
"""

import argparse
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Plot C++ CUDA Linear Regression benchmark CSVs.")
    parser.add_argument("--samples-csv", default="regression_samples.csv")
    parser.add_argument("--summary-csv", default="benchmark_summary.csv")
    parser.add_argument("--loss-csv", default="loss_history.csv")
    parser.add_argument("--out", default="cpp_benchmark_visualization.png")
    args = parser.parse_args()

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig = plt.figure(figsize=(18, 5))

    ax1 = fig.add_subplot(1, 3, 1)
    df_samples = pd.read_csv(args.samples_csv)
    ax1.scatter(df_samples["x"], df_samples["y_actual"], alpha=0.3, color="#4A90E2", s=15,
                label="Actual Samples (Subsampled)")
    df_sorted = df_samples.sort_values(by="x")
    ax1.plot(df_sorted["x"], df_sorted["y_pred_gpu"], color="#D0021B", linewidth=2.5,
             label="GPU Regression Fit (y = w*x + b)")
    ax1.set_title("Linear Regression Model Fit", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Feature X", fontsize=10)
    ax1.set_ylabel("Target Y", fontsize=10)
    ax1.legend(loc="upper left", frameon=True)

    ax2 = fig.add_subplot(1, 3, 2)
    df_summary = pd.read_csv(args.summary_csv)
    cpu_time = df_summary.loc[df_summary["metric"] == "time_ms", "cpu"].values[0]
    gpu_compute = df_summary.loc[df_summary["metric"] == "time_ms", "gpu_compute"].values[0]
    gpu_total = df_summary.loc[df_summary["metric"] == "time_ms", "gpu_total"].values[0]
    speedup = df_summary.loc[df_summary["metric"] == "time_ms", "speedup_compute"].values[0]
    time_saved_pct = ((cpu_time - gpu_compute) / cpu_time) * 100.0

    categories = ["CPU (Serial)", "GPU CUDA\n(Compute Only)", "GPU CUDA\n(Total + I/O)"]
    times = [cpu_time, gpu_compute, gpu_total]
    colors = ["#E74C3C", "#2ECC71", "#3498DB"]
    bars = ax2.bar(categories, times, color=colors, width=0.55, edgecolor="black", linewidth=1)
    ax2.set_ylabel("Execution Time (ms)", fontsize=10)
    ax2.set_title(f"CPU vs. GPU Execution Time (Speedup: {speedup:.1f}x)", fontsize=12, fontweight="bold")
    for bar in bars:
        h = bar.get_height()
        ax2.annotate(f"{h:.2f} ms", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                     fontweight="bold", fontsize=10)
    ax2.text(0.5, 0.90, f"GPU Compute Time Saved: {time_saved_pct:.1f}%",
             transform=ax2.transAxes, ha="center", fontsize=9, fontweight="bold",
             color="#1E8449", bbox=dict(boxstyle="round,pad=0.3", facecolor="#D5F5E3",
                                        edgecolor="#2ECC71", alpha=0.8))

    ax3 = fig.add_subplot(1, 3, 3)
    df_loss = pd.read_csv(args.loss_csv)
    ax3.plot(df_loss["epoch"], df_loss["cpu_loss"], label="CPU Loss", color="#E74C3C", linestyle="--", linewidth=2)
    ax3.plot(df_loss["epoch"], df_loss["gpu_loss"], label="GPU CUDA Loss", color="#2ECC71", linewidth=2)
    ax3.set_title("MSE Loss Convergence Curve", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Epoch", fontsize=10)
    ax3.set_ylabel("Mean Squared Error (MSE)", fontsize=10)
    ax3.legend(frameon=True)

    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print(f"Saved plot to: {args.out}")


if __name__ == "__main__":
    main()
