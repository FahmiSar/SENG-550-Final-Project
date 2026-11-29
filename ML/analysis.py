
import matplotlib
matplotlib.use("Agg")

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_CSV = BASE_DIR / "outputs" / "model_comparison.csv"
SCALABILITY_CSV = BASE_DIR / "outputs" / "scalability_benchmark.csv"

OUTPUT_DIR = BASE_DIR / "benchmark_plots"
OUTPUT_DIR.mkdir(exist_ok=True)

SUMMARY_FILE = OUTPUT_DIR / "benchmark_summary.txt"

# --------------------------------------------------
# Load data
# --------------------------------------------------

models = pd.read_csv(MODEL_CSV)
scalability = pd.read_csv(SCALABILITY_CSV)

models["model_label"] = models["model"].str.replace("_", " ")

# --------------------------------------------------
# Helper function
# --------------------------------------------------

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# --------------------------------------------------
# 1. Model Accuracy Comparison
# --------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(13, 5))

axes[0].bar(models["model_label"], models["MAE"])
axes[0].set_title("Mean Absolute Error (MAE)")
axes[0].set_ylabel("MAE (kW)")
axes[0].tick_params(axis="x", rotation=35)

axes[1].bar(models["model_label"], models["RMSE"])
axes[1].set_title("Root Mean Squared Error (RMSE)")
axes[1].set_ylabel("RMSE (kW)")
axes[1].tick_params(axis="x", rotation=35)

axes[2].bar(models["model_label"], models["R2"])
axes[2].set_title("R² Score")
axes[2].set_ylabel("R²")
axes[2].tick_params(axis="x", rotation=35)

fig.suptitle("Forecasting Accuracy Comparison", fontsize=15)

save_plot("01_model_accuracy.png")


# --------------------------------------------------
# 2. Model Training Time
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

x = range(len(models))
width = 0.35

ax.bar(
    [i - width / 2 for i in x],
    models["train_time_sec"],
    width,
    label="Training Time"
)


ax.set_xticks(list(x))
ax.set_xticklabels(models["model_label"], rotation=30, ha="right")
ax.set_ylabel("Training Time (seconds)")
ax.set_title("Model Training Time")
ax.legend()

save_plot("02_training_time.png")


# --------------------------------------------------
# 3. Model Memory Consumption
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    models["model_label"],
    models["peak_train_mem_mb"]
)

ax.set_title("Peak Training Memory Consumption")
ax.set_ylabel("Memory (MB)")
ax.tick_params(axis="x", rotation=30)

save_plot("03_model_memory.png")


# --------------------------------------------------
# 4. Model Inference Time
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    models["model_label"],
    models["infer_time_sec"]
)

ax.set_title("Model Inference Time")
ax.set_ylabel("Inference Time (seconds)")
ax.tick_params(axis="x", rotation=30)

save_plot("04_model_inference_time.png")


# --------------------------------------------------
# 5. Scalability: Memory Usage
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

for model_name, group in scalability.groupby("model"):
    group = group.sort_values("total_rows")

    ax.plot(
        group["total_rows"],
        group["peak_mem_mb"],
        marker="o",
        label=model_name.replace("_", " ")
    )

ax.set_title("Memory Usage vs Dataset Size")
ax.set_xlabel("Number of Rows")
ax.set_ylabel("Peak Memory (MB)")
ax.grid(True)
ax.legend(title="Model")

save_plot("05_scalability_memory.png")

# --------------------------------------------------
# 6. Scalability: Training Time
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

for model_name, group in scalability.groupby("model"):

    group = group.sort_values("data_fraction")

    ax.plot(
        group["data_fraction"] * 100,
        group["train_time_sec"],
        marker="o",
        linewidth=2,
        label=model_name.replace("_", " ")
    )

ax.set_title("Training Time vs Dataset Size")
ax.set_xlabel("Dataset Size (%)")
ax.set_ylabel("Training Time (seconds)")
ax.legend(title="Models")
ax.grid(True, alpha=0.3)

save_plot("06_scalability_training_time.png")

# --------------------------------------------------
# 7. Generate Benchmark Summary
# --------------------------------------------------

best_mae = models.loc[models["MAE"].idxmin()]
best_rmse = models.loc[models["RMSE"].idxmin()]
best_r2 = models.loc[models["R2"].idxmax()]

fastest_training = models.loc[models["train_time_sec"].idxmin()]
fastest_inference = models.loc[models["infer_time_sec"].idxmin()]

lowest_memory = models.loc[models["peak_train_mem_mb"].idxmin()]

summary = []

summary.append("MODEL COMPARISON SUMMARY")
summary.append("=" * 40)

summary.append(f"Best MAE: {best_mae['model']} ({best_mae['MAE']:.4f})")
summary.append(f"Best RMSE: {best_rmse['model']} ({best_rmse['RMSE']:.4f})")
summary.append(f"Best R2: {best_r2['model']} ({best_r2['R2']:.4f})")

summary.append(f"Fastest Training: {fastest_training['model']} ({fastest_training['train_time_sec']:.4f} sec)")
summary.append(f"Fastest Inference: {fastest_inference['model']} ({fastest_inference['infer_time_sec']:.4f} sec)")

summary.append(f"Lowest Memory: {lowest_memory['model']} ({lowest_memory['peak_train_mem_mb']:.2f} MB)")

summary.append("")
summary.append("SCALABILITY SUMMARY")
summary.append("=" * 40)

for model_name, group in scalability.groupby("model"):

    final = group.loc[group["total_rows"].idxmax()]

    summary.append("")
    summary.append(model_name.replace("_", " "))
    summary.append(f"Largest Dataset: {final['total_rows']:,} rows")
    summary.append(f"Training Time: {final['train_time_sec']:.4f} sec")
    summary.append(f"Peak Memory: {final['peak_mem_mb']:.2f} MB")

    if final["train_time_sec"] > 0:
        throughput = final["total_rows"] / final["train_time_sec"]
        summary.append(
            f"Training Throughput: {throughput:,.2f} rows/sec"
        )

# Write summary to text file
summary_text = "\n".join(summary)

try:
    SUMMARY_FILE.write_text(summary_text, encoding="utf-8")

    print("\nBenchmark analysis completed.")
    print(f"Charts saved to: {OUTPUT_DIR.resolve()}")
    print(f"Summary saved to: {SUMMARY_FILE.resolve()}")
    print(f"Summary file exists: {SUMMARY_FILE.exists()}")

except OSError as error:
    print(f"Could not write summary file: {error}")