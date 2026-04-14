import os
import math
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# CONFIG
# -----------------------------
OUTPUT_DIR = "medversa_comparison_plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DPI = 1000
TITLE_FONTSIZE = 16
LABEL_FONTSIZE = 13
TICK_FONTSIZE = 11
ANNOT_FONTSIZE = 10

# -----------------------------
# YOUR MODEL (Medversa)
# -----------------------------
medversa = {
    "Accuracy": 70.0,
    "Precision": 62.5,
    "Recall": 70.0,
    "F1": 65.0
}

# -----------------------------
# DATA USED FOR COMPARISON
# Lowest explicitly comparable value chosen from your summary.
#
# Notes / assumptions:
# - Paper 1: lowest F1 = 37.50, recall = 53.29, accuracy = 61.40
# - Paper 3: lowest explicit accuracy = 67.82
#   (excluded "EvalAcu 65.23" from accuracy plot because metric name is not clearly standard accuracy)
# - Paper 6: lowest precision = 50.93, recall = 69.62, lowest F1 = 58.82
# - Paper 8: lowest accuracy = 61.73, lowest F1 = 32.95
# - Paper 9: function-calling accuracy lower end = 66.0
# - Paper 11: lowest explicit accuracy = 53.33
# -----------------------------
metric_data = {
    "Accuracy": {
        "Medversa": medversa["Accuracy"],
        "Biomedical Text": 61.40,
        "AcuGPT-Agent": 67.82,
        "HCC Framework": 61.73,
        "Remanufacturing": 66.00,
        "Gynecologic Oncology": 53.33,
    },
    "Precision": {
        "Medversa": medversa["Precision"],
        "Scientific Novelty": 50.93,
    },
    "Recall": {
        "Medversa": medversa["Recall"],
        "Biomedical Text": 53.29,
        "Scientific Novelty": 69.62,
    },
    "F1": {
        "Medversa": medversa["F1"],
        "Biomedical Text": 37.50,
        "Scientific Novelty": 58.82,
        "HCC Framework": 32.95,
    }
}

# -----------------------------
# PLOTTING FUNCTION
# -----------------------------
def plot_metric(metric_name, data_dict):
    labels = list(data_dict.keys())
    values = list(data_dict.values())

    x = np.arange(len(labels))

    fig_width = max(10, len(labels) * 1.6)
    fig, ax = plt.subplots(figsize=(fig_width, 7))

    # Use default matplotlib style/colors to keep the plot clean.
    bars = ax.bar(x, values, linewidth=1.0)

    # Highlight Medversa with hatch and thicker edge
    for bar, label in zip(bars, labels):
        if label == "Medversa":
            bar.set_hatch("//")
            bar.set_linewidth(2.0)

    # Horizontal reference line at Medversa score
    ref = medversa[metric_name]
    ax.axhline(ref, linestyle="--", linewidth=1.2, label=f"Medversa = {ref:.2f}")

    # Titles and labels
    ax.set_title(f"{metric_name} Comparison: Medversa vs Lower-Performing Paper Results",
                 fontsize=TITLE_FONTSIZE, pad=14)
    ax.set_ylabel(f"{metric_name} (%)", fontsize=LABEL_FONTSIZE)
    ax.set_xlabel("Models / Papers", fontsize=LABEL_FONTSIZE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=TICK_FONTSIZE)
    ax.tick_params(axis='y', labelsize=TICK_FONTSIZE)

    # Dynamic y-limit for better annotation space
    ymax = max(values + [ref])
    ytop = min(100, ymax + max(8, ymax * 0.15))
    ax.set_ylim(0, ytop)

    # Grid
    ax.grid(axis="y", linestyle=":", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)

    # Annotate values on top of bars
    # Also show the difference from Medversa for easier interpretation
    for bar, label, value in zip(bars, labels, values):
        height = bar.get_height()
        delta = value - ref

        if label == "Medversa":
            annotation = f"{value:.2f}"
        else:
            annotation = f"{value:.2f}\nΔ {delta:+.2f}"

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + (ytop * 0.015),
            annotation,
            ha="center",
            va="bottom",
            fontsize=ANNOT_FONTSIZE,
            fontweight="bold"
        )

    ax.legend(fontsize=11, loc="upper right")
    plt.tight_layout()

    filename = os.path.join(OUTPUT_DIR, f"{metric_name.lower()}_comparison.png")
    plt.savefig(filename, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {filename}")


# -----------------------------
# GENERATE ALL 4 PLOTS
# -----------------------------
for metric, data in metric_data.items():
    plot_metric(metric, data)

print("\nAll plots saved successfully.")
print(f"Output folder: {os.path.abspath(OUTPUT_DIR)}")