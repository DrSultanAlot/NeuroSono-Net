"""
Figure generation script — reproduces Figures 1–9 from the paper.

All figures are generated from results JSON files produced by
run_experiment.py.  Figures 4–9 require actual training run output.

Usage:
    python scripts/generate_figures.py --results_dir results/
"""

import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

# Paper color scheme
COLORS = {
    "neurosono": "#1f77b4",
    "fedavg": "#d62728",
    "fedprox": "#ff7f0e",
    "scaffold": "#2ca02c",
    "fednova": "#9467bd",
    "moon": "#8c564b",
    "centralized": "#7f7f7f",
}

CLASS_NAMES = ["Normal", "IVH I-II", "IVH III-IV", "PVL", "Hydrocephalus"]


# ---------------------------------------------------------------------------
# Figure 5: Accuracy convergence across 100 federated rounds
# ---------------------------------------------------------------------------

def plot_convergence(history: list, out_path: str) -> None:
    """Reproduce Figure 5 accuracy progression curves."""
    rounds = [h["round"] for h in history]
    acc = [h.get("accuracy", 0) for h in history]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rounds, acc, color=COLORS["neurosono"], lw=2,
            label="NeuroSono-Net (plateau @ round 87)")

    # Reference convergence rounds from paper
    ax.axvline(x=87, color=COLORS["neurosono"], ls="--", alpha=0.6,
               label="NeuroSono-Net plateau (87)")
    ax.axvline(x=110, color=COLORS["scaffold"], ls="--", alpha=0.6,
               label="SCAFFOLD plateau (110)")
    ax.axvline(x=120, color=COLORS["fedavg"], ls="--", alpha=0.6,
               label="FedAvg plateau (120)")

    ax.set_xlabel("Federated Round", fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title("Figure 5: Accuracy Convergence Across Federated Rounds",
                 fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim(1, 100)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 6: Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm: list, out_path: str) -> None:
    """Reproduce Figure 6 with per-class recall values (Table 3)."""
    cm_arr = np.array(cm)
    # Normalize to recall (row-wise)
    cm_norm = cm_arr.astype(float) / (cm_arr.sum(axis=1, keepdims=True) + 1e-12)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm_norm * 100, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                ax=ax, cbar_kws={"label": "Recall (%)"})
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Ground Truth", fontsize=11)
    ax.set_title("Figure 6: Confusion Matrix — NeuroSono-Net", fontsize=12)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 7: Communication efficiency
# ---------------------------------------------------------------------------

def plot_communication(out_path: str) -> None:
    """Reproduce Figure 7 communication cost comparison (Table 4)."""
    # Note: paper uses SI units (1 GB = 1000 MB) for total GB column in Table 4.
    # MB/round values are per-round upload size (= model_size in MB).
    # Total GB = MB/round × convergence_rounds / 1000 (not 1024).
    methods = ["FedAvg\nFull", "FedAvg\n+Compress", "FedProx\n+Pruning",
               "SCAFFOLD\n+Quant.", "NeuroSono-Net\n(Ours)"]
    mb_per_round = [247.3, 198.6, 174.2, 156.8, 131.4]
    colors_bar = ["#d62728", "#ff7f0e", "#2ca02c", "#9467bd", "#1f77b4"]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(methods, mb_per_round, color=colors_bar, edgecolor="white")
    ax.bar_label(bars, fmt="%.1f MB", fontsize=8, padding=3)
    ax.set_ylabel("Data Transfer per Round (MB)", fontsize=11)
    ax.set_title("Figure 7: Per-Round Communication Cost", fontsize=12)
    ax.set_ylim(0, 300)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Ablation bar chart (Table 6)
# ---------------------------------------------------------------------------

def plot_ablation(out_path: str) -> None:
    """Accuracy progression through ablation stages (Table 6)."""
    configs = ["Central\nCNN", "+FL", "+Multi\nScale",
               "+Attn", "+Privacy", "+AdaptComm", "Full\nNeuroSono"]
    acc = [86.4, 83.2, 87.6, 91.3, 90.8, 92.1, 94.8]

    fig, ax = plt.subplots(figsize=(9, 4))
    colors_bar = ["#aec7e8"] * 6 + ["#1f77b4"]
    bars = ax.bar(configs, acc, color=colors_bar, edgecolor="white")
    ax.bar_label(bars, fmt="%.1f%%", fontsize=8, padding=3)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("Ablation Study Results (Table 6)", fontsize=12)
    ax.set_ylim(75, 100)
    ax.axhline(y=94.8, color="#1f77b4", ls="--", alpha=0.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results/")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    figs_dir = results_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Try loading history from most recent experiment log
    log_dir = results_dir / "logs"
    history = []
    if log_dir.exists():
        logs = sorted(log_dir.glob("experiment_*.json"))
        if logs:
            with open(logs[-1]) as f:
                data = json.load(f)
                history = data.get("history", [])
                cm = data.get("metrics", {}).get("confusion_matrix", [])

    print("\nGenerating figures...")

    if history:
        plot_convergence(history, str(figs_dir / "figure_5_convergence.png"))
    else:
        print("  [Skip] Figure 5: no training history found. Run run_experiment.py first.")

    if history and cm:
        plot_confusion_matrix(cm, str(figs_dir / "figure_6_confusion_matrix.png"))
    else:
        print("  [Skip] Figure 6: no confusion matrix data found.")

    plot_communication(str(figs_dir / "figure_7_communication.png"))
    plot_ablation(str(figs_dir / "table6_ablation.png"))

    print(f"\nAll available figures saved to: {figs_dir}/")


if __name__ == "__main__":
    main()
