# src/self_pruning_net/evaluate.py
"""
Evaluation utilities: results table and gate distribution plot.

The gate distribution plot is the key diagnostic artifact:
  - x-axis: sigmoid(gate_scores) ∈ [0, 1]
  - y-axis: density
  - Overlay three histograms (one per λ) to show how regularization strength
    shapes the distribution from unimodal (low λ, gates cluster near 0.5)
    to bimodal (high λ, gates collapse toward 0 or saturate near 1).
"""

from __future__ import annotations

from typing import List

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for script execution
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import torch
import torch.nn as nn

from .prunable_layer import PrunableLinear
from .trainer import TrainResult


# ─────────────────────────────────────────────────────────────────────────────
# Colour palette (colorblind-friendly)
# ─────────────────────────────────────────────────────────────────────────────
_PALETTE = ["#2E86AB", "#E84855", "#3BB273"]


def _collect_gates(model: nn.Module) -> list[float]:
    """Flatten all sigmoid gate values from a model into a Python list."""
    gates: list[float] = []
    for m in model.modules():
        if isinstance(m, PrunableLinear):
            with torch.no_grad():
                g = torch.sigmoid(m.gate_scores).cpu().numpy().ravel().tolist()
            gates.extend(g)
    return gates


# ─────────────────────────────────────────────────────────────────────────────
# Plot
# ─────────────────────────────────────────────────────────────────────────────

def plot_gate_distributions(
    models: list[nn.Module],
    lambdas: List[float],
    save_path: str = "gate_distribution.png",
) -> None:
    """
    Overlay density histograms of gate values for each λ value and save to disk.

    Parameters
    ----------
    models : list of nn.Module
        Trained models, one per λ value.
    lambdas : list of float
        Corresponding λ values (used for legend labels).
    save_path : str
        Output file path (PNG).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Self-Pruning Network — Gate Value Analysis",
        fontsize=14, fontweight="bold", y=1.02,
    )

    # ── Left panel: overlaid density histograms ──────────────────────────────
    ax = axes[0]
    gate_data = []
    for model, lam, color in zip(models, lambdas, _PALETTE):
        gates = _collect_gates(model)
        gate_data.append(gates)
        ax.hist(
            gates, bins=100, alpha=0.55, color=color,
            label=f"lambda = {lam:.0e}", density=True,
        )

    ax.axvline(
        0.01, color="black", linestyle="--", linewidth=1.5,
        label="Prune threshold (0.01)",
    )
    ax.set_xlabel("Gate value  [sigmoid(gate_scores)]", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Gate Value Distribution by lambda", fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xlim(0, 1)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))

    # -- Right panel: boxplot for side-by-side comparison ---------------------
    ax2 = axes[1]
    bp = ax2.boxplot(
        gate_data,
        labels=[f"lam={l:.0e}" for l in lambdas],
        patch_artist=True,
        medianprops={"color": "black", "linewidth": 2},
    )
    for patch, color in zip(bp["boxes"], _PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)

    ax2.axhline(0.01, color="black", linestyle="--", linewidth=1.5, label="Prune threshold")
    ax2.set_ylabel("Gate value  [sigmoid(gate_scores)]", fontsize=11)
    ax2.set_title("Gate Value Spread by lambda (Boxplot)", fontsize=12)
    ax2.legend(fontsize=10)

    # -- Summary stats as text -------------------------------------------------
    stats_lines = []
    for gates, lam in zip(gate_data, lambdas):
        arr = np.array(gates)
        pruned_pct = (arr < 0.01).mean() * 100
        stats_lines.append(f"lam={lam:.0e}: median={np.median(arr):.3f}, pruned={pruned_pct:.1f}%")
    fig.text(
        0.5, -0.04, "  |  ".join(stats_lines),
        ha="center", fontsize=9, color="dimgray",
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[Plot] Saved -> {save_path}")


# -----------------------------------------------------------------------------
# Results table
# -----------------------------------------------------------------------------

def print_results_table(results: List[TrainResult]) -> None:
    """Print a formatted comparison table of lambda, accuracy, and sparsity."""
    col_w = 60
    print(f"\n{'=' * col_w}")
    print(f"  Self-Pruning Network - Results Summary")
    print(f"{'=' * col_w}")
    print(f"  {'Lambda':>10} | {'Test Accuracy':>14} | {'Sparsity Level':>16} | {'Delta Acc':>10}")
    print(f"  {'-' * 56}")

    baseline_acc = results[0].test_accuracy if results else 1.0
    for r in results:
        delta = (r.test_accuracy - baseline_acc) * 100
        delta_str = f"{delta:+.2f}pp" if r.lambda_sparsity != results[0].lambda_sparsity else "baseline"
        print(
            f"  {r.lambda_sparsity:>10.0e} | "
            f"{r.test_accuracy * 100:>13.2f}% | "
            f"{r.sparsity_level * 100:>15.2f}% | "
            f"{delta_str:>10}"
        )

    print(f"{'=' * col_w}")
    print("  * Delta Acc is relative to the lowest lambda (baseline).\n")
