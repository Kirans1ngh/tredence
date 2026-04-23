"""
Self-Pruning Neural Network — Tredence AI Internship Case Study
===============================================================

A neural network that learns to prune itself during training via gated weights:
    pruned_weight = weight * sigmoid(gate_scores)

Training loss:
    L_total = CrossEntropyLoss + λ * Σ|σ(gate_scores)|

Three λ values are compared to study the accuracy–sparsity tradeoff.

Usage:
    python main.py

Outputs:
    - Epoch-by-epoch loss to stdout
    - Results table (λ vs. accuracy vs. sparsity)
    - gate_distribution.png  (density histogram + boxplot)
"""

import sys
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from src.self_pruning_net.model import PrunableMLP
from src.self_pruning_net.trainer import TrainConfig, run_experiment
from src.self_pruning_net.evaluate import plot_gate_distributions, print_results_table


# ─────────────────────────────────────────────────────────────────────────────
# Experiment hyperparameters
# ─────────────────────────────────────────────────────────────────────────────

SEED = 42
LAMBDAS = [1.0, 10.0, 100.0]   # Normalised loss scale: lambda=1 ~ equal weight, lambda=100 ~ strong prune
EPOCHS = 30
BATCH_SIZE = 128
HIDDEN_DIM = 512
DATA_DIR = "./data"
PLOT_PATH = "gate_distribution.png"

# CIFAR-10 normalisation statistics (computed over training set)
_CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR10_STD  = (0.2470, 0.2435, 0.2616)


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def build_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
    ])


def get_loaders(batch_size: int = BATCH_SIZE) -> tuple[DataLoader, DataLoader]:
    """Download CIFAR-10 (if needed) and return train/test DataLoaders."""
    tf = build_transform()
    train_ds = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=tf
    )
    test_ds = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=tf
    )
    # num_workers=0 on Windows avoids multiprocessing pickling issues
    num_workers = 0 if sys.platform == "win32" else 2
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=256, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, test_loader


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'=' * 60}")
    print(f"  Self-Pruning Neural Network - CIFAR-10")
    print(f"  Device: {device.upper()}  |  Epochs: {EPOCHS}  |  lambda values: {LAMBDAS}")
    print(f"{'=' * 60}\n")

    train_loader, test_loader = get_loaders()

    results = []
    trained_models = []

    for lam in LAMBDAS:
        print(f"\n{'=' * 55}")
        print(f"  lambda = {lam:.0e}  (sparsity regularization strength)")
        print(f"{'=' * 55}")

        # Re-seed for reproducible, identical initialization across runs
        torch.manual_seed(SEED)
        model = PrunableMLP(hidden_dim=HIDDEN_DIM)

        # Log model architecture once (only for first run)
        if lam == LAMBDAS[0]:
            param_info = model.count_parameters()
            print(
                f"  Model parameters: {param_info['total']:,} total"
                f" ({param_info['gate_params']:,} gate params,"
                f" {param_info['weight_params']:,} weight params)"
            )

        cfg = TrainConfig(lambda_sparsity=lam, epochs=EPOCHS, device=device)
        result = run_experiment(model, train_loader, test_loader, cfg)
        results.append(result)
        trained_models.append(model.cpu())   # move to CPU for plotting

        # Per-layer breakdown
        layer_sp = model.layer_sparsities()
        print(f"\n  Layer-wise sparsity:")
        for name, ratio in layer_sp.items():
            print(f"    {name:40s}  {ratio:.1%}")

    # ── Report ────────────────────────────────────────────────────────────────
    print_results_table(results)
    plot_gate_distributions(trained_models, LAMBDAS, save_path=PLOT_PATH)
    print(f"Done. Open '{PLOT_PATH}' to view the gate distribution analysis.\n")


if __name__ == "__main__":
    main()
