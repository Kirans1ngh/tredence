# src/self_pruning_net/trainer.py
"""
Training loop for the self-pruning MLP.

Total Loss = CrossEntropyLoss + λ × sparsity_loss(model)

Key engineering choices:
  - Adam optimizer (lr=1e-3) with CosineAnnealingLR scheduler for smooth convergence.
  - Gradient clipping not needed — sigmoid gates are bounded, so gradients
    through the gate path cannot explode.
  - `pin_memory=True` and `num_workers=2` handled at DataLoader level (caller's responsibility).
  - TrainResult dataclass is serialisable (plain Python types) for easy reporting.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .losses import sparsity_loss

# Force line-buffered output so progress appears immediately in terminal
sys.stdout.reconfigure(line_buffering=True)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration & Result dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainConfig:
    """Hyperparameters for a single experiment run."""
    lambda_sparsity: float = 1e-3
    lr: float = 1e-3
    epochs: int = 30
    device: str = field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu"
    )


@dataclass
class TrainResult:
    """Collected metrics for a completed experiment."""
    lambda_sparsity: float
    train_losses: List[float] = field(default_factory=list)
    test_accuracy: float = 0.0
    sparsity_level: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Training utilities
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
) -> float:
    """
    Run one full pass over the training set.

    Returns
    -------
    float
        Mean batch loss for the epoch (CE + λ·sparsity).
    """
    model.train()
    ce_fn = nn.CrossEntropyLoss()
    total_loss = 0.0

    for images, labels in loader:
        images = images.to(cfg.device, non_blocking=True)
        labels = labels.to(cfg.device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)   # faster than zero_grad()

        logits = model(images)
        ce = ce_fn(logits, labels)
        sp = sparsity_loss(model)
        loss = ce + cfg.lambda_sparsity * sp

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> float:
    """
    Evaluate model accuracy on a held-out data loader.

    Returns
    -------
    float
        Accuracy in [0, 1].
    """
    model.eval()
    correct = total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return correct / total


# ─────────────────────────────────────────────────────────────────────────────
# Experiment runner
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    cfg: TrainConfig,
) -> TrainResult:
    """
    Full training loop: `cfg.epochs` epochs of SGD + evaluation + sparsity report.

    Parameters
    ----------
    model : nn.Module
        Freshly initialised PrunableMLP (or any compatible module).
    train_loader, test_loader : DataLoader
        CIFAR-10 splits.
    cfg : TrainConfig
        Hyperparameters for this run.

    Returns
    -------
    TrainResult
        Epoch losses, final test accuracy, and network sparsity level.
    """
    model = model.to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.01
    )
    result = TrainResult(lambda_sparsity=cfg.lambda_sparsity)

    for epoch in range(1, cfg.epochs + 1):
        avg_loss = train_one_epoch(model, train_loader, optimizer, cfg)
        result.train_losses.append(avg_loss)
        scheduler.step()

        # Progress indicator every epoch
        sp_hard = model.network_sparsity(threshold=0.01) if hasattr(model, "network_sparsity") else 0.0
        sp_soft = model.network_sparsity(threshold=0.10) if hasattr(model, "network_sparsity") else 0.0
        print(
            f"  [lam={cfg.lambda_sparsity:.0e}] Epoch {epoch:02d}/{cfg.epochs}"
            f" | loss={avg_loss:.4f}"
            f" | sparse<0.1={sp_soft:.1%}"
            f" | sparse<0.01={sp_hard:.1%}"
            f" | lr={scheduler.get_last_lr()[0]:.2e}",
            flush=True,
        )

    result.test_accuracy = evaluate(model, test_loader, cfg.device)
    result.sparsity_level = (
        model.network_sparsity() if hasattr(model, "network_sparsity") else 0.0
    )
    return result
