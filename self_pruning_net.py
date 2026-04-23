"""
=============================================================================
Tredence AI Internship Case Study — Self-Pruning Neural Network
=============================================================================

A neural network that learns to prune itself during training via gated weights.

Architecture:
    PrunableLinear layer:  output = x @ (weight * sigmoid(gate_scores)).T + bias
    Loss:                  L = CrossEntropyLoss + lambda * mean(|sigmoid(gate_scores)|)

Usage:
    python -u self_pruning_net.py

Outputs:
    - Live epoch logs to terminal
    - Results table (lambda vs accuracy vs sparsity)
    - gate_distribution.png

Requirements:
    pip install torch torchvision matplotlib numpy
=============================================================================
"""

import sys
import math
from dataclasses import dataclass, field
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Force unbuffered output so epochs appear immediately in terminal
sys.stdout.reconfigure(line_buffering=True)


# =============================================================================
# 1. PrunableLinear Layer
# =============================================================================

class PrunableLinear(nn.Module):
    """
    Drop-in replacement for nn.Linear with learnable per-weight sigmoid gates.

    Parameters: weight, bias, gate_scores  (gate_scores same shape as weight)
    Forward:    gates = sigmoid(gate_scores)
                output = F.linear(x, weight * gates, bias)

    Why it works:
        - gates ∈ (0,1) act as soft masks on each weight connection
        - L1 on gates pushes redundant connections toward 0 during training
        - Weight values are preserved — gates can be re-opened for fine-tuning
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))
        # gate_scores init at 0 → sigmoid(0) = 0.5 (neither ON nor OFF)
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = torch.sigmoid(self.gate_scores)   # soft mask in (0,1)
        return F.linear(x, self.weight * gates, self.bias)

    def sparsity_ratio(self, threshold: float = 0.1) -> float:
        """Fraction of gates below threshold (practically pruned)."""
        with torch.no_grad():
            return (torch.sigmoid(self.gate_scores) < threshold).float().mean().item()

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, sparse={self.sparsity_ratio():.1%}"


# =============================================================================
# 2. Sparsity Loss  (mean-normalised L1 on sigmoid gates)
# =============================================================================

def sparsity_loss(model: nn.Module) -> torch.Tensor:
    """
    Mean L1 penalty over all sigmoid gate values in the model.

    Normalised by gate count so lambda is scale-invariant regardless of
    model size. At initialisation the loss ≈ 0.5 (sigmoid(0) = 0.5).

    Why L1 on sigmoid gates (not raw weights, not L2):
        ∂|σ(s)|/∂s = σ(s)·(1−σ(s))  — maximal at s=0, near-zero at extremes.
        → Ambiguous gates (σ≈0.5) receive the strongest push toward 0.
        → Useful gates (σ≈1, anchored by task loss) receive negligible push.
        → Result: bimodal distribution — gates commit to ON or OFF.
    """
    first_param = next((p for p in model.parameters()), None)
    device = first_param.device if first_param is not None else torch.device("cpu")

    total, n_gates = torch.tensor(0.0, device=device), 0
    for m in model.modules():
        if isinstance(m, PrunableLinear):
            total   += torch.sigmoid(m.gate_scores).abs().sum()
            n_gates += m.gate_scores.numel()

    return total / n_gates if n_gates > 0 else total


# =============================================================================
# 3. Model — 3-layer Prunable MLP for CIFAR-10
# =============================================================================

class PrunableMLP(nn.Module):
    """
    3-layer MLP where every linear op is a PrunableLinear.
    Input: flattened 32×32×3 = 3072  →  hidden  →  hidden  →  10 classes
    BatchNorm stabilises training when high lambda aggressively prunes gates.
    """

    def __init__(self, input_dim=3072, hidden_dim=512, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            PrunableLinear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            PrunableLinear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            PrunableLinear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x.view(x.size(0), -1))

    def network_sparsity(self, threshold=0.1):
        ratios = [m.sparsity_ratio(threshold) for m in self.modules() if isinstance(m, PrunableLinear)]
        return sum(ratios) / len(ratios) if ratios else 0.0

    def layer_sparsities(self, threshold=0.1):
        return {name: m.sparsity_ratio(threshold) for name, m in self.named_modules() if isinstance(m, PrunableLinear)}

    def count_parameters(self):
        total      = sum(p.numel() for p in self.parameters())
        gate_count = sum(m.gate_scores.numel() for m in self.modules() if isinstance(m, PrunableLinear))
        return {"total": total, "gate_params": gate_count, "weight_params": total - gate_count}


# =============================================================================
# 4. Training
# =============================================================================

@dataclass
class TrainConfig:
    lambda_sparsity: float = 1.0
    lr:              float = 1e-3
    epochs:          int   = 30
    device:          str   = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TrainResult:
    lambda_sparsity: float
    train_losses:    List[float] = field(default_factory=list)
    test_accuracy:   float = 0.0
    sparsity_level:  float = 0.0


def train_one_epoch(model, loader, optimizer, cfg):
    model.train()
    ce_fn = nn.CrossEntropyLoss()
    total = 0.0
    for images, labels in loader:
        images, labels = images.to(cfg.device, non_blocking=True), labels.to(cfg.device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = ce_fn(model(images), labels) + cfg.lambda_sparsity * sparsity_loss(model)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        preds    = model(images.to(device)).argmax(1)
        correct += (preds == labels.to(device)).sum().item()
        total   += labels.size(0)
    return correct / total


def run_experiment(model, train_loader, test_loader, cfg):
    model     = model.to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.01)
    result    = TrainResult(lambda_sparsity=cfg.lambda_sparsity)

    for epoch in range(1, cfg.epochs + 1):
        avg_loss = train_one_epoch(model, train_loader, optimizer, cfg)
        result.train_losses.append(avg_loss)
        scheduler.step()
        sp01 = model.network_sparsity(0.1)
        sp001= model.network_sparsity(0.01)
        print(
            f"  [lam={cfg.lambda_sparsity:.0e}] Epoch {epoch:02d}/{cfg.epochs}"
            f" | loss={avg_loss:.4f}"
            f" | sparse<0.1={sp01:.1%}"
            f" | sparse<0.01={sp001:.1%}"
            f" | lr={scheduler.get_last_lr()[0]:.2e}",
            flush=True,
        )

    result.test_accuracy  = evaluate(model, test_loader, cfg.device)
    result.sparsity_level = model.network_sparsity()
    return result


# =============================================================================
# 5. Reporting
# =============================================================================

def print_results_table(results: List[TrainResult]) -> None:
    sep = "=" * 62
    print(f"\n{sep}")
    print("  Self-Pruning Network - Results Summary")
    print(sep)
    print(f"  {'Lambda':>10} | {'Test Accuracy':>14} | {'Sparsity (<0.1)':>16} | {'Delta':>8}")
    print(f"  {'-'*58}")
    baseline = results[0].test_accuracy
    for r in results:
        delta = (r.test_accuracy - baseline) * 100
        ds    = "baseline" if r.lambda_sparsity == results[0].lambda_sparsity else f"{delta:+.2f}pp"
        print(f"  {r.lambda_sparsity:>10.0e} | {r.test_accuracy*100:>13.2f}% | {r.sparsity_level*100:>15.2f}% | {ds:>8}", flush=True)
    print(sep + "\n")


def plot_gate_distributions(models, lambdas, save_path="gate_distribution.png"):
    """Density histogram + boxplot of sigmoid(gate_scores) for each lambda."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Self-Pruning Network - Gate Value Analysis", fontsize=14, fontweight="bold")
    colors = ["#2E86AB", "#E84855", "#3BB273"]

    gate_data = []
    for model, lam, color in zip(models, lambdas, colors):
        gates = []
        for m in model.modules():
            if isinstance(m, PrunableLinear):
                with torch.no_grad():
                    gates.extend(torch.sigmoid(m.gate_scores).cpu().numpy().ravel().tolist())
        gate_data.append(gates)
        ax1.hist(gates, bins=100, alpha=0.55, color=color, label=f"lambda={lam:.0e}", density=True)

    ax1.axvline(0.1,  color="orange", linestyle="--", linewidth=1.4, label="Threshold 0.1")
    ax1.axvline(0.01, color="red",    linestyle=":",  linewidth=1.4, label="Threshold 0.01")
    ax1.set_xlabel("Gate value  [sigmoid(gate_scores)]", fontsize=11)
    ax1.set_ylabel("Density", fontsize=11)
    ax1.set_title("Gate Distribution by Lambda", fontsize=12)
    ax1.legend(fontsize=10)
    ax1.set_xlim(0, 1)

    bp = ax2.boxplot(gate_data, labels=[f"lam={l:.0e}" for l in lambdas],
                     patch_artist=True, medianprops={"color": "black", "linewidth": 2})
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color); patch.set_alpha(0.65)
    ax2.axhline(0.1,  color="orange", linestyle="--", linewidth=1.4, label="Threshold 0.1")
    ax2.axhline(0.01, color="red",    linestyle=":",  linewidth=1.4, label="Threshold 0.01")
    ax2.set_ylabel("Gate value", fontsize=11)
    ax2.set_title("Gate Value Spread (Boxplot)", fontsize=12)
    ax2.legend(fontsize=10)

    stats = [f"lam={l:.0e}: median={np.median(g):.3f}, sparse<0.1={np.mean(np.array(g)<0.1)*100:.1f}%"
             for g, l in zip(gate_data, lambdas)]
    fig.text(0.5, -0.03, "  |  ".join(stats), ha="center", fontsize=8.5, color="dimgray")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[Plot] Saved -> {save_path}", flush=True)


# =============================================================================
# 6. Main
# =============================================================================

SEED       = 42
LAMBDAS    = [1.0, 10.0, 100.0]   # normalised scale: 1=balanced, 100=heavy prune
EPOCHS     = 30
BATCH_SIZE = 128
HIDDEN_DIM = 512
DATA_DIR   = "./data"

_MEAN = (0.4914, 0.4822, 0.4465)
_STD  = (0.2470, 0.2435, 0.2616)


def get_loaders():
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(_MEAN, _STD)])
    nw = 0  # num_workers=0 avoids Windows multiprocessing pickling issues
    train_ds = torchvision.datasets.CIFAR10(DATA_DIR, train=True,  download=True, transform=tf)
    test_ds  = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=tf)
    return (DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=nw, pin_memory=True),
            DataLoader(test_ds,  batch_size=256,        shuffle=False, num_workers=nw, pin_memory=True))


def main():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n{'='*60}", flush=True)
    print(f"  Self-Pruning Neural Network - CIFAR-10", flush=True)
    print(f"  Device: {device.upper()}  |  Epochs: {EPOCHS}  |  Lambdas: {LAMBDAS}", flush=True)
    print(f"{'='*60}\n", flush=True)

    train_loader, test_loader = get_loaders()
    results, trained_models   = [], []

    for lam in LAMBDAS:
        print(f"\n{'='*55}", flush=True)
        print(f"  lambda = {lam:.0e}", flush=True)
        print(f"{'='*55}", flush=True)

        torch.manual_seed(SEED)
        model = PrunableMLP(hidden_dim=HIDDEN_DIM)

        if lam == LAMBDAS[0]:
            p = model.count_parameters()
            print(f"  Params: {p['total']:,} total ({p['gate_params']:,} gate, {p['weight_params']:,} weight)", flush=True)

        cfg    = TrainConfig(lambda_sparsity=lam, epochs=EPOCHS, device=device)
        result = run_experiment(model, train_loader, test_loader, cfg)
        results.append(result)
        trained_models.append(model.cpu())

        print("\n  Layer-wise sparsity (gates < 0.1):", flush=True)
        for name, ratio in model.layer_sparsities().items():
            print(f"    {name:40s}  {ratio:.1%}", flush=True)

    print_results_table(results)
    plot_gate_distributions(trained_models, LAMBDAS)
    print("Done. Open gate_distribution.png for the full gate analysis.\n", flush=True)


if __name__ == "__main__":
    main()
