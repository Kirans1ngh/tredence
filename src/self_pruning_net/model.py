# src/self_pruning_net/model.py
"""
PrunableMLP: A 3-layer Multi-Layer Perceptron for CIFAR-10 classification
where every linear operation uses PrunableLinear for end-to-end gate learning.

Architecture:
    Input (3072) → PrunableLinear → BN → ReLU
                 → PrunableLinear → BN → ReLU
                 → PrunableLinear → logits (10)

Design rationale:
  - BatchNorm between gate masking and ReLU stabilises training, especially
    important at high λ where aggressive pruning shrinks effective fan-out.
  - hidden_dim=512 gives enough parameters to demonstrate a clear sparsity
    vs. accuracy tradeoff without requiring a GPU.
  - MLP over CNN deliberately chosen to keep the per-weight gating story
    clean and interpretable.
"""

import torch
import torch.nn as nn

from .prunable_layer import PrunableLinear


class PrunableMLP(nn.Module):
    """
    3-layer MLP with PrunableLinear layers for CIFAR-10 classification.

    Parameters
    ----------
    input_dim : int
        Flattened image size. CIFAR-10: 32 × 32 × 3 = 3072.
    hidden_dim : int
        Width of both hidden layers.
    num_classes : int
        Number of output classes (10 for CIFAR-10).
    """

    def __init__(
        self,
        input_dim: int = 3072,
        hidden_dim: int = 512,
        num_classes: int = 10,
    ) -> None:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten spatial dims then pass through gated MLP."""
        x = x.view(x.size(0), -1)   # (B, C, H, W) → (B, 3072)
        return self.net(x)

    def network_sparsity(self, threshold: float = 0.1) -> float:
        """
        Mean sparsity ratio across all PrunableLinear layers.

        A single layer's ratio is the fraction of its gates below `threshold`.
        The network-level metric is the arithmetic mean, giving equal weight to
        each layer regardless of its parameter count.
        """
        ratios = [
            m.sparsity_ratio(threshold)
            for m in self.modules()
            if isinstance(m, PrunableLinear)
        ]
        return sum(ratios) / len(ratios) if ratios else 0.0

    def layer_sparsities(self, threshold: float = 0.1) -> dict[str, float]:
        """Return per-layer sparsity ratios keyed by module name."""
        return {
            name: module.sparsity_ratio(threshold)
            for name, module in self.named_modules()
            if isinstance(module, PrunableLinear)
        }

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        gate_params = sum(
            m.gate_scores.numel()
            for m in self.modules()
            if isinstance(m, PrunableLinear)
        )
        return {"total": total, "gate_params": gate_params, "weight_params": total - gate_params}
