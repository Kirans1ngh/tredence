# src/self_pruning_net/prunable_layer.py
"""
PrunableLinear: A drop-in replacement for nn.Linear with learnable soft weight masks.

Key design decisions:
  - gate_scores are a separate nn.Parameter (same shape as weight) so they participate
    fully in autograd and optimizer updates.
  - Forward: pruned_weight = weight * sigmoid(gate_scores)
    This preserves the weight values even when a gate is near 0, enabling easy
    fine-tuning or unmasking later.
  - L1 pressure on sigmoid(gate_scores) drives sparsity during training.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):
    """
    Linear layer with element-wise learnable sigmoid gates over the weight matrix.

    Parameters
    ----------
    in_features : int
        Size of each input sample.
    out_features : int
        Size of each output sample.

    Attributes
    ----------
    weight : nn.Parameter  shape (out_features, in_features)
    bias   : nn.Parameter  shape (out_features,)
    gate_scores : nn.Parameter  shape (out_features, in_features)
        Raw (pre-sigmoid) gate values. sigmoid(gate_scores) ∈ (0, 1) acts as
        a per-weight soft mask. Initialized to 0 → starting gates = 0.5.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # --- Parameters ---
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        # gate_scores: zero-init → sigmoid(0)=0.5 → moderate initial masking
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        self._reset_parameters()

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _reset_parameters(self) -> None:
        """Kaiming uniform for weight (same as nn.Linear default)."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
        nn.init.uniform_(self.bias, -bound, bound)
        # gate_scores deliberately left at 0

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute gated linear transform.

        Steps:
            1. gates = sigmoid(gate_scores)          ∈ (0, 1)^[out × in]
            2. pruned_weight = weight ⊙ gates        element-wise product
            3. return F.linear(x, pruned_weight, bias)

        Gradient flow:
            ∂loss/∂gate_scores = ∂loss/∂gates · σ'(gate_scores)
            σ' is non-zero everywhere → gradients always reach gate_scores.
        """
        gates = torch.sigmoid(self.gate_scores)   # (out_features, in_features)
        pruned_weight = self.weight * gates        # element-wise soft mask
        return F.linear(x, pruned_weight, self.bias)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def sparsity_ratio(self, threshold: float = 0.1) -> float:
        """Fraction of gates below threshold (considered pruned). Default 0.1 = 10%."""
        with torch.no_grad():
            gates = torch.sigmoid(self.gate_scores)
            return (gates < threshold).float().mean().item()

    def get_gates(self) -> torch.Tensor:
        """Return the current sigmoid-transformed gate values (detached)."""
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores).cpu()

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"sparsity={self.sparsity_ratio():.1%}"
        )
