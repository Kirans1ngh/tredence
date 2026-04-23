# src/self_pruning_net/losses.py
"""
Sparsity regularization loss for PrunableLinear networks.

Mathematical formulation:
    L_sparsity = Σ_layers  Σ_{i,j}  |σ(gate_scores[i,j])|
               = Σ_layers  ||σ(gate_scores)||_1

Why L1 on sigmoid gates drives sparsity (not L2, not L1 on raw weights):
  1. L1 on gates applies a constant gradient magnitude in the active region:
       ∂|σ(s)|/∂s = σ(s) · (1 − σ(s))
     This is maximised at s=0 (uncertain gate) and decays toward extremes,
     so the loss most aggressively resolves ambiguous gates — not useful ones.

  2. Gates that are already confidently ON (s >> 0, σ ≈ 1) receive near-zero
     gradient from the sparsity term → they are protected by the task loss.

  3. Gates that drift near σ ≈ 0.5 get the strongest push toward 0, and once
     below the threshold they stay pruned (flat sigmoid region).

  4. L1 on sigmoid (not raw weight) keeps the weight values intact for
     potential fine-tuning or structural analysis after training.
"""

import torch
import torch.nn as nn

from .prunable_layer import PrunableLinear


def sparsity_loss(model: nn.Module) -> torch.Tensor:
    """
    Compute the L1 sparsity penalty over all PrunableLinear layers.

    Parameters
    ----------
    model : nn.Module
        Any PyTorch module (or a single PrunableLinear layer). Non-prunable
        sub-modules are silently ignored.

    Returns
    -------
    torch.Tensor
        Scalar tensor. Returns 0.0 on the model's device if no PrunableLinear
        layers are present (safe to add to any loss without changing behavior).

    Examples
    --------
    >>> model = nn.Sequential(PrunableLinear(128, 64), PrunableLinear(64, 10))
    >>> loss = cross_entropy + lambda_sparsity * sparsity_loss(model)
    """
    first_param = next((p for p in model.parameters()), None)
    device = first_param.device if first_param is not None else torch.device("cpu")
    total = torch.tensor(0.0, device=device)
    n_gates = 0

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)   # ∈ (0, 1)
            total = total + gates.abs().sum()            # L1 norm (gates are +, so abs is identity)
            n_gates += module.gate_scores.numel()

    # Normalise by gate count so lambda is scale-invariant (mean L1 per gate)
    if n_gates > 0:
        total = total / n_gates
    return total
