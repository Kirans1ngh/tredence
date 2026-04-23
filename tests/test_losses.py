# tests/test_losses.py
"""
Unit tests for the sparsity_loss function.

Run: pytest tests/test_losses.py -v
"""

import pytest
import torch
import torch.nn as nn

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.self_pruning_net.prunable_layer import PrunableLinear
from src.self_pruning_net.losses import sparsity_loss


def test_sparsity_loss_is_scalar():
    model = nn.Sequential(PrunableLinear(4, 8), PrunableLinear(8, 2))
    loss = sparsity_loss(model)
    assert loss.shape == torch.Size([]), f"Expected scalar, got shape {loss.shape}"


def test_sparsity_loss_is_positive_with_prunable_layers():
    model = nn.Sequential(PrunableLinear(4, 8))
    loss = sparsity_loss(model)
    assert loss.item() > 0.0, "Sparsity loss must be > 0 when gates are non-zero"


def test_sparsity_loss_is_zero_for_plain_linear():
    """No PrunableLinear → loss should be exactly 0."""
    model = nn.Linear(4, 8)
    loss = sparsity_loss(model)
    assert loss.item() == pytest.approx(0.0), "Non-prunable model should give 0 sparsity loss"


def test_sparsity_loss_decreases_when_gates_collapse():
    layer = PrunableLinear(8, 8)
    loss_before = sparsity_loss(layer).item()
    with torch.no_grad():
        layer.gate_scores.fill_(-10.0)    # sigmoid(-10) ≈ 4.5e-5
    loss_after = sparsity_loss(layer).item()
    assert loss_after < loss_before, (
        f"Loss should decrease when gates collapse: before={loss_before:.4f}, after={loss_after:.6f}"
    )


def test_sparsity_loss_increases_when_gates_saturate():
    layer = PrunableLinear(4, 4)
    with torch.no_grad():
        layer.gate_scores.fill_(-10.0)    # gates ≈ 0
    loss_low = sparsity_loss(layer).item()
    with torch.no_grad():
        layer.gate_scores.fill_(10.0)     # gates ≈ 1
    loss_high = sparsity_loss(layer).item()
    assert loss_high > loss_low, (
        "Sparsity loss should be larger when gates are near 1"
    )


def test_sparsity_loss_is_mean_normalised():
    """Loss is mean gate value across all gates — should be in (0, 1)."""
    l1 = PrunableLinear(4, 8)
    l2 = PrunableLinear(8, 2)
    combined = nn.Sequential(l1, l2)
    loss = sparsity_loss(combined).item()
    # Normalised loss: mean sigmoid value over all gates, ∈ (0, 1)
    assert 0.0 < loss < 1.0, f"Normalised loss should be in (0,1), got {loss}"
    # At init (gate_scores=0), sigmoid(0)=0.5 → mean ≈ 0.5
    assert abs(loss - 0.5) < 0.01, f"At init all gates = 0.5, expected ~0.5, got {loss}"


def test_sparsity_loss_has_gradient():
    """Verify that loss.backward() produces gradients on gate_scores."""
    layer = PrunableLinear(4, 4)
    loss = sparsity_loss(layer)
    loss.backward()
    assert layer.gate_scores.grad is not None
    assert not torch.all(layer.gate_scores.grad == 0)


def test_sparsity_loss_ignores_non_prunable_sublayers():
    """A model mixing Linear and PrunableLinear — only PrunableLinear contributes."""
    prunable = PrunableLinear(4, 8)
    plain = nn.Linear(8, 2)
    model = nn.Sequential(prunable, plain)
    loss_model = sparsity_loss(model)
    loss_prunable_only = sparsity_loss(prunable)
    assert loss_model.item() == pytest.approx(loss_prunable_only.item(), rel=1e-5)
