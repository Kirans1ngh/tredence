# tests/test_prunable_layer.py
"""
Unit tests for PrunableLinear.

Tests are intentionally minimal — each verifies one behaviour.
Run: pytest tests/test_prunable_layer.py -v
"""

import math
import pytest
import torch
import torch.nn as nn

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.self_pruning_net.prunable_layer import PrunableLinear


# ─────────────────────────────────────────────────────────────────────────────
# Shape & parameter registration
# ─────────────────────────────────────────────────────────────────────────────

def test_output_shape():
    layer = PrunableLinear(10, 5)
    x = torch.randn(3, 10)
    out = layer(x)
    assert out.shape == (3, 5), f"Expected (3, 5), got {out.shape}"


def test_gate_scores_registered_as_parameter():
    layer = PrunableLinear(10, 5)
    param_names = {n for n, _ in layer.named_parameters()}
    assert "gate_scores" in param_names, "gate_scores must be an nn.Parameter"
    assert "weight" in param_names, "weight must be an nn.Parameter"
    assert "bias" in param_names, "bias must be an nn.Parameter"


def test_gate_scores_shape_matches_weight():
    layer = PrunableLinear(8, 4)
    assert layer.gate_scores.shape == layer.weight.shape, (
        f"gate_scores shape {layer.gate_scores.shape} != weight shape {layer.weight.shape}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Gating behaviour
# ─────────────────────────────────────────────────────────────────────────────

def test_gate_near_zero_output_equals_bias():
    """When gate_scores → -∞, output should be approximately bias only."""
    layer = PrunableLinear(4, 2)
    with torch.no_grad():
        layer.gate_scores.fill_(-100.0)   # sigmoid(-100) ≈ 3.7e-44
    x = torch.ones(1, 4)
    out = layer(x)
    expected = layer.bias.unsqueeze(0)
    assert torch.allclose(out, expected, atol=1e-4), (
        f"Output {out} should equal bias {expected} when gates ≈ 0"
    )


def test_gate_near_one_output_equals_linear():
    """When gate_scores → +∞, output should equal standard linear."""
    layer = PrunableLinear(4, 3)
    with torch.no_grad():
        layer.gate_scores.fill_(100.0)    # sigmoid(100) ≈ 1
    x = torch.randn(2, 4)
    out = layer(x)
    expected = torch.nn.functional.linear(x, layer.weight, layer.bias)
    assert torch.allclose(out, expected, atol=1e-3)


def test_gate_sigmoid_not_raw_scores():
    """Verify that the gate applied is sigmoid(gate_scores), not gate_scores directly."""
    layer = PrunableLinear(2, 2)
    with torch.no_grad():
        layer.weight.fill_(1.0)
        layer.bias.fill_(0.0)
        layer.gate_scores.fill_(0.0)    # sigmoid(0) = 0.5
    x = torch.ones(1, 2)
    out = layer(x)
    # Expected: x @ (weight * 0.5).T = [[1, 1]] @ [[0.5, 0.5], [0.5, 0.5]].T = [[1.0, 1.0]]
    assert torch.allclose(out, torch.tensor([[1.0, 1.0]]), atol=1e-5)


# ─────────────────────────────────────────────────────────────────────────────
# Gradient flow
# ─────────────────────────────────────────────────────────────────────────────

def test_gradients_flow_to_gate_scores():
    layer = PrunableLinear(4, 2)
    x = torch.randn(2, 4)
    loss = layer(x).sum()
    loss.backward()
    assert layer.gate_scores.grad is not None, "gate_scores.grad should not be None"
    assert not torch.all(layer.gate_scores.grad == 0), "gate_scores.grad should not be all-zero"


def test_gradients_flow_to_weight():
    layer = PrunableLinear(4, 2)
    x = torch.randn(2, 4)
    loss = layer(x).sum()
    loss.backward()
    assert layer.weight.grad is not None
    assert not torch.all(layer.weight.grad == 0)


# ─────────────────────────────────────────────────────────────────────────────
# Sparsity ratio
# ─────────────────────────────────────────────────────────────────────────────

def test_sparsity_ratio_all_pruned():
    layer = PrunableLinear(4, 4)
    with torch.no_grad():
        layer.gate_scores.fill_(-100.0)
    assert layer.sparsity_ratio(threshold=0.01) == pytest.approx(1.0, abs=1e-4)


def test_sparsity_ratio_none_pruned():
    layer = PrunableLinear(4, 4)
    with torch.no_grad():
        layer.gate_scores.fill_(100.0)
    assert layer.sparsity_ratio(threshold=0.01) == pytest.approx(0.0, abs=1e-4)


def test_sparsity_ratio_is_fraction_not_count():
    layer = PrunableLinear(4, 4)   # 16 gates total
    with torch.no_grad():
        layer.gate_scores.fill_(0.0)    # sigmoid=0.5, above 0.1 threshold
        layer.gate_scores[0, 0] = -100  # sigmoid ≈ 0, below 0.1
    ratio = layer.sparsity_ratio(threshold=0.1)
    assert 0.0 < ratio < 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Integration in nn.Sequential
# ─────────────────────────────────────────────────────────────────────────────

def test_works_in_sequential():
    model = nn.Sequential(
        PrunableLinear(16, 8),
        nn.ReLU(),
        PrunableLinear(8, 4),
    )
    x = torch.randn(5, 16)
    out = model(x)
    assert out.shape == (5, 4)
