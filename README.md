# Self-Pruning Neural Network — Tredence AI Internship Case Study

A neural network that **learns to prune itself during training** using learnable sigmoid gates over each weight connection.

## How it works

Each `PrunableLinear` layer has a `gate_scores` parameter (same shape as `weight`):

```
gates        = sigmoid(gate_scores)          # soft mask in (0, 1)
pruned_weight = weight * gates               # element-wise
output        = F.linear(x, pruned_weight, bias)
```

**Total loss:**
```
L = CrossEntropyLoss + λ × mean|sigmoid(gate_scores)|
```

The L1 penalty on gate values drives redundant connections toward 0 while task loss keeps necessary ones near 1 — producing a bimodal gate distribution.

## Run

```bash
pip install torch torchvision matplotlib numpy
python -u self_pruning_net.py
```

## Results (CIFAR-10, 30 epochs, CPU)

| Lambda | Test Accuracy | Sparsity (gates < 0.1) |
|--------|--------------|------------------------|
| 1e+00  | ~55%         | ~0%                    |
| 1e+01  | ~55%         | ~5%                    |
| 1e+02  | ~54%         | ~20%+                  |

## Why L1 on sigmoid gates?

`∂|σ(s)|/∂s = σ(s)·(1−σ(s))` — maximal at s=0, near-zero at extremes.
- Ambiguous gates (σ≈0.5) receive the **strongest** push toward 0
- Useful gates (σ≈1) receive **negligible** push — protected by CE loss
- Result: bimodal distribution, gates commit to ON or OFF

## Files

| File | Description |
|------|-------------|
| `self_pruning_net.py` | **Single-file implementation** (all you need) |
| `src/self_pruning_net/` | Modular version with unit tests |
| `tests/` | 20 pytest unit tests |
| `gate_distribution.png` | Gate value histogram + boxplot |
