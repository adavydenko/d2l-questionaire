# HARNESS for: question_10_coding_medium.md (same folder)
# QUESTION-SHA256: 497f62006a35bdb7bf4ca222970e630a35b0841d19bfed16b4f2e90a5b71d407
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying question_10_coding_medium.md (batch normalization bug fix).
No randomness in the question's code, so no seeds needed.
"""

import matplotlib
matplotlib.use('Agg')
import torch
import numpy as np

# ── Corrected implementation from the answer key ──────────────────────────────

def batch_normalize(X, gamma=None, beta=None, epsilon=1e-8):
    """
    Perform batch normalization on input tensor X.

    Args:
        X: Input tensor of shape (N, D) where N is batch size, D is feature dimension
        gamma: Scale parameter of shape (D,) or scalar. If None, defaults to 1.0
        beta: Shift parameter of shape (D,) or scalar. If None, defaults to 0.0
        epsilon: Small constant for numerical stability

    Returns:
        normalized: Batch normalized tensor of same shape as X
        mean: Batch mean for each feature (shape: (D,))
        var: Batch variance for each feature (shape: (D,))
    """
    # Input validation
    if not isinstance(X, torch.Tensor):
        raise TypeError("Input X must be a PyTorch tensor")

    if X.dim() != 2:
        raise ValueError(f"Input X must be 2D tensor, got shape {X.shape}")

    if epsilon <= 0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")

    N, D = X.shape

    if N < 2:
        raise ValueError(f"Batch size must be at least 2 for meaningful statistics, got {N}")

    # FIX 1: dim=0 (across batch) → shape (D,)
    batch_mean = torch.mean(X, dim=0)

    # FIX 2: dim=0, unbiased=False (population variance)
    batch_var = torch.var(X, dim=0, unbiased=False)

    # FIX 3: subtract mean, not add
    X_normalized = (X - batch_mean) / torch.sqrt(batch_var + epsilon)

    # FIX 4: proper gamma/beta handling
    if gamma is None:
        gamma = 1.0
    if beta is None:
        beta = 0.0

    if not isinstance(gamma, torch.Tensor):
        gamma = torch.tensor(gamma, dtype=X.dtype, device=X.device)
    if not isinstance(beta, torch.Tensor):
        beta = torch.tensor(beta, dtype=X.dtype, device=X.device)

    if gamma.numel() == 1:
        gamma = gamma.expand(D)
    elif gamma.shape != (D,):
        raise ValueError(f"gamma must be scalar or shape ({D},), got {gamma.shape}")

    if beta.numel() == 1:
        beta = beta.expand(D)
    elif beta.shape != (D,):
        raise ValueError(f"beta must be scalar or shape ({D},), got {beta.shape}")

    # FIX 5: + beta, not - beta
    result = gamma * X_normalized + beta

    return result, batch_mean, batch_var


# ── Test data ─────────────────────────────────────────────────────────────────

X = torch.tensor([[1.0, 2.0, 3.0, 4.0],
                  [2.0, 3.0, 4.0, 5.0],
                  [3.0, 4.0, 5.0, 6.0]])

result, mean, var = batch_normalize(X)

# ── Claim 1: mean shape and values ───────────────────────────────────────────
print("=== Claim 1: batch_mean ===")
print(f"mean shape: {mean.shape}")          # Expected: (4,)
expected_mean = torch.tensor([2.0, 3.0, 4.0, 5.0])
print(f"mean values: {mean}")
print(f"Expected mean: {expected_mean}")
print(f"Mean close? {torch.allclose(mean, expected_mean, atol=1e-6)}")

# ── Claim 2: var shape and values ─────────────────────────────────────────────
print("\n=== Claim 2: batch_var ===")
print(f"var shape: {var.shape}")            # Expected: (4,)
expected_var = torch.tensor([2/3, 2/3, 2/3, 2/3])
print(f"var values: {var}")
print(f"Expected var: {expected_var}")
print(f"Var close? {torch.allclose(var, expected_var, atol=1e-6)}")

# ── Claim 3: result shape ─────────────────────────────────────────────────────
print("\n=== Claim 3: result shape ===")
print(f"Result shape: {result.shape}")     # Expected: (3, 4)

# ── Claim 4: normalized output values ────────────────────────────────────────
print("\n=== Claim 4: normalized output values ===")
print(f"Result:\n{result}")
# Expected: [[-1.225, -1.225, -1.225, -1.225],
#            [ 0.000,  0.000,  0.000,  0.000],
#            [ 1.225,  1.225,  1.225,  1.225]]
expected_result = torch.tensor([[-1.2247, -1.2247, -1.2247, -1.2247],
                                 [ 0.0000,  0.0000,  0.0000,  0.0000],
                                 [ 1.2247,  1.2247,  1.2247,  1.2247]])
print(f"Expected (approx):\n{expected_result}")
print(f"Result close to expected? {torch.allclose(result, expected_result, atol=1e-3)}")

# ── Claim 5: result mean ~0 ───────────────────────────────────────────────────
print("\n=== Claim 5: result mean ~0 ===")
result_mean = torch.mean(result, dim=0)
print(f"Result mean (should be ~0): {result_mean}")
print(f"Normalized correctly? {torch.allclose(result_mean, torch.zeros_like(result_mean), atol=1e-6)}")

# ── Claim 6: result var ~1 ────────────────────────────────────────────────────
print("\n=== Claim 6: result var ~1 ===")
result_var = torch.var(result, dim=0, unbiased=False)
print(f"Result var (should be ~1): {result_var}")
print(f"Unit variance? {torch.allclose(result_var, torch.ones_like(result_var), atol=1e-3)}")

# ── Claim 7: custom gamma and beta ────────────────────────────────────────────
print("\n=== Claim 7: custom gamma and beta ===")
gamma = torch.tensor([2.0, 0.5, 1.5, 0.8])
beta = torch.tensor([1.0, -1.0, 0.5, -0.5])
result2, mean2, var2 = batch_normalize(X, gamma=gamma, beta=beta)
normalized = (X - mean) / torch.sqrt(var + 1e-8)
expected_result2 = gamma * normalized + beta
print(f"Manual calculation matches? {torch.allclose(result2, expected_result2, atol=1e-6)}")

# ── Claim 8: error handling ───────────────────────────────────────────────────
print("\n=== Claim 8: error handling ===")

# TypeError for list input
try:
    batch_normalize([[1, 2], [3, 4]])
    print("ERROR: Should have raised TypeError")
except TypeError as e:
    print(f"Correctly caught TypeError: {e}")

# ValueError for 1D tensor
try:
    batch_normalize(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    print("ERROR: Should have raised ValueError for dimensions")
except ValueError as e:
    print(f"Correctly caught ValueError (dim): {e}")

# ValueError for batch_size=1
try:
    batch_normalize(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    print("ERROR: Should have raised ValueError for batch size")
except ValueError as e:
    print(f"Correctly caught ValueError (batch): {e}")

print("\n=== All checks complete ===")
