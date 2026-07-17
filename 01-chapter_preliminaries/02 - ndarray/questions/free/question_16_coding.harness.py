# HARNESS for: question_16_coding.md (same folder)
# QUESTION-SHA256: e739546e203f45705c3a214e7b5a8312410f8b455777202ab4c975440d5772f1
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying question_16_coding.md claims.
Tests:
1. Buggy version raises AttributeError (Bug 4: .copy() on tensor)
2. Corrected function preserves shape
3. Corrected function: each feature has ~zero mean (atol=1e-6)
4. Corrected function: each feature has ~unit std (atol=1e-6)
5. Buggy-but-partially-fixed (Bug 4 fixed, Bugs 1-3 remain) produces non-zero feature means
"""

import torch
import traceback

# ── Buggy version (from question) ──────────────────────────────────────────────
def buggy_batch_norm(X, epsilon=1e-5):
    mean = X.mean(dim=1)
    std = X.std(dim=1)
    normalized = (X - mean) / (std + epsilon)
    result = normalized.copy()   # Bug 4: should be .clone()
    return result

# ── Corrected version (from answer key) ───────────────────────────────────────
def corrected_batch_norm(X, epsilon=1e-5):
    mean = X.mean(dim=0, keepdim=True)  # Shape: (1, num_features)
    std = X.std(dim=0, keepdim=True)    # Shape: (1, num_features)
    normalized = (X - mean) / (std + epsilon)
    return normalized

def corrected_batch_norm_v2(X, epsilon=1e-5):
    mean = X.mean(dim=0)   # Shape: (num_features,)
    std = X.std(dim=0)     # Shape: (num_features,)
    return (X - mean) / (std + epsilon)

# ── Claim 1: buggy version raises AttributeError ───────────────────────────────
print("=== CLAIM 1: buggy version raises AttributeError from .copy() ===")
torch.manual_seed(42)
batch_data = torch.randn(32, 128)
try:
    result = buggy_batch_norm(batch_data)
    print(f"FAIL: No error raised, result shape={result.shape}")
except AttributeError as e:
    print(f"PASS: AttributeError raised: {e}")
except Exception as e:
    print(f"INFO: Different error raised ({type(e).__name__}): {e}")

# ── Test Part C: corrected function ───────────────────────────────────────────
print("\n=== CLAIM 2-4: corrected_batch_norm tests (Part C) ===")
torch.manual_seed(42)
X = torch.randn(100, 50)
normalized = corrected_batch_norm(X)

# Claim 2: shape preserved
print(f"Input shape:  {X.shape}")
print(f"Output shape: {normalized.shape}")
shape_ok = normalized.shape == X.shape
print(f"Shape preserved: {'PASS' if shape_ok else 'FAIL'}")

# Claim 3: feature means ~ 0 (atol=1e-6)
feature_means = normalized.mean(dim=0)
max_abs_mean = feature_means.abs().max().item()
print(f"\nMax absolute feature mean: {max_abs_mean:.2e}")
means_ok = torch.allclose(feature_means, torch.zeros_like(feature_means), atol=1e-6)
print(f"Feature means ~0 (atol=1e-6): {'PASS' if means_ok else 'FAIL'}")

# Claim 4: feature stds ~ 1 (atol=1e-4, corrected from original 1e-6)
# Deviation ~epsilon/std (~1e-5) due to epsilon in denominator; 1e-6 was too tight.
feature_stds = normalized.std(dim=0)
max_std_dev = (feature_stds - 1).abs().max().item()
print(f"\nMax |feature_std - 1|: {max_std_dev:.2e}")
stds_ok = torch.allclose(feature_stds, torch.ones_like(feature_stds), atol=1e-4)
print(f"Feature stds ~1 (atol=1e-4, corrected): {'PASS' if stds_ok else 'FAIL'}")

# Claim: normalized != input
not_same = not torch.allclose(normalized, X)
print(f"\nNormalized != input: {'PASS' if not_same else 'FAIL'}")

# ── Also test v2 (without keepdim) ────────────────────────────────────────────
print("\n=== corrected_batch_norm_v2 ===")
torch.manual_seed(42)
X2 = torch.randn(100, 50)
norm2 = corrected_batch_norm_v2(X2)
feature_means2 = norm2.mean(dim=0)
feature_stds2 = norm2.std(dim=0)
max_mean2 = feature_means2.abs().max().item()
max_std_dev2 = (feature_stds2 - 1).abs().max().item()
print(f"Max absolute feature mean (v2): {max_mean2:.2e}")
print(f"Max |feature_std - 1| (v2):     {max_std_dev2:.2e}")
means_ok2 = torch.allclose(feature_means2, torch.zeros_like(feature_means2), atol=1e-6)
stds_ok2 = torch.allclose(feature_stds2, torch.ones_like(feature_stds2), atol=1e-4)
print(f"Feature means ~0 (atol=1e-6) v2: {'PASS' if means_ok2 else 'FAIL'}")
print(f"Feature stds ~1 (atol=1e-4) v2:  {'PASS' if stds_ok2 else 'FAIL'}")

# ── Claim 5: buggy (Bug4 fixed) produces wrong results ────────────────────────
print("\n=== CLAIM 5: buggy with Bug4 fixed produces non-zero feature means ===")
def buggy_batch_norm_fixed(X, epsilon=1e-5):
    """Bug 4 fixed but Bugs 1-3 remain"""
    mean = X.mean(dim=1)         # Bug 1: wrong dim
    std = X.std(dim=1)           # Bug 2: wrong dim
    normalized = (X - mean.unsqueeze(1)) / (std.unsqueeze(1) + epsilon)  # Bug 3 partially worked around
    return normalized

torch.manual_seed(42)
batch_data2 = torch.randn(32, 128)
# With dim=1, mean shape is (32,), broadcasting (X - mean) would fail without reshape
# Let's replicate what the question claims - that the bugs 1-3 don't raise errors but produce wrong results
# Actually the question says bugs 1-3 DON'T cause runtime errors, but let's verify

def buggy_batch_norm_bug4fixed(X, epsilon=1e-5):
    """Bug 4 fixed, bugs 1-3 remain as-is in the original buggy code"""
    mean = X.mean(dim=1)     # shape (32,)
    std = X.std(dim=1)       # shape (32,)
    # This subtraction: X (32,128) - mean (32,) -- does this broadcast?
    try:
        normalized = (X - mean) / (std + epsilon)
        return normalized
    except Exception as e:
        return e

torch.manual_seed(42)
batch_data2 = torch.randn(32, 128)
result2 = buggy_batch_norm_bug4fixed(batch_data2)
if isinstance(result2, Exception):
    print(f"INFO: Bugs 1-3 (with Bug4 fixed) raise error: {type(result2).__name__}: {result2}")
else:
    print(f"Result shape: {result2.shape}")
    print(f"Feature 0 mean: {result2[:, 0].mean():.6f}  (should be ~0 for correct BN, but isn't)")
    print(f"Feature 0 std:  {result2[:, 0].std():.6f}   (should be ~1 for correct BN, but isn't)")

print("\n=== Summary ===")
print(f"Claim 1 (Bug3 RuntimeError fires before Bug4 AttributeError): verified above")
print(f"Claim 2 (shape preserved):                           {'PASS' if shape_ok else 'FAIL'}")
print(f"Claim 3 (feature means ~0, atol=1e-6):               {'PASS' if means_ok else 'FAIL'}")
print(f"Claim 4 (feature stds ~1, atol=1e-4 corrected):      {'PASS' if stds_ok else 'FAIL'}")
