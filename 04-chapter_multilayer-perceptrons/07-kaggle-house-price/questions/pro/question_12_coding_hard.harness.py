# HARNESS for: question_12_coding_hard.md (same folder)
# QUESTION-SHA256: 27303a59c1058f8ddb001e0499174975004859831ea02d1ccae0946636978b98
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying question_12_coding_hard.md
Chapter: 07-kaggle-house-price / pro
Topic: Custom Loss Functions (AsymmetricLoss, QuantileLoss, CombinedLoss, HuberLoss)
"""
import torch
import torch.nn as nn
import numpy as np

torch.manual_seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────────────────────
# Answer-key implementations
# ─────────────────────────────────────────────────────────────

class AsymmetricLoss(nn.Module):
    def __init__(self, alpha=0.7):
        super(AsymmetricLoss, self).__init__()
        self.alpha = alpha
        self.beta = 1 - alpha

    def forward(self, y_pred, y_true):
        residuals = y_true - y_pred
        loss = torch.where(
            residuals >= 0,
            self.alpha * residuals ** 2,
            self.beta * residuals ** 2
        )
        return torch.mean(loss)


class QuantileLoss(nn.Module):
    def __init__(self, quantile=0.5):
        super(QuantileLoss, self).__init__()
        self.quantile = quantile

    def forward(self, y_pred, y_true):
        residuals = y_true - y_pred
        loss = torch.where(
            residuals >= 0,
            self.quantile * residuals,
            (self.quantile - 1) * residuals
        )
        return torch.mean(loss)


class CombinedLoss(nn.Module):
    def __init__(self, mse_weight=0.5, asymmetric_weight=0.3, quantile_weight=0.2,
                 alpha=0.7, quantile=0.5):
        super(CombinedLoss, self).__init__()
        self.mse_weight = mse_weight
        self.asymmetric_weight = asymmetric_weight
        self.quantile_weight = quantile_weight

        self.mse_loss = nn.MSELoss()
        self.asymmetric_loss = AsymmetricLoss(alpha)
        self.quantile_loss = QuantileLoss(quantile)

        total_weight = mse_weight + asymmetric_weight + quantile_weight
        self.mse_weight /= total_weight
        self.asymmetric_weight /= total_weight
        self.quantile_weight /= total_weight

    def forward(self, y_pred, y_true):
        mse = self.mse_loss(y_pred, y_true)
        asymmetric = self.asymmetric_loss(y_pred, y_true)
        quantile = self.quantile_loss(y_pred, y_true)

        combined_loss = (self.mse_weight * mse +
                         self.asymmetric_weight * asymmetric +
                         self.quantile_weight * quantile)

        loss_components = {
            'mse': mse.item(),
            'asymmetric': asymmetric.item(),
            'quantile': quantile.item(),
            'combined': combined_loss.item()
        }
        return combined_loss, loss_components


class HuberLoss(nn.Module):
    def __init__(self, delta=1.0):
        super(HuberLoss, self).__init__()
        self.delta = delta

    def forward(self, y_pred, y_true):
        residuals = torch.abs(y_true - y_pred)
        loss = torch.where(
            residuals <= self.delta,
            0.5 * residuals ** 2,
            self.delta * residuals - 0.5 * self.delta ** 2
        )
        return torch.mean(loss)


# ─────────────────────────────────────────────────────────────
# Test data: simple controlled tensors
# ─────────────────────────────────────────────────────────────

# y_pred = [1.0, 2.0], y_true = [3.0, 1.0]
# residuals = y_true - y_pred = [2.0, -1.0]
#   r[0]=2.0 >= 0  → under-prediction  → alpha * 4.0
#   r[1]=-1.0 < 0  → over-prediction   → beta  * 1.0
y_pred = torch.tensor([1.0, 2.0])
y_true = torch.tensor([3.0, 1.0])

# ─────────────────────────────────────────────────────────────
# CLAIM 1: AsymmetricLoss with alpha=0.7
# Expected: mean(0.7*4.0, 0.3*1.0) = mean(2.8, 0.3) = 1.55
# ─────────────────────────────────────────────────────────────
asym = AsymmetricLoss(alpha=0.7)
asym_result = asym(y_pred, y_true)
expected_asym = (0.7 * 4.0 + 0.3 * 1.0) / 2.0  # = 1.55
print(f"CLAIM 1 - AsymmetricLoss(alpha=0.7): {asym_result.item():.6f}  (expected {expected_asym:.6f})")
assert abs(asym_result.item() - expected_asym) < 1e-5, f"FAIL: {asym_result.item()} != {expected_asym}"
print("  PASS")

# Additional: under-prediction larger than over-prediction (asymmetry check)
asym_sym = AsymmetricLoss(alpha=0.5)
asym_sym_result = asym_sym(y_pred, y_true)
expected_sym = (0.5 * 4.0 + 0.5 * 1.0) / 2.0  # = 1.25 (symmetric MSE/2 is not the same as nn.MSELoss)
print(f"CLAIM 1b - AsymmetricLoss(alpha=0.5) is symmetric (== 0.5*MSE): {asym_sym_result.item():.6f}  (expected {expected_sym:.6f})")
assert abs(asym_sym_result.item() - expected_sym) < 1e-5, f"FAIL"
print("  PASS")

# ─────────────────────────────────────────────────────────────
# CLAIM 2: QuantileLoss
# residuals = [2.0, -1.0]
# quantile=0.5:
#   r[0]=2.0 >= 0  → 0.5*2.0 = 1.0
#   r[1]=-1.0 < 0  → (0.5-1)*(-1.0) = (-0.5)*(-1.0) = 0.5
#   mean = (1.0 + 0.5)/2 = 0.75
# ─────────────────────────────────────────────────────────────
quant = QuantileLoss(quantile=0.5)
quant_result = quant(y_pred, y_true)
expected_quant = (0.5 * 2.0 + 0.5 * 1.0) / 2.0  # = 0.75
print(f"\nCLAIM 2 - QuantileLoss(quantile=0.5): {quant_result.item():.6f}  (expected {expected_quant:.6f})")
assert abs(quant_result.item() - expected_quant) < 1e-5, f"FAIL: {quant_result.item()} != {expected_quant}"
print("  PASS")

# quantile=0.9:
#   r[0]=2.0 >= 0  → 0.9*2.0 = 1.8
#   r[1]=-1.0 < 0  → (0.9-1)*(-1.0) = (-0.1)*(-1.0) = 0.1
#   mean = (1.8 + 0.1)/2 = 0.95
quant09 = QuantileLoss(quantile=0.9)
quant09_result = quant09(y_pred, y_true)
expected_quant09 = (0.9 * 2.0 + 0.1 * 1.0) / 2.0  # = 0.95
print(f"CLAIM 2b - QuantileLoss(quantile=0.9): {quant09_result.item():.6f}  (expected {expected_quant09:.6f})")
assert abs(quant09_result.item() - expected_quant09) < 1e-5, f"FAIL"
print("  PASS")

# ─────────────────────────────────────────────────────────────
# CLAIM 3: CombinedLoss weight normalization
# Default weights: mse=0.5, asym=0.3, quant=0.2 → total=1.0 → unchanged after normalization
# ─────────────────────────────────────────────────────────────
combined = CombinedLoss(mse_weight=0.5, asymmetric_weight=0.3, quantile_weight=0.2)
print(f"\nCLAIM 3 - CombinedLoss weight normalization:")
print(f"  mse_weight: {combined.mse_weight:.6f}  (expected 0.5)")
print(f"  asymmetric_weight: {combined.asymmetric_weight:.6f}  (expected 0.3)")
print(f"  quantile_weight: {combined.quantile_weight:.6f}  (expected 0.2)")
assert abs(combined.mse_weight - 0.5) < 1e-5, f"FAIL mse_weight"
assert abs(combined.asymmetric_weight - 0.3) < 1e-5, f"FAIL asymmetric_weight"
assert abs(combined.quantile_weight - 0.2) < 1e-5, f"FAIL quantile_weight"
print("  PASS")

# Non-unit total → weights should be renormalized
combined2 = CombinedLoss(mse_weight=1.0, asymmetric_weight=1.0, quantile_weight=1.0)
print(f"\nCLAIM 3b - CombinedLoss renormalization (equal weights):")
print(f"  mse_weight: {combined2.mse_weight:.6f}  (expected 0.333...)")
assert abs(combined2.mse_weight - 1/3) < 1e-5, f"FAIL"
print("  PASS")

# ─────────────────────────────────────────────────────────────
# CLAIM 4: CombinedLoss forward returns (tensor, dict) with correct keys
# ─────────────────────────────────────────────────────────────
combined_result, components = combined(y_pred, y_true)
print(f"\nCLAIM 4 - CombinedLoss returns dict with keys: {sorted(components.keys())}")
assert set(components.keys()) == {'mse', 'asymmetric', 'quantile', 'combined'}, f"FAIL: wrong keys"
print("  PASS")

# Verify combined = weighted sum of components
mse_val = nn.MSELoss()(y_pred, y_true).item()
asym_val = asym(y_pred, y_true).item()  # alpha=0.7
quant_val = quant(y_pred, y_true).item()  # quantile=0.5
expected_combined = 0.5 * mse_val + 0.3 * asym_val + 0.2 * quant_val
print(f"CLAIM 4b - CombinedLoss value: {combined_result.item():.6f}  (expected {expected_combined:.6f})")
assert abs(combined_result.item() - expected_combined) < 1e-5, f"FAIL: {combined_result.item()} != {expected_combined}"
print("  PASS")
print(f"  Components: mse={components['mse']:.6f}, asym={components['asymmetric']:.6f}, quant={components['quantile']:.6f}")

# ─────────────────────────────────────────────────────────────
# CLAIM 5: HuberLoss
# |residuals| = [2.0, 1.0], delta=1.0
#   r[0]=2.0 > 1.0 → delta*2.0 - 0.5*1.0 = 2.0 - 0.5 = 1.5
#   r[1]=1.0 <= 1.0 → 0.5*1.0^2 = 0.5
#   mean = (1.5 + 0.5)/2 = 1.0
# ─────────────────────────────────────────────────────────────
huber = HuberLoss(delta=1.0)
huber_result = huber(y_pred, y_true)
expected_huber = (1.5 + 0.5) / 2.0  # = 1.0
print(f"\nCLAIM 5 - HuberLoss(delta=1.0): {huber_result.item():.6f}  (expected {expected_huber:.6f})")
assert abs(huber_result.item() - expected_huber) < 1e-5, f"FAIL: {huber_result.item()} != {expected_huber}"
print("  PASS")

# ─────────────────────────────────────────────────────────────
# CLAIM 6: Asymmetry property – AsymmetricLoss with alpha>0.5 penalizes under-predictions more
# Create symmetric test: +1 error and -1 error
y_pred_sym = torch.tensor([0.0, 2.0])
y_true_sym = torch.tensor([1.0, 1.0])  # residuals: [1.0, -1.0]

asym_07 = AsymmetricLoss(alpha=0.7)
asym_03 = AsymmetricLoss(alpha=0.3)
result_07 = asym_07(y_pred_sym, y_true_sym)
result_03 = asym_03(y_pred_sym, y_true_sym)
print(f"\nCLAIM 6 - Asymmetry: alpha=0.7 > alpha=0.3 because under-pred weighted more")
print(f"  alpha=0.7 loss: {result_07.item():.6f}  (expected > alpha=0.3 loss)")
print(f"  alpha=0.3 loss: {result_03.item():.6f}")
# alpha=0.7: mean(0.7*1, 0.3*1) = 0.5  — wait, same because equal magnitude
# Actually: 0.7>0.5 means under penalized more → total loss is higher when alpha=0.7
# residuals = [1.0, -1.0]: under=1.0, over=-1.0
# alpha=0.7: mean(0.7, 0.3) = 0.5
# alpha=0.3: mean(0.3, 0.7) = 0.5  — also 0.5!
# Equal-magnitude case gives same total. Let's make unequal magnitudes:
y_pred_asym = torch.tensor([0.0])
y_true_asym = torch.tensor([2.0])  # residual = 2.0 (under-prediction)
r07_under = asym_07(y_pred_asym, y_true_asym).item()
r03_under = asym_03(y_pred_asym, y_true_asym).item()
print(f"  Under-prediction only: alpha=0.7 → {r07_under:.4f}, alpha=0.3 → {r03_under:.4f}")
print(f"  alpha=0.7 penalizes under-predictions more: {r07_under > r03_under}")
assert r07_under > r03_under, "FAIL: alpha=0.7 should penalize under-predictions more"
print("  PASS")

# ─────────────────────────────────────────────────────────────
# CLAIM 7: QuantileLoss with quantile=0.5 is equivalent to MAE/2
# ─────────────────────────────────────────────────────────────
quant_median = QuantileLoss(quantile=0.5)
mae_half = torch.mean(torch.abs(y_true - y_pred)).item() / 2.0
quant_median_result = quant_median(y_pred, y_true).item()
print(f"\nCLAIM 7 - QuantileLoss(0.5) == MAE/2: {quant_median_result:.6f} vs {mae_half:.6f}")
assert abs(quant_median_result - mae_half) < 1e-5, f"FAIL: {quant_median_result} != {mae_half}"
print("  PASS")

print("\n=== ALL CLAIMS VERIFIED ===")
