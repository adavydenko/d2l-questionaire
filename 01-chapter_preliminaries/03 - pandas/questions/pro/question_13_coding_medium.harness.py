# HARNESS for: question_13_coding_medium.md (same folder)
# QUESTION-SHA256: 5f0510229fd30ce835dd345c94c9521cdfd4b7f523d25d83d33cbb674fe8f934
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for question_13_coding_medium.md
Verifies the corrected preprocessing pipeline and predicted outputs.
"""
import pandas as pd
import torch

# ------------------------------------------------------------------ #
# Corrected code from the answer key                                   #
# ------------------------------------------------------------------ #

# Create sample data
data = pd.DataFrame({
    'Hours': [2.5, None, 4.0, 1.5],
    'Subject': ['Math', 'Science', None, 'Math'],
    'Grade': [85, 90, 78, 92]
})

# Separate inputs and targets (fixed: index 2, not 3)
inputs, targets = data.iloc[:, 0:2], data.iloc[:, 2]

# Handle missing values – correct order
inputs = pd.get_dummies(inputs, dummy_na=True)   # categorical first
inputs = inputs.fillna(inputs.mean())            # numerical after

# Convert to tensors
X = torch.tensor(inputs.to_numpy(dtype=float))
y = torch.tensor(targets.to_numpy(dtype=float))

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"X tensor:\n{X}")
print(f"y tensor: {y}")

# ------------------------------------------------------------------ #
# Explicit verification of claimed values                              #
# ------------------------------------------------------------------ #

print("\n--- Verification ---")

# Claim 1: X shape == [4, 4]
expected_X_shape = torch.Size([4, 4])
print(f"X shape claim [4, 4]: {'PASS' if X.shape == expected_X_shape else 'FAIL'} (got {X.shape})")

# Claim 2: y shape == [4]
expected_y_shape = torch.Size([4])
print(f"y shape claim [4]: {'PASS' if y.shape == expected_y_shape else 'FAIL'} (got {y.shape})")

# Claim 3: y tensor values [85., 90., 78., 92.]
expected_y = torch.tensor([85., 90., 78., 92.], dtype=torch.float64)
print(f"y tensor claim: {'PASS' if torch.allclose(y, expected_y) else 'FAIL'} (got {y})")

# Claim 4: X tensor values – check element-by-element (corrected values in answer key)
# Row 0: [2.5, 1.0, 0.0, 0.0]
# Row 1: [2.6667, 0.0, 1.0, 0.0]   <- NaN hours filled with mean, Subject=Science
# Row 2: [4.0, 0.0, 0.0, 1.0]      <- Hours=4.0 (not NaN), NaN subject dummy=1
# Row 3: [1.5, 1.0, 0.0, 0.0]
expected_X = torch.tensor([
    [2.5000, 1.0000, 0.0000, 0.0000],
    [2.6667, 0.0000, 1.0000, 0.0000],
    [4.0000, 0.0000, 0.0000, 1.0000],
    [1.5000, 1.0000, 0.0000, 0.0000],
], dtype=torch.float64)

# Mean of Hours = (2.5 + 4.0 + 1.5) / 3 = 2.6667
hours_mean = (2.5 + 4.0 + 1.5) / 3
print(f"Hours mean (expected ~2.6667): {hours_mean:.4f}")

print(f"X tensor claim (atol=1e-3): {'PASS' if torch.allclose(X, expected_X, atol=1e-3) else 'FAIL'}")
print(f"Actual X:\n{X}")
print(f"Expected X:\n{expected_X}")

# Print column layout for inspection
print(f"\nInputs columns after get_dummies: {list(inputs.columns)}")
