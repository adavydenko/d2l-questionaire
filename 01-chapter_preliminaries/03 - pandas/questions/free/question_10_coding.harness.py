# HARNESS for: question_10_coding.md (same folder)
# QUESTION-SHA256: 1f5d68757c8f3d25ec9ef1e76ff078c078892d46b25925bed5133bc5afe3c90d
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 01-chapter_preliminaries / 03 - pandas / free / question_10_coding.md
Verifies all testable claims about shapes and column structure after applying the 3 fixes.
"""
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')

# ─── Corrected code from the answer key ───────────────────────────────────────

data = {
    'Size': [1200, None, 800, 1500, None],
    'Type': ['House', 'Apartment', None, 'House', 'Condo'],
    'Price': [300000, 250000, 180000, 420000, 275000]
}
df = pd.DataFrame(data)

inputs = df.iloc[:, 0:2]   # Size and Type columns
targets = df.iloc[:, 2]    # Price column

# FIX 1: dummy_na=True
inputs_encoded = pd.get_dummies(inputs, dummy_na=True)

# FIX 2: fillna on encoded DataFrame
inputs_final = inputs_encoded.fillna(inputs_encoded.mean())

# FIX 3: .to_numpy(dtype=float)
X = torch.tensor(inputs_final.to_numpy(dtype=float))
y = torch.tensor(targets.to_numpy(dtype=float))

print(f"Input shape: {X.shape}")
print(f"Target shape: {y.shape}")

# ─── Claim checks ─────────────────────────────────────────────────────────────

print("\n--- Claim Verification ---")

# Claim 1: X shape is torch.Size([5, 5])
claim1_pass = (X.shape == torch.Size([5, 5]))
print(f"CLAIM 1 - X shape == torch.Size([5, 5]): {X.shape} -> {'PASS' if claim1_pass else 'FAIL'}")

# Claim 2: y shape is torch.Size([5])
claim2_pass = (y.shape == torch.Size([5]))
print(f"CLAIM 2 - y shape == torch.Size([5]): {y.shape} -> {'PASS' if claim2_pass else 'FAIL'}")

# Claim 3: column names are Size, Type_Apartment, Type_Condo, Type_House, Type_nan
print(f"\nActual columns in inputs_encoded: {list(inputs_encoded.columns)}")
expected_cols = {'Size', 'Type_Apartment', 'Type_Condo', 'Type_House', 'Type_nan'}
actual_cols = set(str(c) for c in inputs_encoded.columns)
claim3_pass = (expected_cols == actual_cols)
print(f"CLAIM 3 - columns {{Size, Type_Apartment, Type_Condo, Type_House, Type_nan}}: {'PASS' if claim3_pass else 'FAIL'}")
if not claim3_pass:
    print(f"  Expected: {sorted(expected_cols)}")
    print(f"  Actual:   {sorted(actual_cols)}")

# ─── Part C: handling missing target values ───────────────────────────────────

# Since Price has no NaN in this dataset, all 5 rows remain
mask = ~targets.isna()
inputs_final_clean = inputs_final[mask]
targets_clean = targets[mask]

X_clean = torch.tensor(inputs_final_clean.to_numpy(dtype=float))
y_clean = torch.tensor(targets_clean.to_numpy(dtype=float))

print(f"\nClean input shape: {X_clean.shape}")
print(f"Clean target shape: {y_clean.shape}")

# Claim 4: X_clean shape remains [5, 5] since no missing targets
claim4_pass = (X_clean.shape == torch.Size([5, 5]))
print(f"CLAIM 4 - X_clean shape == torch.Size([5, 5]): {X_clean.shape} -> {'PASS' if claim4_pass else 'FAIL'}")

# Claim 5: y_clean shape remains [5]
claim5_pass = (y_clean.shape == torch.Size([5]))
print(f"CLAIM 5 - y_clean shape == torch.Size([5]): {y_clean.shape} -> {'PASS' if claim5_pass else 'FAIL'}")

# ─── Summary ──────────────────────────────────────────────────────────────────
all_pass = all([claim1_pass, claim2_pass, claim3_pass, claim4_pass, claim5_pass])
print(f"\n=== ALL CLAIMS PASS: {all_pass} ===")
