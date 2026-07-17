# HARNESS for: question_09_medium_application.md (same folder)
# QUESTION-SHA256: 38cecf1d0c3db4af7d0d9209a647493312500b802827a04db7ce04a4da982520
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 01-chapter_preliminaries / 03 - pandas / pro / question_09_medium_application.md
Checks:
1. get_dummies columns: StudyHours, Subject_English, Subject_Math, Subject_Science,
   Previous_Grade_A, Previous_Grade_B, Previous_Grade_C, Previous_Grade_nan
2. No Subject_nan column (Subject has no missing values)
3. Mean imputation for StudyHours = ~5.27 hours
4. Tensor shape: X=(5,8), y=(5,)
5. Expected output table structure
"""

import pandas as pd
import torch
import io
import sys

# Step 1: Create the CSV in memory (simulating student_data.csv)
csv_content = """StudyHours,Subject,Previous_Grade,Final_Score
5.5,Math,A,92
NA,Science,B,78
7.2,Math,NA,85
3.1,English,C,71
NA,Science,NA,68
"""
data = pd.read_csv(io.StringIO(csv_content))

print("Original data:")
print(data)
print()

# Step 2: Separate inputs and targets
inputs = data.iloc[:, 0:3]    # StudyHours, Subject, Previous_Grade
targets = data.iloc[:, 3]     # Final_Score

# Step 3: Handle categorical missing values first
inputs = pd.get_dummies(inputs, dummy_na=True)
print("After one-hot encoding:")
print(inputs)
print()

# Step 4: Handle numerical missing values
inputs = inputs.fillna(inputs.mean())
print("After imputation:")
print(inputs)
print()

# Step 5: Convert to PyTorch tensors
X = torch.tensor(inputs.to_numpy(dtype=float))
y = torch.tensor(targets.to_numpy(dtype=float))

print(f"Tensor shapes: X={X.shape}, y={y.shape}")
print(f"X tensor:\n{X}")
print(f"y tensor: {y}")
print()

# ======= VERIFICATION CHECKS =======
print("=" * 60)
print("VERIFICATION CHECKS")
print("=" * 60)

# Check 1: Columns after get_dummies
inputs_raw = data.iloc[:, 0:3]
inputs_encoded = pd.get_dummies(inputs_raw, dummy_na=True)
actual_cols = list(inputs_encoded.columns)
print(f"\nClaim 1: Columns after get_dummies(dummy_na=True)")
print(f"  Actual columns: {actual_cols}")
expected_cols = ['StudyHours', 'Subject_English', 'Subject_Math', 'Subject_Science', 'Subject_nan',
                 'Previous_Grade_A', 'Previous_Grade_B', 'Previous_Grade_C', 'Previous_Grade_nan']
# Check if all expected columns are present
for col in expected_cols:
    present = col in actual_cols
    print(f"  Column '{col}' present: {present}")
print(f"  All expected columns present: {all(c in actual_cols for c in expected_cols)}")

# Check 2: Subject_nan column exists (all zeros, pandas 3.x always adds it)
print(f"\nClaim 2 (FIXED): 'Subject_nan' column is present with all zeros (pandas 3.x behavior)")
subject_nan_present = 'Subject_nan' in actual_cols
print(f"  'Subject_nan' present: {subject_nan_present} (expected: True in pandas 3.x)")
print(f"  PASS: {subject_nan_present}")
if subject_nan_present:
    all_zeros = (inputs_encoded['Subject_nan'] == 0).all()
    print(f"  Subject_nan all zeros: {all_zeros} (expected: True)")

# Check 3: Previous_Grade_nan column exists
print(f"\nClaim 3: 'Previous_Grade_nan' column exists")
pg_nan_present = 'Previous_Grade_nan' in actual_cols
print(f"  'Previous_Grade_nan' present: {pg_nan_present} (expected: True)")
print(f"  PASS: {pg_nan_present}")

# Check 4: Mean imputation value for StudyHours
inputs_imputed = inputs_encoded.fillna(inputs_encoded.mean())
study_hours_mean = data['StudyHours'].mean()
print(f"\nClaim 4: Mean imputation for StudyHours ~5.27")
print(f"  Actual StudyHours mean: {study_hours_mean:.4f}")
print(f"  Claimed: 5.27")
print(f"  PASS: {abs(study_hours_mean - 5.27) < 0.01}")

# Show imputed StudyHours values
print(f"  Imputed StudyHours column: {list(inputs_imputed['StudyHours'].round(4))}")

# Check 5: Tensor shapes (FIXED: X=(5,9) because Subject_nan column exists in pandas 3.x)
print(f"\nClaim 5 (FIXED): Tensor shapes X=(5,9), y=(5,)")
print(f"  Actual X shape: {X.shape} (expected: torch.Size([5, 9]))")
print(f"  Actual y shape: {y.shape} (expected: torch.Size([5]))")
print(f"  X shape PASS: {X.shape == torch.Size([5, 9])}")
print(f"  y shape PASS: {y.shape == torch.Size([5])}")

# Check 6: Expected output table values (spot check key rows)
print(f"\nClaim 6: Expected output table - checking key values")
print(f"  Row 0 (StudyHours=5.5, Math, A):")
row0 = inputs_imputed.iloc[0]
print(f"    StudyHours={row0['StudyHours']}, Subject_Math={row0['Subject_Math']}, Subject_English={row0['Subject_English']}, Subject_Science={row0['Subject_Science']}")
print(f"    Previous_Grade_A={row0['Previous_Grade_A']}, Previous_Grade_nan={row0['Previous_Grade_nan']}")
expected_row0 = {'StudyHours': 5.5, 'Subject_Math': True, 'Subject_English': False,
                 'Subject_Science': False, 'Previous_Grade_A': True, 'Previous_Grade_nan': False}
for k, v in expected_row0.items():
    match = (row0[k] == v) or (abs(float(row0[k]) - float(v)) < 0.01)
    print(f"    {k}={float(row0[k]):.2f} vs expected {float(v):.2f} -> PASS: {match}")

print(f"\n  Row 1 (StudyHours=NA->5.27, Science, B):")
row1 = inputs_imputed.iloc[1]
print(f"    StudyHours={row1['StudyHours']:.4f}, Subject_Science={row1['Subject_Science']}")
print(f"    Previous_Grade_B={row1['Previous_Grade_B']}, Previous_Grade_nan={row1['Previous_Grade_nan']}")
print(f"    StudyHours imputed correctly (~5.27): {abs(row1['StudyHours'] - 5.27) < 0.01}")

print(f"\n  Row 2 (StudyHours=7.2, Math, NA):")
row2 = inputs_imputed.iloc[2]
print(f"    StudyHours={row2['StudyHours']}, Subject_Math={row2['Subject_Math']}")
print(f"    Previous_Grade_nan={row2['Previous_Grade_nan']}")
print(f"    Previous_Grade_nan=True: {bool(row2['Previous_Grade_nan']) == True}")
