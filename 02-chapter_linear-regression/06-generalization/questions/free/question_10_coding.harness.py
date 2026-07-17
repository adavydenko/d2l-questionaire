# HARNESS for: question_10_coding.md (same folder)
# QUESTION-SHA256: f10269ed468b8de679c310883b559e47891b86ced36b241d2a013bff66db5f99
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 02-chapter_linear-regression/06-generalization/questions/free/question_10_coding.md
Question 10: Cross-Validation Implementation
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

# Reduce epochs to finish quickly while still testing behavior
# Question uses epochs=1000, we use 300 to stay under 60 seconds
EPOCHS = 300

# Generate synthetic data (same seed as question)
np.random.seed(42)
n_samples = 200
X = np.random.uniform(-2, 2, n_samples)
y = 2 * X**2 + 0.5 * X + 1 + np.random.normal(0, 0.3, n_samples)

class PolynomialRegression(nn.Module):
    def __init__(self, degree):
        super().__init__()
        self.degree = degree
        self.linear = nn.Linear(degree + 1, 1, bias=False)

    def forward(self, x):
        # Create polynomial features [1, x, x^2, ..., x^degree]
        features = []
        for i in range(self.degree + 1):
            features.append(torch.pow(x, i))
        poly_features = torch.cat(features, dim=1)
        return self.linear(poly_features)

def train_model(model, X_train, y_train, epochs=EPOCHS, lr=0.01):
    """Train polynomial regression model"""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    X_tensor = torch.FloatTensor(X_train).reshape(-1, 1)
    y_tensor = torch.FloatTensor(y_train).reshape(-1, 1)

    for epoch in range(epochs):
        optimizer.zero_grad()
        predictions = model(X_tensor)
        loss = criterion(predictions, y_tensor)
        loss.backward()
        optimizer.step()

    return model

def evaluate_model(model, X_val, y_val):
    """Evaluate model and return MSE loss"""
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_val).reshape(-1, 1)
        y_tensor = torch.FloatTensor(y_val).reshape(-1, 1)
        predictions = model(X_tensor)
        mse_loss = nn.MSELoss()(predictions, y_tensor)
        return mse_loss.item()

def k_fold_cv(X, y, degrees, k=5):
    """Perform k-fold cross-validation for different polynomial degrees"""
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    results = {}

    for degree in degrees:
        fold_errors = []

        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Create, train, and evaluate model
            model = PolynomialRegression(degree)
            model = train_model(model, X_train, y_train)
            val_error = evaluate_model(model, X_val, y_val)
            fold_errors.append(val_error)

        results[degree] = {
            'mean_error': np.mean(fold_errors),
            'std_error': np.std(fold_errors)
        }

    return results

# Test the implementation
degrees = [1, 2, 3, 5, 8, 10]
print(f"Running cross-validation with {EPOCHS} epochs (reduced from 1000 for speed)...")
results = k_fold_cv(X, y, degrees)

# Print results and identify best degree
print("\nCross-Validation Results:")
print("Degree | Mean Error ± Std")
print("-" * 25)

best_degree = None
best_error = float('inf')

for degree in degrees:
    mean_err = results[degree]['mean_error']
    std_err = results[degree]['std_error']
    print(f"{degree:6} | {mean_err:.4f} ± {std_err:.4f}")

    if mean_err < best_error:
        best_error = mean_err
        best_degree = degree

print(f"\nBest degree: {best_degree} (Error: {best_error:.4f})")

# Verify claims from answer key
print("\n=== CLAIM VERIFICATION ===")

# Claim 1: Best degree should be 2 (matches true quadratic function)
print(f"CLAIM 1 - Best degree is 2: {'PASS' if best_degree == 2 else f'FAIL (got {best_degree})'}")

# Claim 2: Degree 1 should have higher error than degree 2 (underfitting)
err_1 = results[1]['mean_error']
err_2 = results[2]['mean_error']
print(f"CLAIM 2 - Degree 1 error ({err_1:.4f}) > Degree 2 error ({err_2:.4f}): "
      f"{'PASS' if err_1 > err_2 else 'FAIL'}")

# Claim 3: Degrees > 2 should have higher error than degree 2 (overfitting)
degrees_gt2 = [d for d in degrees if d > 2]
all_gt = all(results[d]['mean_error'] > err_2 for d in degrees_gt2)
print(f"CLAIM 3 - All degrees > 2 have higher error than degree 2: {'PASS' if all_gt else 'FAIL'}")
for d in degrees_gt2:
    print(f"  Degree {d}: {results[d]['mean_error']:.4f} vs degree 2: {err_2:.4f} "
          f"({'>' if results[d]['mean_error'] > err_2 else '<='})")

# Code-runs-without-errors is verified by reaching this point
print("\nCODE EXECUTION: PASS (no exceptions raised)")
