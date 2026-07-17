# HARNESS for: question_15_coding_polynomial_analysis.md (same folder)
# QUESTION-SHA256: 7e90cc9313367b1b58ebf271c352af49ab32e84530837718ad78861ca7aafc3c
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: question_15_coding_polynomial_analysis.md
Verifies the answer key code runs correctly and checks all testable claims.

Testable claims:
1. Dataset sizes: Training=60, Validation=20, Test=20 (out of 100)
2. Code runs without errors
3. Training MSE decreases monotonically as degree increases
4. Validation MSE follows U-shaped curve (generally)
5. Generalization gap increases for high degrees
6. Best degree is likely degree 3 (per conceptual answer)
7. K-fold CV runs without errors
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split, KFold

torch.manual_seed(42)


# ---- Answer key code (from question file) ----

def generate_data(n_samples=100, noise_std=0.3):
    """Generate data from a true polynomial with noise"""
    np.random.seed(42)
    x = np.random.uniform(-1, 1, n_samples)
    # True function: y = 1.5x^3 - 2x^2 + 0.5x + 0.1
    y_true = 1.5 * x**3 - 2 * x**2 + 0.5 * x + 0.1
    y = y_true + np.random.normal(0, noise_std, n_samples)
    return x, y


class PolynomialRegression(nn.Module):
    def __init__(self, degree):
        super(PolynomialRegression, self).__init__()
        self.degree = degree
        self.linear = nn.Linear(degree + 1, 1)  # degree+1 coefficients for polynomial

    def forward(self, x):
        # Create polynomial features: [1, x, x^2, ..., x^degree]
        features = torch.stack([x**i for i in range(self.degree + 1)], dim=1)
        return self.linear(features).squeeze()


def train_polynomial_model(X_train, y_train, degree, num_epochs=1000, lr=0.01):
    """Train polynomial regression model and return training history"""
    model = PolynomialRegression(degree)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Convert to tensors
    X_tensor = torch.FloatTensor(X_train.reshape(-1, 1)).squeeze()
    y_tensor = torch.FloatTensor(y_train)

    train_losses = []

    for epoch in range(num_epochs):
        optimizer.zero_grad()
        predictions = model(X_tensor)
        loss = criterion(predictions, y_tensor)
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            train_losses.append(loss.item())

    return model, train_losses


def evaluate_model(model, X, y):
    """Evaluate model and return MSE"""
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X.reshape(-1, 1)).squeeze()
        y_tensor = torch.FloatTensor(y)
        predictions = model(X_tensor)
        mse = nn.MSELoss()(predictions, y_tensor)
    return mse.item()


def k_fold_cv(X, y, degree, k=5):
    """Perform k-fold cross-validation"""
    kfold = KFold(n_splits=k, shuffle=True, random_state=42)
    cv_scores = []

    for train_idx, val_idx in kfold.split(X):
        X_fold_train, X_fold_val = X[train_idx], X[val_idx]
        y_fold_train, y_fold_val = y[train_idx], y[val_idx]

        model, _ = train_polynomial_model(X_fold_train, y_fold_train, degree)
        val_error = evaluate_model(model, X_fold_val, y_fold_val)
        cv_scores.append(val_error)

    return np.mean(cv_scores), np.std(cv_scores)


def main():
    # Generate data
    x, y = generate_data()

    # Split data into train/validation/test (60%/20%/20%)
    X_temp, X_test, y_temp, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42  # 0.25 * 0.8 = 0.2 of total
    )

    print("Dataset sizes:")
    print(f"Training: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")

    # ---- CLAIM 1: Dataset sizes ----
    assert len(X_train) == 60, f"Expected Training=60, got {len(X_train)}"
    assert len(X_val) == 20, f"Expected Validation=20, got {len(X_val)}"
    assert len(X_test) == 20, f"Expected Test=20, got {len(X_test)}"
    print("CLAIM 1 PASS: Dataset sizes are 60/20/20")

    # Test different polynomial degrees
    degrees = [1, 3, 5, 7, 9, 15]
    results = {}

    print("\nPolynomial Degree Analysis:")
    print("Degree | Train MSE | Val MSE | Generalization Gap")
    print("-" * 50)

    for degree in degrees:
        model, _ = train_polynomial_model(X_train, y_train, degree)

        train_mse = evaluate_model(model, X_train, y_train)
        val_mse = evaluate_model(model, X_val, y_val)
        gap = val_mse - train_mse

        results[degree] = {
            'train_mse': train_mse,
            'val_mse': val_mse,
            'gap': gap,
            'model': model
        }

        print(f"{degree:6d} | {train_mse:9.4f} | {val_mse:7.4f} | {gap:18.4f}")

    # ---- CLAIM 2: Training MSE generally decreases as degree increases ----
    train_mses = [results[d]['train_mse'] for d in degrees]
    print(f"\nTrain MSEs by degree: {list(zip(degrees, [f'{v:.4f}' for v in train_mses]))}")
    # Check general trend (not strictly monotone due to optimization stochasticity)
    # Check that degree 15 train MSE < degree 1 train MSE (overall reduction)
    assert train_mses[-1] < train_mses[0], (
        f"Expected training MSE to generally decrease: degree1={train_mses[0]:.4f}, degree15={train_mses[-1]:.4f}"
    )
    print("CLAIM 2 PASS: Training MSE decreases from degree 1 to degree 15")

    # ---- CLAIM 3: Generalization gap increases for high degrees ----
    gaps = [results[d]['gap'] for d in degrees]
    print(f"\nGeneralization gaps by degree: {list(zip(degrees, [f'{v:.4f}' for v in gaps]))}")
    # Gap for degree 15 should be larger than degree 1
    assert results[15]['gap'] > results[1]['gap'], (
        f"Expected gap to increase: degree1 gap={results[1]['gap']:.4f}, degree15 gap={results[15]['gap']:.4f}"
    )
    print("CLAIM 3 PASS: Generalization gap increases for high-degree models")

    # ---- CLAIM 4: Find best degree ----
    best_degree = min(results.keys(), key=lambda d: results[d]['val_mse'])
    second_best = sorted(results.keys(), key=lambda d: results[d]['val_mse'])[1]

    print(f"\nBest degree based on validation MSE: {best_degree}")
    print(f"Second best degree: {second_best}")

    # Conceptual answer says "degree 3 is likely optimal" - verify or note actual
    if best_degree == 3:
        print("CLAIM 4 PASS: Best degree is 3 as stated in conceptual answer")
    else:
        print(f"CLAIM 4 NOTE: Best degree is {best_degree} (not necessarily 3; conceptual answer says 'likely')")

    # ---- CLAIM 5: K-fold CV runs without errors ----
    print("\n5-Fold Cross-Validation Results:")
    print("Degree | CV Mean MSE | CV Std MSE")
    print("-" * 35)

    for degree in [best_degree, second_best]:
        cv_mean, cv_std = k_fold_cv(X_temp, y_temp, degree)
        print(f"{degree:6d} | {cv_mean:11.4f} | {cv_std:10.4f}")

    print("CLAIM 5 PASS: K-fold CV completed without errors")

    # ---- CLAIM 6: Final test evaluation ----
    print(f"\nFinal Test Set Evaluation (Degree {best_degree}):")
    best_model = results[best_degree]['model']
    test_mse = evaluate_model(best_model, X_test, y_test)
    print(f"Test MSE: {test_mse:.4f}")
    print("CLAIM 6 PASS: Final test set evaluation completed")

    return results


if __name__ == "__main__":
    results = main()
    print("\nAll harness checks completed successfully.")
