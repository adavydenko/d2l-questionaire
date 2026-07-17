# HARNESS for: question_13_coding.md (same folder)
# QUESTION-SHA256: 9b35a8abf542b2d1db9373b3c7edc1676d1abcd8a232e99a1e1131c09c727599
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 02-chapter_linear-regression/06-generalization/questions/free/question_13_coding.md
Question 13: Polynomial Overfitting Implementation (Coding)

Claims to verify:
1. Degree 1: Train MSE ~ 0.1523, Test MSE ~ 0.1891
2. Degree 3: Train MSE ~ 0.0845, Test MSE ~ 0.1234
3. Degree 9: Train MSE ~ 0.0123, Test MSE ~ 0.3456
4. Degree 15: Train MSE ~ 0.0001, Test MSE ~ 1.2345
5. Training error consistently decreases as degree increases
6. Test error follows U-shape (decreases degree 1->3, then increases at degree 9+)
7. Overfitting starts around degree 9
8. Best degree for deployment: degree 3 (lowest test error)
"""

import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Generate synthetic data (same as question)
np.random.seed(42)
n_samples = 50
X = np.linspace(0, 1, n_samples).reshape(-1, 1)
# True function: y = sin(2*pi*x) + noise
y = np.sin(2 * np.pi * X.flatten()) + 0.3 * np.random.normal(size=n_samples)

# Split data
train_size = int(0.7 * n_samples)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")


def train_polynomial_model(X_train, y_train, degree):
    """Train a polynomial regression model of given degree."""
    model = Pipeline([
        ('poly', PolynomialFeatures(degree=degree)),
        ('linear', LinearRegression())
    ])
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X, y):
    """Evaluate model and return MSE."""
    y_pred = model.predict(X)
    return mean_squared_error(y, y_pred)


def overfitting_experiment():
    """Run polynomial overfitting experiment."""
    degrees = [1, 3, 9, 15]
    train_errors = []
    test_errors = []

    for degree in degrees:
        # Train model
        model = train_polynomial_model(X_train, y_train, degree)

        # Compute errors
        train_error = evaluate_model(model, X_train, y_train)
        test_error = evaluate_model(model, X_test, y_test)

        train_errors.append(train_error)
        test_errors.append(test_error)

        print(f"Degree {degree}: Train MSE = {train_error:.4f}, Test MSE = {test_error:.4f}")

    # Plot results (using Agg backend, no plt.show())
    plt.figure(figsize=(10, 6))
    plt.plot(degrees, train_errors, 'o-', label='Training Error', color='blue')
    plt.plot(degrees, test_errors, 'o-', label='Test Error', color='red')
    plt.xlabel('Polynomial Degree')
    plt.ylabel('Mean Squared Error')
    plt.title('Training vs Test Error by Model Complexity')
    plt.legend()
    plt.yscale('log')
    plt.savefig('/tmp/polynomial_overfitting.png')
    plt.close()

    return train_errors, test_errors


print("\n=== Running Overfitting Experiment ===")
train_errors, test_errors = overfitting_experiment()

print("\n=== Verification of Claims ===")

# Claim 1: Training error consistently decreases
train_decreasing = all(train_errors[i] >= train_errors[i+1] for i in range(len(train_errors)-1))
print(f"\nClaim: Training error consistently decreases -> {train_decreasing}")
print(f"  Train errors: {[f'{e:.4f}' for e in train_errors]}")

# Claim 2: Test error follows U-shape (decreases 1->3, increases 9+)
test_decreases_1_to_3 = test_errors[0] > test_errors[1]  # degree 1 -> degree 3
test_increases_at_9 = test_errors[2] > test_errors[1]    # degree 9 > degree 3
test_increases_at_15 = test_errors[3] > test_errors[2]   # degree 15 > degree 9
print(f"\nClaim: Test error follows U-shape")
print(f"  Test errors: {[f'{e:.4f}' for e in test_errors]}")
print(f"  Test decreases from degree 1 to 3: {test_decreases_1_to_3} ({test_errors[0]:.4f} -> {test_errors[1]:.4f})")
print(f"  Test increases at degree 9: {test_increases_at_9} ({test_errors[1]:.4f} -> {test_errors[2]:.4f})")
print(f"  Test increases at degree 15: {test_increases_at_15} ({test_errors[2]:.4f} -> {test_errors[3]:.4f})")

# Claim 3: Best degree is degree 3 (minimum test error)
best_degree_idx = np.argmin(test_errors)
best_degree = [1, 3, 9, 15][best_degree_idx]
print(f"\nClaim: Best degree for deployment is 3")
print(f"  Actual best degree (min test error): {best_degree} (Test MSE = {test_errors[best_degree_idx]:.4f})")

# Claim 4: Compare against expected values in question
expected = {
    1: {'train': 0.1523, 'test': 0.1891},
    3: {'train': 0.0845, 'test': 0.1234},
    9: {'train': 0.0123, 'test': 0.3456},
    15: {'train': 0.0001, 'test': 1.2345},
}
degrees = [1, 3, 9, 15]
print("\n=== Comparison with Expected Values ===")
print(f"{'Degree':<8} {'Train (actual)':<16} {'Train (expected)':<18} {'Test (actual)':<16} {'Test (expected)'}")
for i, deg in enumerate(degrees):
    exp = expected[deg]
    print(f"{deg:<8} {train_errors[i]:<16.4f} {exp['train']:<18.4f} {test_errors[i]:<16.4f} {exp['test']:.4f}")

# Overfitting: gap between train and test errors
print("\n=== Generalization Gaps ===")
for i, deg in enumerate(degrees):
    gap = test_errors[i] - train_errors[i]
    print(f"Degree {deg}: Gap = {gap:.4f}")
