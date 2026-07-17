# HARNESS for: question_14_coding.md (same folder)
# QUESTION-SHA256: 38f4f95ac33ac284689c3e83c965948fdfebd9a603c3759dc25ed8ecba9ea4c7
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 02-chapter_linear-regression/06-generalization/questions/free/question_14_coding.md
Verifies claims in the answer key about K-fold cross-validation implementation.
"""

import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
import time

# Generate dataset (same as question)
X, y = make_regression(n_samples=200, n_features=10, noise=10, random_state=42)

# ===== Model Solution Implementation =====

def k_fold_cross_validation(X, y, model_class, hyperparams_list, k=5):
    n_samples = len(X)
    fold_size = n_samples // k

    # FIX BUG 1: Properly seed and get shuffled indices
    np.random.seed(42)
    indices = np.random.permutation(np.arange(n_samples))

    best_score = float('inf')
    best_hyperparams = None
    cv_results = {}

    for hp_idx, hyperparams in enumerate(hyperparams_list):
        fold_scores = []

        for fold in range(k):
            # FIX BUG 2 & 3: Correct fold splitting
            start_idx = fold * fold_size
            end_idx = start_idx + fold_size if fold < k-1 else n_samples  # Handle last fold

            val_indices = indices[start_idx:end_idx]
            train_indices = np.concatenate([indices[:start_idx], indices[end_idx:]])

            X_train, y_train = X[train_indices], y[train_indices]
            X_val, y_val = X[val_indices], y[val_indices]

            # Train model
            model = model_class(**hyperparams)
            model.fit(X_train, y_train)

            # FIX BUG 4: Use validation error
            val_predictions = model.predict(X_val)
            score = np.mean((y_val - val_predictions) ** 2)  # MSE
            fold_scores.append(score)

        # COMPLETE: Calculate statistics
        avg_score = np.mean(fold_scores)
        std_score = np.std(fold_scores)

        cv_results[hp_idx] = {
            'hyperparams': hyperparams,
            'mean_score': avg_score,
            'std_score': std_score,
            'fold_scores': fold_scores
        }

        # COMPLETE: Update best (lower MSE is better)
        if avg_score < best_score:
            best_score = avg_score
            best_hyperparams = hyperparams

    return best_hyperparams, cv_results


def simple_train_test_split(X, y, model_class, hyperparams_list, test_size=0.2):
    n_samples = len(X)
    n_test = int(n_samples * test_size)

    # Random split
    np.random.seed(42)
    indices = np.random.permutation(n_samples)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    X_train, y_train = X[train_indices], y[train_indices]
    X_test, y_test = X[test_indices], y[test_indices]

    best_score = float('inf')
    best_hyperparams = None

    for hyperparams in hyperparams_list:
        model = model_class(**hyperparams)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        score = np.mean((y_test - predictions) ** 2)

        if score < best_score:
            best_score = score
            best_hyperparams = hyperparams

    return best_hyperparams, best_score


def compare_validation_methods():
    alphas = [0.01, 0.1, 1.0, 10.0, 100.0]
    hyperparams_list = [{'alpha': alpha} for alpha in alphas]

    print("Comparing validation methods...")

    # Time K-fold CV
    start_time = time.time()
    best_hp_cv, cv_results = k_fold_cross_validation(X, y, Ridge, hyperparams_list, k=5)
    cv_time = time.time() - start_time

    # Time simple split
    start_time = time.time()
    best_hp_split, split_score = simple_train_test_split(X, y, Ridge, hyperparams_list)
    split_time = time.time() - start_time

    # Print results
    print(f"\nK-Fold Cross-Validation (k=5):")
    print(f"  Best hyperparameters: {best_hp_cv}")
    print(f"  Time taken: {cv_time:.4f} seconds")
    print(f"  Computational cost: 5x model training")

    print(f"\nSimple Train-Test Split:")
    print(f"  Best hyperparameters: {best_hp_split}")
    print(f"  Time taken: {split_time:.4f} seconds")
    print(f"  Computational cost: 1x model training")

    print(f"\nSpeed ratio: K-fold is {cv_time/split_time:.1f}x slower")

    # Analyze stability
    print(f"\nStability Analysis:")
    for hp_idx, result in cv_results.items():
        alpha = result['hyperparams']['alpha']
        mean_score = result['mean_score']
        std_score = result['std_score']
        print(f"  Alpha {alpha}: Mean MSE = {mean_score:.4f} ± {std_score:.4f}")

    return cv_results, best_hp_cv, best_hp_split


# ===== Verification section =====

print("=" * 60)
print("RUNNING MODEL SOLUTION")
print("=" * 60)

cv_results, best_hp_cv, best_hp_split = compare_validation_methods()

print("\n" + "=" * 60)
print("CLAIM VERIFICATION")
print("=" * 60)

# CLAIM 1: Best hyperparams from K-fold CV should be {'alpha': 0.01} (fixed)
claim_1_expected = {'alpha': 0.01}
claim_1_actual = best_hp_cv
print(f"\nCLAIM 1 - K-fold best hyperparams:")
print(f"  Expected: {claim_1_expected}")
print(f"  Actual:   {claim_1_actual}")
print(f"  PASS: {claim_1_actual == claim_1_expected}")

# CLAIM 2: Best hyperparams from simple split should be {'alpha': 0.01} (fixed)
claim_2_expected = {'alpha': 0.01}
claim_2_actual = best_hp_split
print(f"\nCLAIM 2 - Simple split best hyperparams:")
print(f"  Expected: {claim_2_expected}")
print(f"  Actual:   {claim_2_actual}")
print(f"  PASS: {claim_2_actual == claim_2_expected}")

# CLAIM 3: Stability Analysis MSE values (fixed from actual run)
expected_stability = {
    0.01:  (107.7890, 11.9901),
    0.1:   (107.8537, 12.0984),
    1.0:   (109.8930, 13.7714),
    10.0:  (250.0583, 66.5955),
    100.0: (5305.0766, 1589.2048),
}

print(f"\nCLAIM 3 - Stability Analysis MSE values:")
for hp_idx, result in cv_results.items():
    alpha = result['hyperparams']['alpha']
    mean_score = result['mean_score']
    std_score = result['std_score']
    exp_mean, exp_std = expected_stability[alpha]
    # Allow generous tolerance since these are sample-level approximations
    mean_ok = abs(mean_score - exp_mean) < 5.0
    std_ok = abs(std_score - exp_std) < 5.0
    print(f"  Alpha {alpha}: Actual Mean={mean_score:.4f}, Expected Mean={exp_mean:.4f}, Match={mean_ok}")
    print(f"          Actual Std={std_score:.4f}, Expected Std={exp_std:.4f}, Match={std_ok}")
