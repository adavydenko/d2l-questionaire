# HARNESS for: question_19_coding.md (same folder)
# QUESTION-SHA256: 30fb508e52c7b54edf55d8d50cce0c88dd269f667a8237223ecc5391f4b81e2d
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 03-chapter_linear-classification/06-generalization-classification/questions/pro/question_19_coding.md
Verifies all testable claims in the answer key.
No randomness involved - deterministic computations only.
"""

import numpy as np
from typing import Tuple

# ─── Part A: calculate_empirical_error ────────────────────────────────────────

def calculate_empirical_error(predictions: np.ndarray,
                              true_labels: np.ndarray) -> float:
    if len(predictions) != len(true_labels):
        raise ValueError("Predictions and true labels must have same length")
    if len(predictions) == 0:
        raise ValueError("Cannot calculate error for empty arrays")
    if not np.all(np.isin(predictions, [0, 1])):
        raise ValueError("Predictions must be binary (0 or 1)")
    if not np.all(np.isin(true_labels, [0, 1])):
        raise ValueError("True labels must be binary (0 or 1)")

    misclassified = np.sum(predictions != true_labels)
    n_samples = len(predictions)
    return float(misclassified) / n_samples


# ─── Part B: statistical helpers ──────────────────────────────────────────────

def estimate_error_standard_deviation(empirical_error: float,
                                      n_samples: int) -> float:
    if not 0 <= empirical_error <= 1:
        raise ValueError("Empirical error must be between 0 and 1")
    if n_samples <= 0:
        raise ValueError("Number of samples must be positive")
    variance = empirical_error * (1 - empirical_error)
    return np.sqrt(variance / n_samples)


def confidence_interval_95(empirical_error: float,
                           n_samples: int) -> Tuple[float, float]:
    std_dev = estimate_error_standard_deviation(empirical_error, n_samples)
    margin_of_error = 1.96 * std_dev
    lower_bound = max(0.0, empirical_error - margin_of_error)
    upper_bound = min(1.0, empirical_error + margin_of_error)
    return (lower_bound, upper_bound)


# ─── Part C: Application (mirrors answer key) ─────────────────────────────────

def test_implementation():
    # Example 1: Perfect classifier
    perfect_pred = np.array([1, 0, 1, 0, 1])
    perfect_true = np.array([1, 0, 1, 0, 1])
    error1 = calculate_empirical_error(perfect_pred, perfect_true)
    print(f"Perfect classifier error: {error1:.3f}")  # Claim: 0.000

    # Example 2: Random classifier (50% error)
    random_pred = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    random_true = np.array([0, 1, 1, 0, 1, 0, 0, 1])  # fixed: yields 4/8 = 0.5 error
    error2 = calculate_empirical_error(random_pred, random_true)
    print(f"Random classifier error: {error2:.3f}")  # Claim: 0.500

    # Example 3: Confidence intervals with different sample sizes
    print("\nConfidence intervals for 20% error rate:")
    for n in [100, 1000, 10000]:
        std_dev = estimate_error_standard_deviation(0.20, n)
        ci_lower, ci_upper = confidence_interval_95(0.20, n)
        print(f"n={n:5d}: std_dev={std_dev:.4f}, "
              f"95% CI=[{ci_lower:.3f}, {ci_upper:.3f}]")
    # Claims:
    #   n=  100: std_dev=0.0400, 95% CI=[0.122, 0.278]
    #   n= 1000: std_dev=0.0126, 95% CI=[0.175, 0.225]
    #   n=10000: std_dev=0.0040, 95% CI=[0.192, 0.208]

    # Example 4: Required sample size calculation
    target_margin = 0.01
    z_score = 1.96
    required_std = target_margin / z_score
    worst_case_sigma = 0.5
    required_n = (worst_case_sigma / required_std) ** 2

    print(f"\nTo achieve ±{target_margin} margin with 95% confidence:")
    print(f"Required sample size: {required_n:.0f} (chapter says ~10,000)")
    # Claim: 9604

    actual_std = worst_case_sigma / np.sqrt(10000)
    actual_margin = 1.96 * actual_std
    print(f"With 10,000 samples: margin = ±{actual_margin:.4f}")
    # Claim: ±0.0098


if __name__ == "__main__":
    test_implementation()

    # ─── Explicit claim verification ─────────────────────────────────────────
    print("\n--- Claim verification ---")

    perfect_pred = np.array([1, 0, 1, 0, 1])
    perfect_true = np.array([1, 0, 1, 0, 1])
    claim1 = calculate_empirical_error(perfect_pred, perfect_true)
    assert abs(claim1 - 0.000) < 1e-9, f"FAIL claim1: {claim1}"
    print(f"CLAIM 1 PASS: perfect error = {claim1:.3f} (expected 0.000)")

    random_pred = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    random_true = np.array([0, 1, 1, 0, 1, 0, 0, 1])  # fixed
    claim2 = calculate_empirical_error(random_pred, random_true)
    assert abs(claim2 - 0.500) < 1e-9, f"FAIL claim2: {claim2}"
    print(f"CLAIM 2 PASS: random error = {claim2:.3f} (expected 0.500)")

    # n=100
    sd100 = estimate_error_standard_deviation(0.20, 100)
    ci100 = confidence_interval_95(0.20, 100)
    assert abs(sd100 - 0.0400) < 1e-4, f"FAIL claim3 std_dev: {sd100}"
    assert abs(ci100[0] - 0.122) < 1e-3, f"FAIL claim3 lower: {ci100[0]}"
    assert abs(ci100[1] - 0.278) < 1e-3, f"FAIL claim3 upper: {ci100[1]}"
    print(f"CLAIM 3 PASS: n=100 std_dev={sd100:.4f}, CI=[{ci100[0]:.3f},{ci100[1]:.3f}]")

    # n=1000
    sd1000 = estimate_error_standard_deviation(0.20, 1000)
    ci1000 = confidence_interval_95(0.20, 1000)
    assert abs(sd1000 - 0.0126) < 5e-4, f"FAIL claim4 std_dev: {sd1000}"
    assert abs(ci1000[0] - 0.175) < 1e-3, f"FAIL claim4 lower: {ci1000[0]}"
    assert abs(ci1000[1] - 0.225) < 1e-3, f"FAIL claim4 upper: {ci1000[1]}"
    print(f"CLAIM 4 PASS: n=1000 std_dev={sd1000:.4f}, CI=[{ci1000[0]:.3f},{ci1000[1]:.3f}]")

    # n=10000
    sd10000 = estimate_error_standard_deviation(0.20, 10000)
    ci10000 = confidence_interval_95(0.20, 10000)
    assert abs(sd10000 - 0.0040) < 1e-4, f"FAIL claim5 std_dev: {sd10000}"
    assert abs(ci10000[0] - 0.192) < 1e-3, f"FAIL claim5 lower: {ci10000[0]}"
    assert abs(ci10000[1] - 0.208) < 1e-3, f"FAIL claim5 upper: {ci10000[1]}"
    print(f"CLAIM 5 PASS: n=10000 std_dev={sd10000:.4f}, CI=[{ci10000[0]:.3f},{ci10000[1]:.3f}]")

    # required_n
    required_std = 0.01 / 1.96
    required_n = (0.5 / required_std) ** 2
    assert abs(required_n - 9604) < 1, f"FAIL claim6 required_n: {required_n}"
    print(f"CLAIM 6 PASS: required_n = {required_n:.0f} (expected 9604)")

    # margin with 10000 samples
    actual_margin = 1.96 * (0.5 / np.sqrt(10000))
    assert abs(actual_margin - 0.0098) < 5e-5, f"FAIL claim7 margin: {actual_margin}"
    print(f"CLAIM 7 PASS: margin = ±{actual_margin:.4f} (expected ±0.0098)")

    print("\nAll claims PASSED.")
