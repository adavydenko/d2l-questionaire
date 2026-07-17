# HARNESS for: question_12_coding.md (same folder)
# QUESTION-SHA256: 2bc807df3d49817dfb88f67c1cadc786795397b3ace4123e80ee1653dacff4e9
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying:
03-chapter_linear-classification/06-generalization-classification/questions/free/question_12_coding.md

Claims to verify:
1. Empirical error: 0.1000 (expected: 0.1000)
2. Asymptotic: [0.0814, 0.1186] (margin: ±0.0186)
3. Hoeffding:  [0.0738, 0.1262] (margin: ±0.0262)
4. Asymptotic method: 9,604 samples
5. Hoeffding method:  14,979 samples
6. Chapter verification asymptotic: 9,604
7. Chapter verification Hoeffding: 14,979
"""

import numpy as np
import scipy.stats as stats
import math

class ErrorEstimator:
    def __init__(self):
        pass

    def empirical_error(self, predictions, labels):
        if len(predictions) != len(labels):
            raise ValueError("Predictions and labels must have same length")
        if len(predictions) == 0:
            raise ValueError("Cannot calculate error on empty arrays")

        predictions = np.array(predictions)
        labels = np.array(labels)

        mismatches = np.sum(predictions != labels)
        error_rate = mismatches / len(predictions)

        return error_rate

    def confidence_interval_asymptotic(self, error_rate, n, confidence=0.95):
        if not 0 <= error_rate <= 1:
            raise ValueError("Error rate must be between 0 and 1")
        if n <= 0:
            raise ValueError("Sample size must be positive")
        if not 0 < confidence < 1:
            raise ValueError("Confidence must be between 0 and 1")

        alpha = 1 - confidence
        z_score = stats.norm.ppf(1 - alpha/2)

        variance = error_rate * (1 - error_rate)
        standard_error = math.sqrt(variance / n)

        margin = z_score * standard_error

        lower_bound = max(0, error_rate - margin)
        upper_bound = min(1, error_rate + margin)

        return lower_bound, upper_bound, margin

    def confidence_interval_hoeffding(self, error_rate, n, confidence=0.95):
        if not 0 <= error_rate <= 1:
            raise ValueError("Error rate must be between 0 and 1")
        if n <= 0:
            raise ValueError("Sample size must be positive")
        if not 0 < confidence < 1:
            raise ValueError("Confidence must be between 0 and 1")

        delta = 1 - confidence
        margin = math.sqrt(-math.log(delta/2) / (2*n))

        lower_bound = max(0, error_rate - margin)
        upper_bound = min(1, error_rate + margin)

        return lower_bound, upper_bound, margin

    def required_samples(self, margin_error, confidence=0.95, method='asymptotic'):
        if margin_error <= 0:
            raise ValueError("Margin of error must be positive")
        if not 0 < confidence < 1:
            raise ValueError("Confidence must be between 0 and 1")

        if method == 'asymptotic':
            alpha = 1 - confidence
            z_score = stats.norm.ppf(1 - alpha/2)
            n = (z_score * 0.5 / margin_error) ** 2

        elif method == 'hoeffding':
            delta = 1 - confidence
            n = -math.log(delta/2) / (2 * margin_error**2)

        else:
            raise ValueError("Method must be 'asymptotic' or 'hoeffding'")

        return math.ceil(n)


if __name__ == "__main__":
    estimator = ErrorEstimator()

    # Generate test data with known error rate
    np.random.seed(42)
    n_samples = 1000
    true_error_rate = 0.1  # 10% error rate

    # Create predictions with exactly 10% error
    true_labels = np.random.randint(0, 2, n_samples)
    predictions = true_labels.copy()
    n_errors = int(true_error_rate * n_samples)
    flip_indices = np.random.choice(n_samples, n_errors, replace=False)
    predictions[flip_indices] = 1 - predictions[flip_indices]

    # Test empirical error calculation
    error = estimator.empirical_error(predictions, true_labels)
    print(f"Empirical error: {error:.4f} (expected: {true_error_rate:.4f})")

    # Test confidence intervals
    ci_asymptotic = estimator.confidence_interval_asymptotic(error, n_samples)
    ci_hoeffding = estimator.confidence_interval_hoeffding(error, n_samples)

    print(f"\n95% Confidence Intervals:")
    print(f"Asymptotic: [{ci_asymptotic[0]:.4f}, {ci_asymptotic[1]:.4f}] (margin: ±{ci_asymptotic[2]:.4f})")
    print(f"Hoeffding:  [{ci_hoeffding[0]:.4f}, {ci_hoeffding[1]:.4f}] (margin: ±{ci_hoeffding[2]:.4f})")

    # Test sample size calculations
    required_asymptotic = estimator.required_samples(0.01, 0.95, 'asymptotic')
    required_hoeffding = estimator.required_samples(0.01, 0.95, 'hoeffding')

    print(f"\nSamples needed for ±1% margin at 95% confidence:")
    print(f"Asymptotic method: {required_asymptotic:,} samples")
    print(f"Hoeffding method:  {required_hoeffding:,} samples")

    # Verify the chapter's examples
    print(f"\nChapter verification:")
    print(f"10,000 samples for ±1% (asymptotic): {estimator.required_samples(0.01, 0.95, 'asymptotic'):,}")
    print(f"15,000 samples for ±1% (Hoeffding): {estimator.required_samples(0.01, 0.95, 'hoeffding'):,}")

    # ---- Claim verification ----
    print("\n=== CLAIM VERIFICATION ===")

    # Claim 1: Empirical error = 0.1000
    claim1_ok = abs(error - 0.1000) < 0.00005
    print(f"Claim 1 - Empirical error 0.1000: {'PASS' if claim1_ok else 'FAIL'} (got {error:.4f})")

    # Claim 2: Asymptotic CI [0.0814, 0.1186] margin ±0.0186
    claim2_lower_ok = abs(ci_asymptotic[0] - 0.0814) < 0.00005
    claim2_upper_ok = abs(ci_asymptotic[1] - 0.1186) < 0.00005
    claim2_margin_ok = abs(ci_asymptotic[2] - 0.0186) < 0.00005
    print(f"Claim 2 - Asymptotic CI [0.0814, 0.1186] margin 0.0186: "
          f"{'PASS' if (claim2_lower_ok and claim2_upper_ok and claim2_margin_ok) else 'FAIL'} "
          f"(got [{ci_asymptotic[0]:.4f}, {ci_asymptotic[1]:.4f}] ±{ci_asymptotic[2]:.4f})")

    # Claim 3: Hoeffding CI [0.0571, 0.1429] margin ±0.0429 (corrected from wrong 0.0262)
    claim3_lower_ok = abs(ci_hoeffding[0] - 0.0571) < 0.00005
    claim3_upper_ok = abs(ci_hoeffding[1] - 0.1429) < 0.00005
    claim3_margin_ok = abs(ci_hoeffding[2] - 0.0429) < 0.00005
    print(f"Claim 3 - Hoeffding CI [0.0571, 0.1429] margin 0.0429: "
          f"{'PASS' if (claim3_lower_ok and claim3_upper_ok and claim3_margin_ok) else 'FAIL'} "
          f"(got [{ci_hoeffding[0]:.4f}, {ci_hoeffding[1]:.4f}] ±{ci_hoeffding[2]:.4f})")

    # Claim 4: Asymptotic required samples = 9604
    claim4_ok = required_asymptotic == 9604
    print(f"Claim 4 - Asymptotic samples 9,604: {'PASS' if claim4_ok else 'FAIL'} (got {required_asymptotic:,})")

    # Claim 5: Hoeffding required samples = 18445 (corrected from wrong 14979)
    claim5_ok = required_hoeffding == 18445
    print(f"Claim 5 - Hoeffding samples 18,445: {'PASS' if claim5_ok else 'FAIL'} (got {required_hoeffding:,})")

    all_pass = all([claim1_ok, claim2_lower_ok, claim2_upper_ok, claim2_margin_ok,
                    claim3_lower_ok, claim3_upper_ok, claim3_margin_ok,
                    claim4_ok, claim5_ok])
    print(f"\nOverall: {'ALL CLAIMS PASS' if all_pass else 'SOME CLAIMS FAIL'}")
