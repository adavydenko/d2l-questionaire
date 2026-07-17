# HARNESS for: question_15_coding.md (same folder)
# QUESTION-SHA256: 5123541a92f6e8668e36f0b3d0a56608d827e698194bab96a39cd40dba72f958
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 07 - probability / questions / free / question_15_coding.md
Verifies all testable claims from the expected output section.
"""

import matplotlib
matplotlib.use('Agg')  # No display needed

import torch
import matplotlib.pyplot as plt
import numpy as np

# ── Part A: Coin toss simulation ──────────────────────────────────────────────

def simulate_coin_tosses(n_tosses, p_heads=0.5, seed=42):
    torch.manual_seed(seed)
    random_values = torch.rand(n_tosses)
    tosses = (random_values < p_heads).float()
    cum_heads = torch.cumsum(tosses, dim=0)
    sample_numbers = torch.arange(1, n_tosses + 1, dtype=torch.float)
    cum_prob_heads = cum_heads / sample_numbers
    return tosses, cum_prob_heads


def analyze_convergence(n_tosses=10000):
    tosses, cum_prob_heads = simulate_coin_tosses(n_tosses)
    true_prob = 0.5
    errors = torch.abs(cum_prob_heads - true_prob)

    sample_sizes = [100, 1000, 5000, 10000]
    convergence_stats = {}

    for n in sample_sizes:
        if n <= len(errors):
            error_at_n = errors[n - 1].item()
            convergence_stats[f'error_at_{n}'] = error_at_n
            theoretical_se = np.sqrt(0.25 / n)
            convergence_stats[f'theoretical_se_{n}'] = theoretical_se

    convergence_stats['final_error'] = errors[-1].item()
    convergence_stats['max_error'] = torch.max(errors).item()

    return convergence_stats


# ── Part B: Bayes' theorem ────────────────────────────────────────────────────

def medical_diagnosis_bayes(prior_disease, sensitivity, specificity, test_positive=True):
    prior_no_disease = 1 - prior_disease

    if test_positive:
        false_positive_rate = 1 - specificity
        prob_test_positive = (sensitivity * prior_disease +
                              false_positive_rate * prior_no_disease)
        posterior_disease = (sensitivity * prior_disease) / prob_test_positive
        posterior_no_disease = 1 - posterior_disease
    else:
        false_negative_rate = 1 - sensitivity
        prob_test_negative = (false_negative_rate * prior_disease +
                              specificity * prior_no_disease)
        posterior_disease = (false_negative_rate * prior_disease) / prob_test_negative
        posterior_no_disease = 1 - posterior_disease

    return posterior_disease, posterior_no_disease


def sensitivity_analysis():
    sensitivity = 0.95
    specificity = 0.98

    scenarios = {
        'common_disease':     {'prior': 0.10,   'description': 'Common disease (10% prevalence)'},
        'rare_disease':       {'prior': 0.001,  'description': 'Rare disease (0.1% prevalence)'},
        'very_rare_disease':  {'prior': 0.0001, 'description': 'Very rare disease (0.01% prevalence)'},
    }

    results = {}

    print("Bayes' Theorem in Medical Diagnosis")
    print(f"Test Parameters: Sensitivity = {sensitivity}, Specificity = {specificity}")
    print("=" * 70)

    for scenario_name, scenario_data in scenarios.items():
        prior = scenario_data['prior']
        description = scenario_data['description']

        post_disease_pos, post_no_disease_pos = medical_diagnosis_bayes(
            prior, sensitivity, specificity, test_positive=True)
        post_disease_neg, post_no_disease_neg = medical_diagnosis_bayes(
            prior, sensitivity, specificity, test_positive=False)

        results[scenario_name] = {
            'prior': prior,
            'posterior_positive_test': post_disease_pos,
            'posterior_negative_test': post_disease_neg,
            'description': description,
        }

        print(f"\n{description}:")
        print(f"  Prior probability of disease: {prior:.4f} ({prior*100:.2f}%)")
        print(f"  Posterior if test POSITIVE: {post_disease_pos:.4f} ({post_disease_pos*100:.1f}%)")
        print(f"  Posterior if test NEGATIVE: {post_disease_neg:.6f} ({post_disease_neg*100:.4f}%)")

        if post_disease_pos < 0.5:
            print(f"  Base rate fallacy: Even with positive test, disease probability < 50%!")

    return results


# ── Verification ──────────────────────────────────────────────────────────────

PASS = []
FAIL = []

def check(label, actual, expected, tol=1e-4):
    ok = abs(actual - expected) <= tol
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {label}: actual={actual:.6f}  expected={expected:.6f}  diff={abs(actual-expected):.6f}")
    (PASS if ok else FAIL).append(label)

if __name__ == "__main__":
    # ── Part A claims ─────────────────────────────────────────────────────────
    print("=" * 70)
    print("Testing Coin Toss Simulation:")
    tosses, cum_probs = simulate_coin_tosses(1000)
    final_est = cum_probs[-1].item()
    print(f"Final probability estimate: {final_est:.4f}")
    check("final_prob_1000", final_est, 0.5240, tol=5e-5)

    print("\nConvergence Analysis:")
    stats = analyze_convergence(10000)
    for key, value in stats.items():
        print(f"  {key}: {value:.6f}")

    # Claimed values from expected output
    check("error_at_100",         stats['error_at_100'],         0.030000, tol=5e-7)
    check("theoretical_se_100",   stats['theoretical_se_100'],   0.050000, tol=5e-7)
    check("error_at_1000",        stats['error_at_1000'],        0.024000, tol=5e-7)
    check("theoretical_se_1000",  stats['theoretical_se_1000'],  0.015811, tol=5e-6)
    check("error_at_5000",        stats['error_at_5000'],        0.004800, tol=5e-7)
    check("theoretical_se_5000",  stats['theoretical_se_5000'],  0.007071, tol=5e-6)
    check("error_at_10000",       stats['error_at_10000'],       0.000800, tol=5e-7)
    check("theoretical_se_10000", stats['theoretical_se_10000'], 0.005000, tol=5e-7)
    check("final_error",          stats['final_error'],          0.000800, tol=5e-7)
    check("max_error",            stats['max_error'],            0.500000, tol=5e-7)

    # ── Part B claims ─────────────────────────────────────────────────────────
    print("\nBayes' Theorem Analysis:")
    results = sensitivity_analysis()

    check("common_posterior_pos",    results['common_disease']['posterior_positive_test'],    0.8407, tol=5e-5)
    check("common_posterior_neg",    results['common_disease']['posterior_negative_test'],    0.005637, tol=5e-6)
    check("rare_posterior_pos",      results['rare_disease']['posterior_positive_test'],      0.0454, tol=5e-5)
    check("very_rare_posterior_pos", results['very_rare_disease']['posterior_positive_test'], 0.0047, tol=5e-5)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"PASSED: {len(PASS)}   FAILED: {len(FAIL)}")
    if FAIL:
        print("FAILED checks:", FAIL)
