# HARNESS for: question_15_coding.md (same folder)
# QUESTION-SHA256: b6e1901b3cf328e170e957662209bfd270672ac55895123a6f1704678d06e2b6
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 07-probability--pro--question_15_coding.md
Verifies:
  - Part C bug fixes and theoretical calculations (mean=2.4, variance computed manually)
  - Theoretical PPV for single and both tests (HIV testing scenario, Bayes' theorem)
  - Part A: simulate_coin_tosses runs without error and returns correct shapes
"""

import matplotlib
matplotlib.use('Agg')  # No display needed

import torch
import matplotlib.pyplot as plt
import numpy as np

# Seeds for reproducibility where randomness is involved
torch.manual_seed(42)
np.random.seed(42)

print("=" * 60)
print("PART C: Expectation and Variance Bug Fixes")
print("=" * 60)

# ---- Manual verification (deterministic) ----
manual_mean = 1.0*0.2 + 2.0*0.3 + 3.0*0.4 + 4.0*0.1
manual_var = (1**2*0.2 + 2**2*0.3 + 3**2*0.4 + 4**2*0.1) - manual_mean**2
print(f"\nManual Mean: {manual_mean}")
print(f"Manual Variance: {manual_var:.6f}")
assert abs(manual_mean - 2.4) < 1e-9, f"CLAIM FAILED: manual_mean should be 2.4, got {manual_mean}"
print("CLAIM OK: manual_mean == 2.4")

# ---- Bug 3 verification: + vs * in theoretical mean ----
probs = torch.tensor([0.2, 0.3, 0.4, 0.1])
vals = torch.tensor([1.0, 2.0, 3.0, 4.0])

# BUG 3: wrong - uses +
buggy_theoretical_mean = torch.sum(vals + probs)
print(f"\nBuggy theoretical mean (+ instead of *): {buggy_theoretical_mean.item():.4f}")
# Fixed
correct_theoretical_mean = torch.sum(vals * probs)
print(f"Correct theoretical mean (* instead of +): {correct_theoretical_mean.item():.4f}")
assert abs(correct_theoretical_mean.item() - 2.4) < 1e-5, f"CLAIM FAILED: theoretical_mean should be 2.4, got {correct_theoretical_mean.item()}"
print("CLAIM OK: correct theoretical_mean == 2.4")
# Buggy should NOT equal 2.4
assert abs(buggy_theoretical_mean.item() - 2.4) > 0.01, "Expected buggy mean to differ from 2.4"
print(f"CLAIM OK: buggy mean ({buggy_theoretical_mean.item():.4f}) != 2.4 (confirms bug exists)")

# ---- Bug 1 verification: replacement=True needed ----
# Without replacement=True, multinomial fails when n_samples > num_categories
try:
    _ = torch.multinomial(probs, 50000)  # BUG 1 - no replacement
    print("\nBUG 1 TEST: No error raised without replacement=True - unexpected!")
except RuntimeError as e:
    print(f"\nBUG 1 TEST: Correctly raises error without replacement=True: {e}")

# With replacement=True, it works
torch.manual_seed(42)
sample_indices = torch.multinomial(probs, 50000, replacement=True)
sampled_values = vals[sample_indices]
print("CLAIM OK: multinomial with replacement=True works for n_samples > len(probs)")

# ---- Bug 2 verification: unbiased=False for population variance ----
empirical_var_biased = torch.var(sampled_values, unbiased=False)
empirical_var_unbiased = torch.var(sampled_values, unbiased=True)  # default (buggy)

theoretical_var = torch.sum(vals**2 * probs) - correct_theoretical_mean**2
print(f"\nTheoretical Variance: {theoretical_var.item():.6f}")
print(f"Empirical Variance (unbiased=False, FIXED): {empirical_var_biased.item():.6f}")
print(f"Empirical Variance (unbiased=True, BUGGY): {empirical_var_unbiased.item():.6f}")
print(f"Error with unbiased=False: {abs(empirical_var_biased.item() - theoretical_var.item()):.6f}")
print(f"Error with unbiased=True: {abs(empirical_var_unbiased.item() - theoretical_var.item()):.6f}")

# Fixed version should be closer to theoretical
err_fixed = abs(empirical_var_biased.item() - theoretical_var.item())
err_buggy = abs(empirical_var_unbiased.item() - theoretical_var.item())
assert err_fixed < 0.01, f"CLAIM FAILED: fixed variance error {err_fixed:.6f} should be small"
print("CLAIM OK: empirical_var (unbiased=False) is close to theoretical_var")

# ---- Full corrected function ----
def simulate_expectation_variance(distribution_probs, values, n_samples=50000):
    sample_indices = torch.multinomial(distribution_probs, n_samples, replacement=True)
    sampled_values = values[sample_indices]
    empirical_mean = torch.mean(sampled_values)
    empirical_var = torch.var(sampled_values, unbiased=False)
    theoretical_mean = torch.sum(values * distribution_probs)
    theoretical_var = torch.sum(values**2 * distribution_probs) - theoretical_mean**2
    return {
        'empirical_mean': empirical_mean.item(),
        'empirical_var': empirical_var.item(),
        'theoretical_mean': theoretical_mean.item(),
        'theoretical_var': theoretical_var.item(),
        'mean_error': abs(empirical_mean - theoretical_mean).item(),
        'var_error': abs(empirical_var - theoretical_var).item(),
        'n_samples': n_samples
    }

torch.manual_seed(42)
result = simulate_expectation_variance(probs, vals)
print("\nCorrected Results:")
print(f"Theoretical Mean: {result['theoretical_mean']:.4f}")
print(f"Empirical Mean: {result['empirical_mean']:.4f}")
print(f"Mean Error: {result['mean_error']:.4f}")
print(f"Theoretical Variance: {result['theoretical_var']:.4f}")
print(f"Empirical Variance: {result['empirical_var']:.4f}")
print(f"Variance Error: {result['var_error']:.4f}")

assert abs(result['theoretical_mean'] - 2.4) < 1e-5, "theoretical_mean claim failed"
assert result['mean_error'] < 0.05, f"mean_error too large: {result['mean_error']}"
assert result['var_error'] < 0.05, f"var_error too large: {result['var_error']}"
print("CLAIM OK: Corrected function produces mean ~2.4 and small errors")

print("\n" + "=" * 60)
print("PART B: HIV Testing Theoretical PPV (Bayes' Theorem)")
print("=" * 60)

# Theoretical single test PPV
disease_prob = 0.0015
sensitivity = 0.9985
specificity = 0.9995

theoretical_ppv_single = (
    sensitivity * disease_prob
) / (
    sensitivity * disease_prob + (1 - specificity) * (1 - disease_prob)
)
print(f"\nTheoretical single test PPV: {theoretical_ppv_single:.6f}")

# Theoretical both tests PPV
p_both_pos_given_disease = sensitivity ** 2
p_both_pos_given_healthy = (1 - specificity) ** 2
p_both_positive = (
    p_both_pos_given_disease * disease_prob +
    p_both_pos_given_healthy * (1 - disease_prob)
)
theoretical_ppv_both = (
    p_both_pos_given_disease * disease_prob
) / p_both_positive
print(f"Theoretical both tests PPV: {theoretical_ppv_both:.6f}")

# Verify these are sensible (PPV should increase with both tests)
assert 0 < theoretical_ppv_single < 1, f"theoretical_ppv_single out of range: {theoretical_ppv_single}"
assert 0 < theoretical_ppv_both < 1, f"theoretical_ppv_both out of range: {theoretical_ppv_both}"
assert theoretical_ppv_both > theoretical_ppv_single, "Both-test PPV should be greater than single-test PPV"
print("CLAIM OK: theoretical_ppv_both > theoretical_ppv_single")
print(f"CLAIM OK: single PPV ~{theoretical_ppv_single:.4f}, both PPV ~{theoretical_ppv_both:.4f}")

# Run simulation to verify empirical PPV is close to theoretical
def simulate_hiv_testing(n_patients=100000,
                        disease_prob=0.0015,
                        sensitivity=0.9985,
                        specificity=0.9995):
    torch.manual_seed(42)
    has_disease = torch.rand(n_patients) < disease_prob
    n_diseased = torch.sum(has_disease).item()
    n_healthy = n_patients - n_diseased
    n_diseased_int = int(n_diseased)
    n_healthy_int = int(n_healthy)

    test1_results = torch.zeros(n_patients, dtype=torch.bool)
    diseased_indices = torch.where(has_disease)[0]
    diseased_positive = torch.rand(n_diseased_int) < sensitivity
    test1_results[diseased_indices] = diseased_positive

    healthy_indices = torch.where(~has_disease)[0]
    healthy_positive = torch.rand(n_healthy_int) < (1 - specificity)
    test1_results[healthy_indices] = healthy_positive

    total_positive = torch.sum(test1_results).item()
    true_positive = torch.sum(has_disease & test1_results).item()
    empirical_ppv_single = true_positive / total_positive if total_positive > 0 else 0

    theoretical_ppv_single = (
        sensitivity * disease_prob
    ) / (
        sensitivity * disease_prob + (1 - specificity) * (1 - disease_prob)
    )

    test2_results = torch.zeros(n_patients, dtype=torch.bool)
    positive_indices = torch.where(test1_results)[0]

    for idx in positive_indices:
        if has_disease[idx]:
            test2_results[idx] = torch.rand(1) < sensitivity
        else:
            test2_results[idx] = torch.rand(1) < (1 - specificity)

    both_positive = test1_results & test2_results
    both_positive_count = torch.sum(both_positive).item()
    true_positive_both = torch.sum(has_disease & both_positive).item()
    empirical_ppv_both = true_positive_both / both_positive_count if both_positive_count > 0 else 0

    p_both_pos_given_disease = sensitivity ** 2
    p_both_pos_given_healthy = (1 - specificity) ** 2
    p_both_positive = (
        p_both_pos_given_disease * disease_prob +
        p_both_pos_given_healthy * (1 - disease_prob)
    )
    theoretical_ppv_both = (
        p_both_pos_given_disease * disease_prob
    ) / p_both_positive

    return {
        'single_test': {
            'empirical_ppv': empirical_ppv_single,
            'theoretical_ppv': theoretical_ppv_single,
            'ppv_error': abs(empirical_ppv_single - theoretical_ppv_single),
        },
        'both_tests': {
            'empirical_ppv': empirical_ppv_both,
            'theoretical_ppv': theoretical_ppv_both,
            'ppv_error': abs(empirical_ppv_both - theoretical_ppv_both),
        }
    }

results = simulate_hiv_testing()
print(f"\nSingle test - Empirical PPV: {results['single_test']['empirical_ppv']:.4f}")
print(f"Single test - Theoretical PPV: {results['single_test']['theoretical_ppv']:.4f}")
print(f"Single test - PPV Error: {results['single_test']['ppv_error']:.4f}")
print(f"Both tests - Empirical PPV: {results['both_tests']['empirical_ppv']:.4f}")
print(f"Both tests - Theoretical PPV: {results['both_tests']['theoretical_ppv']:.4f}")
print(f"Both tests - PPV Error: {results['both_tests']['ppv_error']:.4f}")

# Empirical should be within 15% of theoretical (stochastic)
assert results['single_test']['ppv_error'] < 0.15, f"Single PPV error too large: {results['single_test']['ppv_error']}"
assert results['both_tests']['ppv_error'] < 0.15, f"Both PPV error too large: {results['both_tests']['ppv_error']}"
print("CLAIM OK: Empirical PPVs are within tolerance of theoretical PPVs")

print("\n" + "=" * 60)
print("PART A: simulate_coin_tosses shape check")
print("=" * 60)

def simulate_coin_tosses(n_experiments, max_tosses=1000):
    tosses = torch.rand(n_experiments, max_tosses) > 0.5
    cumulative_heads = torch.cumsum(tosses.float(), dim=1)
    toss_counts = torch.arange(1, max_tosses + 1).float()
    head_proportions = cumulative_heads / toss_counts.unsqueeze(0)
    theoretical_line = torch.full((max_tosses,), 0.5)
    return toss_counts, head_proportions, theoretical_line

torch.manual_seed(42)
toss_counts, head_proportions, theoretical = simulate_coin_tosses(50, 1000)
print(f"toss_counts shape: {toss_counts.shape}")
print(f"head_proportions shape: {head_proportions.shape}")
print(f"theoretical_line shape: {theoretical.shape}")

assert toss_counts.shape == (1000,), f"CLAIM FAILED: toss_counts shape {toss_counts.shape}"
assert head_proportions.shape == (50, 1000), f"CLAIM FAILED: head_proportions shape {head_proportions.shape}"
assert theoretical.shape == (1000,), f"CLAIM FAILED: theoretical_line shape {theoretical.shape}"
assert all(theoretical == 0.5), "CLAIM FAILED: theoretical_line should be all 0.5"
print("CLAIM OK: All tensor shapes correct")

# Check convergence: last 100 tosses should have mean proportion close to 0.5
final_mean = head_proportions[:, -1].mean().item()
print(f"Mean proportion at final toss (across 50 experiments): {final_mean:.4f}")
assert abs(final_mean - 0.5) < 0.05, f"Law of Large Numbers not converging: {final_mean}"
print("CLAIM OK: Law of Large Numbers converges to ~0.5")

print("\n" + "=" * 60)
print("ALL CHECKS PASSED")
print("=" * 60)
