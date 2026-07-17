# HARNESS for: question_20_coding.md (same folder)
# QUESTION-SHA256: 1c193b0e2e6b3e33fdd0b0d9b7571ca4506df1238349a48844fe180ca1fa1fa5
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying question_20_coding.md
- 06-generalization-classification / pro / question 20
- Tests: Hoeffding bounds, ModelComparison, false discovery simulation
"""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import scipy.stats as stats
import itertools
from typing import List, Dict, Tuple

# ---- Set seeds for reproducibility in simulation part ----
np.random.seed(42)

# ===========================
# Part A: Hoeffding's Inequality Implementation
# ===========================

def hoeffding_bound(empirical_error: float, n_samples: int,
                   confidence: float = 0.95) -> Tuple[float, float]:
    if not 0 <= empirical_error <= 1:
        raise ValueError("Empirical error must be between 0 and 1")
    if n_samples <= 0:
        raise ValueError("Sample size must be positive")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1")

    alpha = 1 - confidence
    # delta = sqrt(-ln(alpha/2) / (2*n))
    delta = np.sqrt(-np.log(alpha / 2) / (2 * n_samples))

    lower_bound = max(0.0, empirical_error - delta)
    upper_bound = min(1.0, empirical_error + delta)

    return (lower_bound, upper_bound)


def hoeffding_sample_size(desired_margin: float, confidence: float = 0.95) -> int:
    alpha = 1 - confidence
    required_n = -np.log(alpha / 2) / (2 * desired_margin ** 2)
    return int(np.ceil(required_n))


# ===========================
# Part B: ModelComparison
# ===========================

class ModelComparison:
    def __init__(self, model_names: List[str], test_errors: List[float], n_samples: int):
        if len(model_names) != len(test_errors):
            raise ValueError("Model names and errors must have same length")
        if not all(0 <= err <= 1 for err in test_errors):
            raise ValueError("All test errors must be between 0 and 1")
        if n_samples <= 0:
            raise ValueError("Sample size must be positive")

        self.model_names = model_names
        self.test_errors = np.array(test_errors)
        self.n_samples = n_samples
        self.n_models = len(model_names)

    def _two_sample_test(self, error1: float, error2: float, alpha: float) -> Dict:
        se1 = np.sqrt(error1 * (1 - error1) / self.n_samples)
        se2 = np.sqrt(error2 * (1 - error2) / self.n_samples)
        se_diff = np.sqrt(se1**2 + se2**2)

        diff = error1 - error2
        z_stat = diff / se_diff if se_diff > 0 else 0
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

        return {
            'difference': diff,
            'z_statistic': z_stat,
            'p_value': p_value,
            'significant': p_value < alpha
        }

    def pairwise_significance_uncorrected(self, alpha: float = 0.05) -> Dict:
        results = []
        for i, j in itertools.combinations(range(self.n_models), 2):
            name1, name2 = self.model_names[i], self.model_names[j]
            error1, error2 = self.test_errors[i], self.test_errors[j]
            test_result = self._two_sample_test(error1, error2, alpha)
            test_result.update({'model1': name1, 'model2': name2, 'error1': error1, 'error2': error2})
            results.append(test_result)

        n_comparisons = len(results)
        n_significant = sum(1 for r in results if r['significant'])

        return {
            'tests': results,
            'n_comparisons': n_comparisons,
            'n_significant': n_significant,
            'alpha_used': alpha,
            'expected_false_positives': n_comparisons * alpha,
            'warning': 'NO MULTIPLE TESTING CORRECTION APPLIED!'
        }

    def pairwise_significance_bonferroni(self, alpha: float = 0.05) -> Dict:
        n_comparisons = self.n_models * (self.n_models - 1) // 2
        corrected_alpha = alpha / n_comparisons

        results = []
        for i, j in itertools.combinations(range(self.n_models), 2):
            name1, name2 = self.model_names[i], self.model_names[j]
            error1, error2 = self.test_errors[i], self.test_errors[j]
            test_result = self._two_sample_test(error1, error2, corrected_alpha)
            test_result.update({
                'model1': name1, 'model2': name2,
                'error1': error1, 'error2': error2,
                'corrected_alpha': corrected_alpha
            })
            results.append(test_result)

        n_significant = sum(1 for r in results if r['significant'])

        return {
            'tests': results,
            'n_comparisons': n_comparisons,
            'n_significant': n_significant,
            'family_wise_alpha': alpha,
            'corrected_alpha': corrected_alpha,
            'correction': 'Bonferroni'
        }

    def best_model_with_confidence(self, confidence: float = 0.95) -> Dict:
        best_idx = np.argmin(self.test_errors)
        best_error = self.test_errors[best_idx]
        best_name = self.model_names[best_idx]

        ci_lower, ci_upper = hoeffding_bound(best_error, self.n_samples, confidence)

        significantly_better_than = []
        for i, (name, error) in enumerate(zip(self.model_names, self.test_errors)):
            if i != best_idx:
                other_ci_lower, other_ci_upper = hoeffding_bound(error, self.n_samples, confidence)
                if ci_upper < other_ci_lower:
                    significantly_better_than.append(name)

        return {
            'best_model': best_name,
            'best_error': best_error,
            'confidence_interval': (ci_lower, ci_upper),
            'significantly_better_than': significantly_better_than,
            'confidence_level': confidence,
            'method': 'Conservative comparison using non-overlapping confidence intervals'
        }


# ===========================
# Part C: False Discovery Simulation
# ===========================

def simulate_false_discovery(n_models: int = 20, n_samples: int = 1000,
                           true_error: float = 0.2, n_simulations: int = 1000) -> Dict:
    false_discoveries_uncorrected = 0
    false_discoveries_bonferroni = 0

    for sim in range(n_simulations):
        observed_errors = np.random.binomial(n_samples, true_error, n_models) / n_samples
        model_names = [f"Model_{i}" for i in range(n_models)]
        comparison = ModelComparison(model_names, observed_errors, n_samples)

        uncorrected_results = comparison.pairwise_significance_uncorrected(alpha=0.05)
        if uncorrected_results['n_significant'] > 0:
            false_discoveries_uncorrected += 1

        bonferroni_results = comparison.pairwise_significance_bonferroni(alpha=0.05)
        if bonferroni_results['n_significant'] > 0:
            false_discoveries_bonferroni += 1

    n_comparisons = n_models * (n_models - 1) // 2
    theoretical_false_discovery_rate = 1 - (0.95 ** n_comparisons)

    return {
        'simulation_parameters': {
            'n_models': n_models,
            'n_samples': n_samples,
            'true_error': true_error,
            'n_simulations': n_simulations,
            'n_comparisons_per_sim': n_comparisons
        },
        'uncorrected_results': {
            'false_discovery_rate': false_discoveries_uncorrected / n_simulations,
            'theoretical_rate': theoretical_false_discovery_rate
        },
        'bonferroni_results': {
            'false_discovery_rate': false_discoveries_bonferroni / n_simulations,
            'theoretical_rate': 0.05
        },
        'conclusion': {
            'uncorrected_problem': f"Uncorrected testing leads to ~{100*theoretical_false_discovery_rate:.1f}% false discovery rate!",
            'bonferroni_solution': "Bonferroni correction controls family-wise error rate at 5%"
        }
    }


# ===========================
# VERIFICATION: Run example code from question's __main__ block
# ===========================

print("=" * 60)
print("CLAIM 1: Hoeffding bounds for n=100, 1000, 10000 with emp_error=0.2")
print("=" * 60)

# Claim: The formula delta = sqrt(-ln(alpha/2) / (2*n)) is correct
emp_error = 0.2
alpha_val = 0.05  # confidence=0.95

for n in [100, 1000, 10000]:
    hoeff_bounds = hoeffding_bound(emp_error, n, 0.95)
    std_dev = np.sqrt(emp_error * (1 - emp_error) / n)
    clt_bounds = (emp_error - 1.96*std_dev, emp_error + 1.96*std_dev)
    print(f"n={n:5d}: Hoeffding=[{hoeff_bounds[0]:.3f}, {hoeff_bounds[1]:.3f}], "
          f"CLT=[{clt_bounds[0]:.3f}, {clt_bounds[1]:.3f}]")

    # Verify delta computation manually
    delta = np.sqrt(-np.log(alpha_val / 2) / (2 * n))
    expected_lower = max(0.0, emp_error - delta)
    expected_upper = min(1.0, emp_error + delta)
    assert abs(hoeff_bounds[0] - expected_lower) < 1e-10, f"Lower bound mismatch for n={n}"
    assert abs(hoeff_bounds[1] - expected_upper) < 1e-10, f"Upper bound mismatch for n={n}"
    print(f"  -> delta={delta:.4f}, bounds verified correct")

print()
print("=" * 60)
print("CLAIM 2: Hoeffding bounds are wider than CLT bounds (conservative)")
print("=" * 60)

for n in [100, 1000, 10000]:
    hoeff_bounds = hoeffding_bound(emp_error, n, 0.95)
    std_dev = np.sqrt(emp_error * (1 - emp_error) / n)
    clt_bounds = (emp_error - 1.96*std_dev, emp_error + 1.96*std_dev)
    hoeff_width = hoeff_bounds[1] - hoeff_bounds[0]
    clt_width = clt_bounds[1] - clt_bounds[0]
    wider = hoeff_width >= clt_width
    print(f"n={n}: Hoeffding width={hoeff_width:.4f}, CLT width={clt_width:.4f}, Hoeffding wider: {wider}")
    assert wider, f"Hoeffding should be wider than CLT at n={n}"

print()
print("=" * 60)
print("CLAIM 3: ModelComparison - best model selection")
print("=" * 60)

models = ["Model_A", "Model_B", "Model_C"]
errors = [0.18, 0.22, 0.19]
comparison = ModelComparison(models, errors, 5000)

best_result = comparison.best_model_with_confidence()
print(f"Best model: {best_result['best_model']} (expected: Model_A)")
print(f"Best error: {best_result['best_error']:.3f} (expected: 0.180)")
print(f"95% CI: [{best_result['confidence_interval'][0]:.3f}, {best_result['confidence_interval'][1]:.3f}]")

assert best_result['best_model'] == "Model_A", f"Expected Model_A, got {best_result['best_model']}"
assert abs(best_result['best_error'] - 0.18) < 1e-10, f"Expected 0.18, got {best_result['best_error']}"

# Verify CI computation manually
ci_manual = hoeffding_bound(0.18, 5000, 0.95)
assert abs(best_result['confidence_interval'][0] - ci_manual[0]) < 1e-10
assert abs(best_result['confidence_interval'][1] - ci_manual[1]) < 1e-10
print(f"CI verified: [{ci_manual[0]:.3f}, {ci_manual[1]:.3f}]")

print()
print("=" * 60)
print("CLAIM 4: Pairwise comparisons - uncorrected vs Bonferroni")
print("=" * 60)

uncorrected = comparison.pairwise_significance_uncorrected(alpha=0.05)
bonferroni = comparison.pairwise_significance_bonferroni(alpha=0.05)

# n_models=3 -> n_comparisons = 3*(3-1)//2 = 3
print(f"Number of comparisons (3 models): {uncorrected['n_comparisons']} (expected: 3)")
assert uncorrected['n_comparisons'] == 3
assert bonferroni['n_comparisons'] == 3

# Bonferroni corrected alpha
expected_corrected_alpha = 0.05 / 3
print(f"Bonferroni corrected alpha: {bonferroni['corrected_alpha']:.6f} (expected: {expected_corrected_alpha:.6f})")
assert abs(bonferroni['corrected_alpha'] - expected_corrected_alpha) < 1e-10
print(f"Bonferroni correction label: {bonferroni['correction']} (expected: Bonferroni)")
assert bonferroni['correction'] == 'Bonferroni'

print()
print("=" * 60)
print("CLAIM 5: Hoeffding sample size calculation")
print("=" * 60)

# For margin=0.01, confidence=0.95: n = -ln(0.05/2) / (2 * 0.01^2) = -ln(0.025) / 0.0002
margin = 0.01
n_required = hoeffding_sample_size(margin, 0.95)
expected_n = int(np.ceil(-np.log(0.025) / (2 * margin**2)))
print(f"Required samples for margin={margin}: {n_required} (expected: {expected_n})")
assert n_required == expected_n, f"Mismatch: {n_required} vs {expected_n}"

margin2 = 0.05
n_required2 = hoeffding_sample_size(margin2, 0.95)
expected_n2 = int(np.ceil(-np.log(0.025) / (2 * margin2**2)))
print(f"Required samples for margin={margin2}: {n_required2} (expected: {expected_n2})")
assert n_required2 == expected_n2

print()
print("=" * 60)
print("CLAIM 6: False discovery simulation (n_models=10, n_simulations=500)")
print("  (Stochastic - only verifying range and structure)")
print("=" * 60)

# Reset seed for this section
np.random.seed(42)
sim_results = simulate_false_discovery(n_models=10, n_simulations=500)
uncorr_fdr = sim_results['uncorrected_results']['false_discovery_rate']
bonf_fdr = sim_results['bonferroni_results']['false_discovery_rate']
theoretical = sim_results['uncorrected_results']['theoretical_rate']

n_comparisons_sim = 10 * 9 // 2  # 45
expected_theoretical = 1 - (0.95 ** n_comparisons_sim)
print(f"n_models=10, n_comparisons=45")
print(f"Theoretical false discovery rate: {theoretical:.4f} (expected: {expected_theoretical:.4f})")
assert abs(theoretical - expected_theoretical) < 1e-10, "Theoretical rate computation wrong"

print(f"Uncorrected FDR (simulated): {uncorr_fdr:.3f}")
print(f"Bonferroni FDR (simulated): {bonf_fdr:.3f}")

# Uncorrected should be high (close to theoretical ~90%), Bonferroni should be <=5%
print(f"Uncorrected FDR > 0.5: {uncorr_fdr > 0.5} (expected True - false discovery problem)")
print(f"Bonferroni FDR <= 0.10: {bonf_fdr <= 0.10} (expected True - controlled)")
assert uncorr_fdr > 0.5, f"Uncorrected FDR should be high, got {uncorr_fdr}"
assert bonf_fdr <= 0.10, f"Bonferroni FDR should be low, got {bonf_fdr}"

# Check conclusion text
conc = sim_results['conclusion']
assert 'uncorrected_problem' in conc
assert 'bonferroni_solution' in conc
print(f"Conclusion (uncorrected): {conc['uncorrected_problem']}")
print(f"Conclusion (bonferroni): {conc['bonferroni_solution']}")

print()
print("=" * 60)
print("ALL CLAIMS VERIFIED SUCCESSFULLY")
print("=" * 60)
