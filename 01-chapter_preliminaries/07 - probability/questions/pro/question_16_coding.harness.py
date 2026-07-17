# HARNESS for: question_16_coding.md (same folder)
# QUESTION-SHA256: 0bede90c1cfade34773973b6b860f6dcf8186788f9d90b0ade636c60e110b52c
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 07 - probability / pro / question_16_coding.md
Checks the fixed (answer-key) code for the convergence analysis debugging question.
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

import torch
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Tuple

# ── Fixed classes from Part A answer key ──────────────────────────────────────

class ProbabilityEstimator:
    """Base class for probability estimation methods"""

    def __init__(self, true_prob: float):
        self.true_prob = true_prob
        self.estimates = []
        self.sample_sizes = []

    def update(self, new_samples: torch.Tensor) -> float:
        raise NotImplementedError

    def get_current_estimate(self) -> float:
        return self.estimates[-1] if self.estimates else 0.0

    def reset(self):
        self.estimates = []
        self.sample_sizes = []


class SimpleFrequentist(ProbabilityEstimator):
    """Simple frequency-based estimator"""

    def __init__(self, true_prob: float):
        super().__init__(true_prob)
        self.total_successes = 0.0
        self.total_samples = 0

    def update(self, new_samples: torch.Tensor) -> float:
        successes = torch.sum(new_samples).item()
        self.total_successes += successes
        self.total_samples += len(new_samples)

        if self.total_samples > 0:
            current_estimate = self.total_successes / self.total_samples
        else:
            current_estimate = 0.0

        self.estimates.append(current_estimate)
        self.sample_sizes.append(self.total_samples)

        return current_estimate


class BayesianEstimator(ProbabilityEstimator):
    """Bayesian estimator with Beta prior"""

    def __init__(self, true_prob: float, alpha_prior: float = 1.0, beta_prior: float = 1.0):
        super().__init__(true_prob)
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior
        self.alpha_posterior = alpha_prior
        self.beta_posterior = beta_prior
        self.total_samples_seen = 0

    def update(self, new_samples: torch.Tensor) -> float:
        successes = torch.sum(new_samples).float()
        failures = len(new_samples) - successes
        self.total_samples_seen += len(new_samples)

        # FIX BUG 2: accumulate failures
        self.alpha_posterior += successes
        self.beta_posterior += failures  # FIXED: += instead of =

        # FIX BUG 3: correct Beta mean α/(α+β)
        current_estimate = self.alpha_posterior / (self.alpha_posterior + self.beta_posterior)

        self.estimates.append(current_estimate.item())
        # FIX BUG 4: use actual total samples seen
        self.sample_sizes.append(self.total_samples_seen)

        return current_estimate.item()


class MovingAverage(ProbabilityEstimator):
    """Moving average estimator"""

    def __init__(self, true_prob: float, window_size: int = 1000):
        super().__init__(true_prob)
        self.window_size = window_size
        self.recent_samples = []
        self.total_samples_seen = 0

    def update(self, new_samples: torch.Tensor) -> float:
        self.recent_samples.extend(new_samples.tolist())
        self.total_samples_seen += len(new_samples)

        # FIX BUG 5: keep most recent samples
        if len(self.recent_samples) > self.window_size:
            self.recent_samples = self.recent_samples[-self.window_size:]

        if len(self.recent_samples) > 0:
            current_estimate = sum(self.recent_samples) / len(self.recent_samples)
        else:
            current_estimate = 0.0

        self.estimates.append(current_estimate)
        # FIX BUG 6: use actual total samples seen
        self.sample_sizes.append(self.total_samples_seen)

        return current_estimate


def run_convergence_study(true_prob: float = 0.3,
                         max_samples: int = 10000,
                         batch_size: int = 100) -> Dict[str, ProbabilityEstimator]:
    estimators = {
        'Frequentist': SimpleFrequentist(true_prob),
        'Bayesian': BayesianEstimator(true_prob, alpha_prior=2.0, beta_prior=5.0),
        'Moving Average': MovingAverage(true_prob, window_size=1000)
    }

    torch.manual_seed(42)
    all_samples = (torch.rand(max_samples) < true_prob).float()

    for i in range(0, max_samples, batch_size):
        batch = all_samples[i:i+batch_size]

        for name, estimator in estimators.items():
            try:
                estimator.update(batch)
            except Exception as e:
                print(f"Error in {name}: {e}")
                continue

    return estimators


# ── Part C: EWMA estimator ─────────────────────────────────────────────────────

class ExponentiallyWeightedAverage(ProbabilityEstimator):
    """Exponentially Weighted Moving Average (EWMA) estimator"""

    def __init__(self, true_prob: float, decay_factor: float = 0.99):
        super().__init__(true_prob)
        self.decay_factor = decay_factor
        self.current_estimate = None
        self.total_samples_seen = 0

        if not (0 < decay_factor < 1):
            raise ValueError(f"Decay factor must be between 0 and 1, got {decay_factor}")

    def update(self, new_samples: torch.Tensor) -> float:
        try:
            if len(new_samples) == 0:
                return self.get_current_estimate()

            batch_average = torch.mean(new_samples).item()
            self.total_samples_seen += len(new_samples)

            if self.current_estimate is None:
                self.current_estimate = batch_average
            else:
                self.current_estimate = (self.decay_factor * self.current_estimate +
                                       (1 - self.decay_factor) * batch_average)

            self.estimates.append(self.current_estimate)
            self.sample_sizes.append(self.total_samples_seen)

            return self.current_estimate

        except Exception as e:
            print(f"Error in ExponentiallyWeightedAverage.update: {e}")
            return self.get_current_estimate()


def run_extended_convergence_study(true_prob: float = 0.3,
                                  max_samples: int = 10000,
                                  batch_size: int = 100) -> Dict[str, ProbabilityEstimator]:
    estimators = {
        'Frequentist': SimpleFrequentist(true_prob),
        'Bayesian': BayesianEstimator(true_prob, alpha_prior=2.0, beta_prior=5.0),
        'Moving Average': MovingAverage(true_prob, window_size=1000),
        'EWMA (α=0.99)': ExponentiallyWeightedAverage(true_prob, decay_factor=0.99),
        'EWMA (α=0.95)': ExponentiallyWeightedAverage(true_prob, decay_factor=0.95)
    }

    torch.manual_seed(42)
    all_samples = (torch.rand(max_samples) < true_prob).float()

    for i in range(0, max_samples, batch_size):
        batch = all_samples[i:i+batch_size]

        for name, estimator in estimators.items():
            try:
                estimator.update(batch)
            except Exception as e:
                print(f"Error in {name}: {e}")
                continue

    return estimators


# ── CLAIM CHECKING ─────────────────────────────────────────────────────────────

print("=" * 60)
print("CLAIM CHECKS: question_16_coding (probability / pro)")
print("=" * 60)

# Claim 1: Fixed code runs without errors
print("\n[CLAIM 1] Fixed convergence study runs without errors")
try:
    estimators = run_convergence_study(true_prob=0.3, max_samples=10000, batch_size=100)
    print("  PASS: run_convergence_study completed successfully")
except Exception as e:
    print(f"  FAIL: {e}")

# Claim 2: Final estimates close to true_prob=0.3
print("\n[CLAIM 2] Final estimates are close to true probability 0.3")
true_prob = 0.3
for name, est in estimators.items():
    final = est.estimates[-1]
    error = abs(final - true_prob)
    status = "PASS" if error < 0.05 else "WARN"
    print(f"  {status}: {name:15s} final estimate = {final:.4f} (error = {error:.4f})")

# Claim 3: BayesianEstimator initial prior mean = 2/(2+5) = 0.286
print("\n[CLAIM 3] Bayesian prior initial belief α/(α+β) = 2/(2+5) ≈ 0.286")
alpha_prior, beta_prior = 2.0, 5.0
prior_mean = alpha_prior / (alpha_prior + beta_prior)
expected = 0.286
diff = abs(prior_mean - expected)
status = "PASS" if diff < 0.001 else "FAIL"
print(f"  {status}: α/(α+β) = {alpha_prior}/({alpha_prior}+{beta_prior}) = {prior_mean:.4f} (expected ≈ {expected})")

# Claim 4: sample_sizes are correct (actual total samples, not len*100)
print("\n[CLAIM 4] sample_sizes track actual total samples seen")
bay = estimators['Bayesian']
expected_sizes = list(range(100, 10001, 100))
sizes_match = bay.sample_sizes == expected_sizes
status = "PASS" if sizes_match else "FAIL"
print(f"  {status}: Bayesian sample_sizes first={bay.sample_sizes[0]}, last={bay.sample_sizes[-1]} "
      f"(expected first=100, last=10000)")

ma = estimators['Moving Average']
status = "PASS" if ma.sample_sizes == expected_sizes else "FAIL"
print(f"  {status}: MovingAverage sample_sizes first={ma.sample_sizes[0]}, last={ma.sample_sizes[-1]} "
      f"(expected first=100, last=10000)")

# Claim 5: BUG 3 fix - posterior mean uses α/(α+β) not α/β
print("\n[CLAIM 5] Bayesian posterior mean formula is α/(α+β)")
bay_est = BayesianEstimator(0.3, alpha_prior=2.0, beta_prior=5.0)
torch.manual_seed(42)
test_batch = (torch.rand(100) < 0.3).float()
result = bay_est.update(test_batch)
# After 100 samples with seed 42
successes = torch.sum(test_batch).item()
failures = 100 - successes
alpha_post = 2.0 + successes
beta_post = 5.0 + failures
expected_mean = alpha_post / (alpha_post + beta_post)
diff = abs(result - expected_mean)
status = "PASS" if diff < 1e-6 else "FAIL"
print(f"  {status}: After first batch: successes={successes:.0f}, α_post={alpha_post:.0f}, β_post={beta_post:.0f}")
print(f"          Expected mean={expected_mean:.4f}, got={result:.4f}")

# Claim 6: BUG 5 fix - MovingAverage keeps MOST RECENT samples
print("\n[CLAIM 6] MovingAverage keeps most recent samples (not oldest)")
ma_test = MovingAverage(0.3, window_size=5)
# Feed 10 samples: first 5 are all 0s, next 5 are all 1s
batch1 = torch.zeros(5)
batch2 = torch.ones(5)
ma_test.update(batch1)
ma_test.update(batch2)
# After update: recent_samples should have last 5 (all 1s => mean=1.0)
# But window_size=5 and batch2 is 5, so: after batch2, recent=[0,0,0,0,0,1,1,1,1,1] -> keep last 5 = [1,1,1,1,1]
final_mean = ma_test.estimates[-1]
status = "PASS" if abs(final_mean - 1.0) < 1e-6 else "FAIL"
print(f"  {status}: After [0,0,0,0,0] then [1,1,1,1,1] with window=5, estimate={final_mean:.4f} (expected 1.0)")

# Claim 7: EWMA from Part C runs without errors
print("\n[CLAIM 7] Part C EWMA estimator runs without errors")
try:
    all_estimators = run_extended_convergence_study(true_prob=0.3, max_samples=10000, batch_size=100)
    for name in ['EWMA (α=0.99)', 'EWMA (α=0.95)']:
        est = all_estimators[name]
        final = est.estimates[-1]
        error = abs(final - 0.3)
        status = "PASS" if error < 0.1 else "WARN"
        print(f"  {status}: {name} final estimate = {final:.4f} (error = {error:.4f})")
except Exception as e:
    print(f"  FAIL: {e}")

# Claim 8: EWMA ValueError on invalid decay_factor
print("\n[CLAIM 8] EWMA raises ValueError for invalid decay_factor")
try:
    bad_ewma = ExponentiallyWeightedAverage(0.3, decay_factor=1.5)
    print("  FAIL: Expected ValueError but no exception raised")
except ValueError as e:
    print(f"  PASS: ValueError raised: {e}")

# Claim 9: Plotting code works (BUG 7 fix - no crash on non-empty lists)
print("\n[CLAIM 9] Plotting code works without error (BUG 7 fix)")
try:
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    for i, (name, estimator) in enumerate(estimators.items()):
        if len(estimator.estimates) > 0 and len(estimator.sample_sizes) > 0:
            axes[0].plot(estimator.sample_sizes, estimator.estimates,
                    label=name, color=colors[i % len(colors)], alpha=0.8, linewidth=2)
    axes[0].axhline(y=0.3, color='black', linestyle='--', linewidth=2, label='True Probability')
    axes[0].set_ylim(0, 1)
    for i, (name, estimator) in enumerate(estimators.items()):
        if len(estimator.estimates) > 0:
            errors = [abs(est - true_prob) for est in estimator.estimates]
            axes[1].plot(estimator.sample_sizes, errors, label=f'{name} Error',
                        color=colors[i % len(colors)], alpha=0.8)
    axes[1].set_yscale('log')
    plt.tight_layout()
    plt.savefig('/tmp/q16_convergence_plot.png')
    plt.close()
    print("  PASS: Plot saved to /tmp/q16_convergence_plot.png")
except Exception as e:
    print(f"  FAIL: {e}")

print("\n" + "=" * 60)
print("Final Estimates Summary:")
print(f"True Probability: {true_prob:.4f}")
for name, estimator in estimators.items():
    if estimator.estimates:
        final_est = estimator.estimates[-1]
        error = abs(final_est - true_prob)
        print(f"  {name:15s}: {final_est:.4f} (error: {error:.4f})")

print("=" * 60)
print("HARNESS COMPLETE")
