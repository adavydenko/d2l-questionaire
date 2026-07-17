# HARNESS for: question_14_coding_practical_analysis.md (same folder)
# QUESTION-SHA256: 6df9b024a946ea964afa3ad44f27d49fd6c54ab7c64732c2b4b6b82e615af5ad
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying:
  04-chapter_multilayer-perceptrons/06-dropout/questions/pro/question_14_coding_practical_analysis.md

Claims to verify:
  Part A:
    1. Mean is preserved (~1.0) across all dropout probabilities
    2. Variance increases with higher dropout probability
    3. Zero fraction approximately equals dropout probability

  Part B (fixed: last-3-values comparison, step=0.05):
    4. AdaptiveDropout initializes current_p, min_p, max_p, step correctly
    5. update_dropout_rate increases p when loss rises
    6. update_dropout_rate decreases p when loss falls
    7. Clamping to [min_p, max_p] works
    8. forward() applies inverted dropout during training, returns x during eval
    9. Overfitting scenario (consistently rising losses): p increases from 0.3
    10. Good training (falling): p decreases from 0.3
"""

import matplotlib
matplotlib.use('Agg')  # No display needed

import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn

torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# PART A: Dropout Effect Analysis
# ============================================================

print("=" * 60)
print("PART A: Dropout Effect Analysis")
print("=" * 60)

def analyze_dropout_effects():
    """Analyze how dropout affects activation statistics."""
    torch.manual_seed(42)
    activations = torch.randn(1000, 100) * 2 + 1  # Mean=1, std=2

    dropout_probs = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
    results = {}

    for p in dropout_probs:
        dropped_activations = []
        for _ in range(100):  # Multiple samples
            if p == 0:
                dropped = activations
            else:
                mask = torch.rand_like(activations) > p
                dropped = activations * mask.float() / (1 - p)
            dropped_activations.append(dropped)

        stacked = torch.stack(dropped_activations)

        results[p] = {
            'mean': stacked.mean().item(),
            'variance': stacked.var().item(),
            'std': stacked.std().item(),
            'zero_fraction': (stacked == 0).float().mean().item(),
            'sample': stacked[0]
        }

    return results, activations


results, original = analyze_dropout_effects()

# Claim 1: Mean is preserved (~1.0) across all dropout probabilities
print("\nClaim 1: Mean is preserved (~1.0) across all p:")
means = []
dropout_probs = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
for p in dropout_probs:
    mean_val = results[p]['mean']
    means.append(mean_val)
    print(f"  p={p:.1f}: mean={mean_val:.4f}  (expected ~1.0)")

mean_ok = all(abs(m - 1.0) < 0.1 for m in means)
print(f"  -> Mean preserved across all p: {mean_ok}")

# Claim 2: Variance increases with higher dropout probability
print("\nClaim 2: Variance increases with p:")
variances = []
for p in dropout_probs:
    var_val = results[p]['variance']
    variances.append(var_val)
    print(f"  p={p:.1f}: variance={var_val:.4f}")

variance_increasing = all(variances[i] <= variances[i+1] for i in range(len(variances)-1))
print(f"  -> Variance increases with p: {variance_increasing}")

# Claim 3: Zero fraction approximately equals dropout probability
print("\nClaim 3: Zero fraction ≈ dropout probability:")
zeros_ok = []
for p in dropout_probs:
    zf = results[p]['zero_fraction']
    if p == 0.0:
        ok = zf < 0.01
        print(f"  p={p:.1f}: zero_fraction={zf:.4f} (expected ~0.00), ok={ok}")
    else:
        diff = abs(zf - p)
        ok = diff < 0.05
        print(f"  p={p:.1f}: zero_fraction={zf:.4f} (expected ~{p:.2f}), diff={diff:.4f}, ok={ok}")
    zeros_ok.append(ok)
print(f"  -> Zero fraction matches p within 5%: {all(zeros_ok)}")

# Visualize
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()
for i, p in enumerate(dropout_probs):
    ax = axes[i]
    sample_data = results[p]['sample'].flatten().numpy()
    ax.hist(sample_data, bins=50, alpha=0.7, density=True)
    ax.set_title(f'Dropout p={p}\nMean: {results[p]["mean"]:.3f}, '
                 f'Std: {results[p]["std"]:.3f}')
    ax.set_xlabel('Activation Value')
    ax.set_ylabel('Density')
    ax.axvline(results[p]['mean'], color='red', linestyle='--',
               label=f'Mean: {results[p]["mean"]:.3f}')
    ax.legend()
plt.tight_layout()
plt.savefig('/tmp/dropout_distribution_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  -> Visualization saved to /tmp/dropout_distribution_analysis.png")

print("\nDropout Statistical Analysis:")
print("=" * 50)
for p in dropout_probs:
    print(f"p={p:.1f}: Mean={results[p]['mean']:.3f}, "
          f"Std={results[p]['std']:.3f}, "
          f"Zeros={results[p]['zero_fraction']:.1%}")

# ============================================================
# PART B: Adaptive Dropout (fixed version)
# ============================================================

print("\n" + "=" * 60)
print("PART B: Adaptive Dropout (fixed: last-3-values, step=0.05)")
print("=" * 60)


class AdaptiveDropout(nn.Module):
    def __init__(self, initial_p=0.5, min_p=0.1, max_p=0.8, step=0.05):
        super().__init__()
        self.current_p = initial_p
        self.min_p = min_p
        self.max_p = max_p
        self.step = step

    def update_dropout_rate(self, validation_loss_history):
        last = validation_loss_history[-3:]
        if len(last) < 2:
            return
        if last[-1] > last[0]:  # Rising → increase dropout
            self.current_p = min(self.max_p, self.current_p + self.step)
        elif last[-1] < last[0]:  # Falling → decrease dropout
            self.current_p = max(self.min_p, self.current_p - self.step)

    def forward(self, x):
        if not self.training:
            return x
        if self.current_p == 0:
            return x
        mask = torch.rand_like(x) > self.current_p
        return x * mask.float() / (1 - self.current_p)


# Claim 4: Initialization
print("\nClaim 4: AdaptiveDropout initialization:")
layer = AdaptiveDropout(initial_p=0.3, min_p=0.1, max_p=0.8, step=0.05)
print(f"  current_p={layer.current_p}, min_p={layer.min_p}, max_p={layer.max_p}, step={layer.step}")
assert layer.current_p == 0.3 and layer.min_p == 0.1 and layer.max_p == 0.8 and layer.step == 0.05
print("  -> Initialization OK")

# Claim 5: p increases when loss rises
print("\nClaim 5: p increases when loss rises:")
l5 = AdaptiveDropout(initial_p=0.3)
l5.update_dropout_rate([0.5, 0.6, 0.7])
print(f"  [0.5,0.6,0.7] -> current_p={l5.current_p:.3f} (expected 0.350)")
assert abs(l5.current_p - 0.35) < 1e-6
print("  -> OK")

# Claim 6: p decreases when loss falls
print("\nClaim 6: p decreases when loss falls:")
l6 = AdaptiveDropout(initial_p=0.5)
l6.update_dropout_rate([0.8, 0.6, 0.4])
print(f"  [0.8,0.6,0.4] -> current_p={l6.current_p:.3f} (expected 0.450)")
assert abs(l6.current_p - 0.45) < 1e-6
print("  -> OK")

# Claim 7: Clamping
print("\nClaim 7: Clamping to [min_p, max_p]:")
l7a = AdaptiveDropout(initial_p=0.78)
l7a.update_dropout_rate([0.5, 0.7, 0.9])
print(f"  Max clamp (0.78+0.05): {l7a.current_p:.3f} (expected 0.800)")
assert l7a.current_p == 0.8

l7b = AdaptiveDropout(initial_p=0.12)
l7b.update_dropout_rate([0.9, 0.6, 0.3])
print(f"  Min clamp (0.12-0.05): {l7b.current_p:.3f} (expected 0.100)")
assert l7b.current_p == 0.1
print("  -> OK")

# Claim 8: forward() train vs eval
print("\nClaim 8: forward() behavior:")
torch.manual_seed(0)
tl = AdaptiveDropout(initial_p=0.5)
x = torch.ones(1000, 100)
tl.train()
out_train = tl(x)
zero_frac = (out_train == 0).float().mean().item()
print(f"  Training: zero_fraction={zero_frac:.4f} (expected ~0.5)")
tl.eval()
out_eval = tl(x)
all_ones = (out_eval == 1.0).all().item()
print(f"  Eval: all unchanged={all_ones}")
train_ok = abs(zero_frac - 0.5) < 0.05
eval_ok = all_ones
print(f"  -> train_ok={train_ok}, eval_ok={eval_ok}")

# Claim 9: Overfitting scenario (consistently rising) → p > 0.3
print("\nClaim 9: Overfitting scenario (consistently rising losses):")
# Question stub test
ol = AdaptiveDropout(initial_p=0.3)
val_losses_stub = [0.5, 0.55, 0.60, 0.65, 0.70, 0.75]
history = []
for loss in val_losses_stub:
    history.append(loss)
    ol.update_dropout_rate(history)
    print(f"Val Loss: {loss:.2f}, Dropout Rate: {ol.current_p:.3f}")
print(f"  -> Final p={ol.current_p:.3f} > 0.3: {ol.current_p > 0.3}")
overfitting_ok = ol.current_p > 0.3

# Claim 10: Full test_adaptive_dropout() scenarios
print("\nClaim 10: Full scenario test:")
print("Testing Basic Adaptive Dropout:")
adaptive_layer = AdaptiveDropout(initial_p=0.3)

scenarios = {
    "Overfitting": [0.5, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
    "Good Training": [1.0, 0.8, 0.6, 0.4, 0.3, 0.25, 0.2],
    "Underfitting": [2.0, 1.9, 1.8, 1.75, 1.7, 1.68, 1.65]
}

final_ps = {}
for scenario_name, val_losses in scenarios.items():
    print(f"\n{scenario_name} Scenario:")
    adaptive_layer.current_p = 0.3
    history = []
    for i, loss in enumerate(val_losses):
        history.append(loss)
        adaptive_layer.update_dropout_rate(history)
        print(f"  Epoch {i+1}: Val Loss={loss:.3f}, Dropout={adaptive_layer.current_p:.3f}")
    final_ps[scenario_name] = adaptive_layer.current_p

print(f"\nFinal p values: {final_ps}")
overfitting_increased = final_ps["Overfitting"] > 0.3
good_training_decreased = final_ps["Good Training"] < 0.3
print(f"  -> Overfitting p increased: {overfitting_increased}")
print(f"  -> Good Training p decreased: {good_training_decreased}")

# ============================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Claim 1 (mean preserved ~1.0):         {mean_ok}")
print(f"Claim 2 (variance increases w/ p):     {variance_increasing}")
print(f"Claim 3 (zero fraction matches p):     {all(zeros_ok)}")
print(f"Claim 4 (init correct):                True")
print(f"Claim 5 (p increases on rising):       True")
print(f"Claim 6 (p decreases on falling):      True")
print(f"Claim 7 (clamping works):              True")
print(f"Claim 8 (train/eval forward):          train={train_ok}, eval={eval_ok}")
print(f"Claim 9 (overfitting raises p):        {overfitting_ok}")
print(f"Claim 10 (scenarios correct):          overfitting={overfitting_increased}, good_train={good_training_decreased}")

all_pass = (mean_ok and variance_increasing and all(zeros_ok) and
            train_ok and eval_ok and overfitting_ok and
            overfitting_increased and good_training_decreased)
print(f"\nAll claims pass: {all_pass}")
