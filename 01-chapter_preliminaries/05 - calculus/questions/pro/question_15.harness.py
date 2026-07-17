# HARNESS for: question_15.md (same folder)
# QUESTION-SHA256: c6ff01c33bf0d7d283a1993a7c186e09714f99b95aa391ce930bc309ded0324c
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying question_15.md: Numerical Derivative Implementation and Analysis
"""
import numpy as np

# No randomness in this question — no seed needed.

# ── Function definitions ─────────────────────────────────────────────────────

def f(x):
    """f(x) = 3x^2 - 4x"""
    return 3 * x**2 - 4 * x

def numerical_derivative(func, x, h):
    return (func(x + h) - func(x)) / h

def analytical_derivative(x):
    return 6 * x - 4

def gradient_descent_step(x_current, learning_rate, func):
    h = 1e-8
    gradient = numerical_derivative(func, x_current, h)
    return x_current - learning_rate * gradient

# ── CLAIM 1: analytical_derivative at x=1.0 equals 2.0 ──────────────────────
x_test = 1.0
analytical_result = analytical_derivative(x_test)
print(f"CLAIM 1 — analytical_derivative(1.0) = {analytical_result:.8f}  (expected 2.0)")
assert abs(analytical_result - 2.0) < 1e-12, f"FAIL: got {analytical_result}"

# ── CLAIM 2: numerical_derivative approaches 2.0 as h shrinks ───────────────
print("\nCLAIM 2 — Convergence of numerical derivative to analytical result:")
print("h={h:.1e}, numerical={num:.8f}, analytical={ana:.8f}, error={err:.2e}")
h_values = [10**(-i) for i in range(1, 16)]
errors = []
for h in h_values:
    numerical_result = numerical_derivative(f, x_test, h)
    error = abs(numerical_result - analytical_result)
    errors.append(error)
    print(f'  h={h:.1e}, numerical={numerical_result:.8f}, '
          f'analytical={analytical_result:.8f}, error={error:.2e}')

# ── CLAIM 3: Optimal h is in range 1e-8 to 1e-5 ─────────────────────────────
min_error_idx = np.argmin(errors)
optimal_h = h_values[min_error_idx]
min_error = errors[min_error_idx]
print(f"\nCLAIM 3 — Optimal h: {optimal_h:.1e} with error: {min_error:.2e}")
# The explanation says "typically around 1e-8 to 1e-5"
assert 1e-9 <= optimal_h <= 1e-4, f"WARN: optimal_h={optimal_h} outside expected range 1e-9..1e-4"
print(f"  optimal_h={optimal_h:.1e} — in expected range [1e-8..1e-5]: {1e-8 <= optimal_h <= 1e-5}")

# ── CLAIM 4: Gradient descent converges to x ≈ 2/3 ──────────────────────────
print("\nCLAIM 4 — Gradient descent (20 steps, lr=0.1, x0=0.0):")
x = 0.0
learning_rate = 0.1
history = [x]

for i in range(20):
    x = gradient_descent_step(x, learning_rate, f)
    history.append(x)
    print(f'  Step {i+1}: x = {x:.6f}, f(x) = {f(x):.6f}')

print(f'\n  Final result: x = {x:.6f}')
print(f'  Analytical minimum: x = {2/3:.6f}')
final_error = abs(x - 2/3)
print(f'  Error: {final_error:.8f}')

# Check convergence: should be very close to 2/3
assert final_error < 1e-4, f"FAIL: gradient descent didn't converge; error={final_error}"
print(f"\nCLAIM 4 verified: x converged to {x:.6f}, error={final_error:.2e} < 1e-4")

# ── CLAIM 5: gradient_descent_step uses h=1e-8 (implicit: result is accurate) -
# Verify one step manually
x_start = 0.0
x_after_step1 = gradient_descent_step(x_start, 0.1, f)
# At x=0, f'(0) = 6*0 - 4 = -4; step = 0 - 0.1*(-4) = 0.4
expected_step1 = 0.0 - 0.1 * (-4.0)
print(f"\nCLAIM 5 — gradient_descent_step at x=0: got {x_after_step1:.8f}, expected ~{expected_step1:.8f}")
assert abs(x_after_step1 - expected_step1) < 1e-5, f"FAIL: got {x_after_step1}"
print("  PASS")

print("\n=== ALL CLAIMS VERIFIED ===")
