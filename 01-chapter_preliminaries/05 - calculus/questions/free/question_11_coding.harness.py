# HARNESS for: question_11_coding.md (same folder)
# QUESTION-SHA256: 8f4a191e24368a177aeeebe3a3293e2888943feccb1c2be92d796bf38e93d6bb
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
import torch
import numpy as np
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---- Question's given code ----

def loss_function(w, x, y):
    """
    Simple linear model with L2 loss
    w: weights [w1, w2, bias] (3D vector)
    x: input [x1, x2] (2D vector)
    y: target scalar
    """
    prediction = w[0] * x[0] + w[1] * x[1] + w[2]
    loss = 0.5 * (prediction - y) ** 2
    return loss


# ---- Part A Solution ----

def numerical_gradient(w, x, y, h=1e-5):
    grad = np.zeros_like(w)

    for i in range(len(w)):
        # Create perturbation vectors
        w_plus = w.copy()
        w_plus[i] += h
        w_minus = w.copy()
        w_minus[i] -= h

        # Compute central difference (more accurate than forward difference)
        grad[i] = (loss_function(w_plus, x, y) - loss_function(w_minus, x, y)) / (2 * h)

    return grad


# ---- Part B Solution ----

def analytical_gradient(w, x, y):
    # Compute prediction
    prediction = w[0] * x[0] + w[1] * x[1] + w[2]

    # Compute error
    error = prediction - y

    # Apply chain rule: dL/dw = dL/dpred * dpred/dw
    # dL/dpred = error (from L = 0.5 * error^2)
    # dpred/dw = [x[0], x[1], 1]

    grad = np.array([
        error * x[0],  # dL/dw[0]
        error * x[1],  # dL/dw[1]
        error * 1      # dL/dw[2] (bias)
    ])

    return grad


# ---- Part C: compare_methods ----

def compare_methods():
    w = np.array([0.5, -0.3, 0.1])
    x = np.array([2.0, -1.0])
    y = 0.8

    # Accuracy comparison
    num_grad = numerical_gradient(w, x, y)
    ana_grad = analytical_gradient(w, x, y)

    print(f"Numerical gradient: {num_grad}")
    print(f"Analytical gradient: {ana_grad}")
    print(f"Difference (error): {np.abs(num_grad - ana_grad)}")
    print(f"Max error: {np.max(np.abs(num_grad - ana_grad))}")

    # Timing comparison
    n_runs = 10000

    # Time numerical method
    start = time.time()
    for _ in range(n_runs):
        _ = numerical_gradient(w, x, y)
    numerical_time = time.time() - start

    # Time analytical method
    start = time.time()
    for _ in range(n_runs):
        _ = analytical_gradient(w, x, y)
    analytical_time = time.time() - start

    print(f"\nTiming Comparison ({n_runs} runs):")
    print(f"Numerical method: {numerical_time:.4f} seconds")
    print(f"Analytical method: {analytical_time:.4f} seconds")
    print(f"Speedup: {numerical_time/analytical_time:.2f}x")

    return num_grad, ana_grad, numerical_time, analytical_time


# ---- Run and verify claims ----

print("=" * 60)
print("Claim verification for question_11_coding")
print("=" * 60)

num_grad, ana_grad, numerical_time, analytical_time = compare_methods()

print()
print("--- Claim verification ---")

# Claim 1: Numerical gradient = [1.2, -0.6, 0.6]
expected_grad = np.array([1.2, -0.6, 0.6])
print(f"CLAIM: Numerical gradient ≈ [1.2, -0.6, 0.6]")
print(f"  ACTUAL: {num_grad}")
print(f"  MATCH: {np.allclose(num_grad, expected_grad, atol=1e-6)}")

# Claim 2: Analytical gradient = [1.2, -0.6, 0.6]
print(f"CLAIM: Analytical gradient = [1.2, -0.6, 0.6]")
print(f"  ACTUAL: {ana_grad}")
print(f"  MATCH: {np.allclose(ana_grad, expected_grad, atol=1e-10)}")

# Claim 3 & 4: Max error ~ 1.199e-11
diff = np.abs(num_grad - ana_grad)
max_err = np.max(diff)
print(f"CLAIM: Max error ≈ 1.1990408665951691e-11")
print(f"  ACTUAL: {max_err}")
print(f"  MATCH: {abs(max_err - 1.1990408665951691e-11) < 1e-13}")

# Claim 5: Numerical > Analytical in time (speedup > 1)
speedup = numerical_time / analytical_time
print(f"CLAIM: Numerical method is slower than analytical (speedup > 1)")
print(f"  ACTUAL speedup: {speedup:.2f}x")
print(f"  MATCH: {speedup > 1}")
