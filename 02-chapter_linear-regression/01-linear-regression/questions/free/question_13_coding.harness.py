# HARNESS for: question_13_coding.md (same folder)
# QUESTION-SHA256: 0ca511316a6dc8afd02fbc798b46d3ca303f2094325919850769df8dc27decc6
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for question_13_coding.md: Debug Gradient Descent Implementation
Tests:
1. That the buggy code fails after first iteration (w loses requires_grad, then gets AttributeError)
2. That the corrected code runs without errors and prints loss values
3. That the corrected code returns detached tensors (requires_grad=False)
4. That the robust version runs (possibly converging early)
"""
import torch
import torch.nn as nn

torch.manual_seed(42)

print("=" * 60)
print("CLAIM 1: Buggy code should fail after first iteration")
print("  (w = w - lr * w.grad creates a new tensor without requires_grad)")
print("=" * 60)

def buggy_gradient_descent(X, y, learning_rate=0.01, epochs=5):
    n_features = X.shape[1]
    w = torch.zeros(n_features, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)

    for epoch in range(epochs):
        y_pred = X @ w + b
        loss = torch.mean((y_pred - y)**2)
        loss.backward()

        # BUG: creates new tensor, breaks computational graph
        w = w - learning_rate * w.grad
        b = b - learning_rate * b.grad

        if epoch % 1 == 0:
            print(f'Epoch {epoch}, Loss: {loss.item():.6f}')

    return w, b

torch.manual_seed(42)
X_test = torch.randn(100, 3)
y_test = torch.randn(100)

try:
    w_buggy, b_buggy = buggy_gradient_descent(X_test, y_test, epochs=5)
    print(f"CLAIM 1 RESULT: Buggy code ran without error (unexpected)")
    print(f"  w requires_grad after run: {w_buggy.requires_grad}")
    print(f"  b requires_grad after run: {b_buggy.requires_grad}")
    # After w = w - lr * w.grad, the new w doesn't have requires_grad=True
    # So on next iteration, w.grad will be None, causing AttributeError on b = b - lr * b.grad
    # Actually the buggy code will fail at epoch=1 with: 'NoneType' has no attribute 'zero_'
    # Let's verify the error type
    if not w_buggy.requires_grad:
        print("  VERIFIED: w lost requires_grad=True after assignment (Bug 2 confirmed)")
    else:
        print("  NOTE: w still has requires_grad=True")
except Exception as e:
    print(f"CLAIM 1 RESULT: Buggy code raised {type(e).__name__}: {e}")
    print("  VERIFIED: Buggy code fails as expected")

print()
print("=" * 60)
print("CLAIM 2: Corrected code should run without errors")
print("=" * 60)

def gradient_descent_linear_regression(X, y, learning_rate=0.01, epochs=1000):
    n_features = X.shape[1]
    w = torch.zeros(n_features, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)

    for epoch in range(epochs):
        y_pred = X @ w + b
        loss = torch.mean((y_pred - y)**2)
        loss.backward()

        with torch.no_grad():
            w -= learning_rate * w.grad
            b -= learning_rate * b.grad
            w.grad.zero_()
            b.grad.zero_()

        if epoch % 100 == 0:
            print(f'Epoch {epoch}, Loss: {loss.item():.6f}')

    return w.detach(), b.detach()

torch.manual_seed(42)
X_test2 = torch.randn(100, 3)
y_test2 = torch.randn(100)

try:
    w_final, b_final = gradient_descent_linear_regression(X_test2, y_test2)
    print(f"CLAIM 2 RESULT: Corrected code ran without errors - VERIFIED")
    print()
    print("=" * 60)
    print("CLAIM 3: Corrected code returns detached tensors")
    print("=" * 60)
    print(f"w_final requires_grad: {w_final.requires_grad}")
    print(f"b_final requires_grad: {b_final.requires_grad}")
    if not w_final.requires_grad and not b_final.requires_grad:
        print("CLAIM 3 RESULT: Both tensors are detached (requires_grad=False) - VERIFIED")
    else:
        print("CLAIM 3 RESULT: FAILED - tensors still have requires_grad=True")
    print(f"Final weights: {w_final}")
    print(f"Final bias: {b_final}")
except Exception as e:
    print(f"CLAIM 2 RESULT: FAILED - corrected code raised {type(e).__name__}: {e}")

print()
print("=" * 60)
print("CLAIM 4: Robust version runs (possibly with early stopping)")
print("=" * 60)

def robust_gradient_descent_linear_regression(X, y, learning_rate=0.01, epochs=1000, tolerance=1e-6):
    assert X.shape[0] == y.shape[0], "X and y must have same number of samples"
    assert len(y.shape) == 1 or y.shape[1] == 1, "y must be 1-dimensional"

    X = X.float()
    y = y.float().squeeze()

    n_features = X.shape[1]
    w = torch.zeros(n_features, requires_grad=True, dtype=torch.float32)
    b = torch.zeros(1, requires_grad=True, dtype=torch.float32)

    prev_loss = float('inf')

    for epoch in range(epochs):
        y_pred = X @ w + b
        loss = torch.mean((y_pred - y)**2)

        if abs(prev_loss - loss.item()) < tolerance:
            print(f"Converged at epoch {epoch}")
            break

        loss.backward()

        with torch.no_grad():
            w -= learning_rate * w.grad
            b -= learning_rate * b.grad
            w.grad.zero_()
            b.grad.zero_()

        if epoch % 100 == 0:
            print(f'Epoch {epoch}, Loss: {loss.item():.6f}')

        prev_loss = loss.item()

    return w.detach(), b.detach()

torch.manual_seed(42)
X_test3 = torch.randn(100, 3)
y_test3 = torch.randn(100)

try:
    w_robust, b_robust = robust_gradient_descent_linear_regression(X_test3, y_test3)
    print("CLAIM 4 RESULT: Robust version ran without errors - VERIFIED")
    print(f"Final robust weights: {w_robust}")
    print(f"Final robust bias: {b_robust}")
except Exception as e:
    print(f"CLAIM 4 RESULT: FAILED - robust code raised {type(e).__name__}: {e}")

print()
print("=" * 60)
print("Summary: All claims tested")
print("=" * 60)
