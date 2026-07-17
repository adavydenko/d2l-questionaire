# HARNESS for: coding_q02.md (same folder)
# QUESTION-SHA256: a324e14ac454f38de0ef44481f66041428df02f6aab5a4dbe5fc47de1102d050
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 04-chapter_multilayer-perceptrons/03-backprop/questions/pro/coding_q02.md
Tests:
  1. dW shape == [4, 3]
  2. db shape == [3]
  3. grad_input shape == [2, 4]
  4. Numerical gradient check: analytical vs numerical gradients close (small diff)

Fix applied: original answer code used eps=1e-7 (too small for float32) and mutated
layer.W in-place without torch.no_grad() while x had requires_grad=True, corrupting
the autograd graph. Fixed to use eps=1e-5, torch.no_grad(), and x.detach().
"""

import torch
import numpy as np

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)


class CustomLinearLayer:
    def __init__(self, input_size, output_size):
        # Initialize weights with Xavier initialization
        self.W = torch.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        self.b = torch.zeros(output_size)

        # Gradients (to be computed in backward pass)
        self.dW = None
        self.db = None

        # Cache for backward pass
        self.input_cache = None

    def forward(self, x):
        """Forward pass: y = xW + b"""
        self.input_cache = x.clone()  # Cache input for backward pass
        return torch.matmul(x, self.W) + self.b

    def backward(self, grad_output):
        """Backward pass: Compute gradients using chain rule"""
        batch_size = grad_output.shape[0]

        # Solution 1: Compute gradient w.r.t. weights (dW)
        self.dW = torch.matmul(self.input_cache.T, grad_output)

        # Solution 2: Compute gradient w.r.t. bias (db)
        self.db = torch.sum(grad_output, dim=0)

        # Solution 3: Compute gradient w.r.t. input (grad_input)
        grad_input = torch.matmul(grad_output, self.W.T)

        return grad_input


def test_custom_layer():
    layer = CustomLinearLayer(4, 3)
    x = torch.randn(2, 4, requires_grad=True)

    # Forward and backward pass
    y = layer.forward(x)
    loss = y.sum()
    grad_output = torch.ones_like(y)
    grad_input = layer.backward(grad_output)

    # Verify shapes (claims from answer key)
    print(f"dW shape: {layer.dW.shape} (should be [4, 3])")
    print(f"db shape: {layer.db.shape} (should be [3])")
    print(f"grad_input shape: {grad_input.shape} (should be [2, 4])")

    # Assertions for shape claims
    assert list(layer.dW.shape) == [4, 3], f"dW shape mismatch: {layer.dW.shape}"
    assert list(layer.db.shape) == [3], f"db shape mismatch: {layer.db.shape}"
    assert list(grad_input.shape) == [2, 4], f"grad_input shape mismatch: {grad_input.shape}"
    print("All shape assertions passed!")

    # Fixed numerical gradient check (from corrected answer)
    # eps=1e-5 (float32 safe), torch.no_grad() + x.detach() to avoid autograd corruption
    def numerical_gradient_check():
        eps = 1e-5
        x_det = x.detach()
        max_diff = 0.0

        with torch.no_grad():
            for i in range(layer.W.shape[0]):
                for j in range(layer.W.shape[1]):
                    # Perturb weight
                    layer.W[i, j] += eps
                    loss_plus = layer.forward(x_det).sum()

                    layer.W[i, j] -= 2 * eps
                    loss_minus = layer.forward(x_det).sum()

                    # Restore original weight
                    layer.W[i, j] += eps

                    # Numerical gradient
                    numerical_grad = (loss_plus - loss_minus) / (2 * eps)
                    analytical_grad = layer.dW[i, j]

                    # Check if close
                    diff = abs(numerical_grad - analytical_grad)
                    if diff > max_diff:
                        max_diff = diff
                    print(f"Weight [{i},{j}]: Numerical={numerical_grad:.6f}, "
                          f"Analytical={analytical_grad:.6f}, Diff={diff:.8f}")

        print(f"\nMax diff in weight gradients: {max_diff:.2e}")
        assert max_diff < 0.02, f"Gradient check failed: max diff = {max_diff}"
        print("Numerical gradient check PASSED - analytical and numerical gradients match!")

    numerical_gradient_check()


test_custom_layer()
