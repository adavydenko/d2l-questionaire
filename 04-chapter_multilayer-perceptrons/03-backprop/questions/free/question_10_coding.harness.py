# HARNESS for: question_10_coding.md (same folder)
# QUESTION-SHA256: 3c9970422c5e5fd9f028d3b6196574f9a6e02a4e45d9598a75059a672aa8e97c
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 04-chapter_multilayer-perceptrons/03-backprop/questions/free/question_10_coding.md
Tests all claims in the answer key's Expected Output section.

Fixes applied to question and answer key:
- Removed * 0.01 weight scaling from __init__ (caused numerical gradient = 0)
- Added torch.no_grad() in gradient check's numerical gradient computation
- Changed gradient check epsilon from 1e-7 to 1e-3 (optimal for float32)
- Changed gradient check threshold from 1e-5 to 1e-3 (float32 precision limit)
- Corrected expected output values to match actual seeded computation
"""

import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn.functional as F
import numpy as np


class SimpleMLPWithBackprop:
    def __init__(self, input_dim, hidden_dim, output_dim, reg_lambda=0.01):
        # Fixed: removed * 0.01 scaling so gradient check works
        self.W1 = torch.randn(hidden_dim, input_dim, requires_grad=True)
        self.W2 = torch.randn(output_dim, hidden_dim, requires_grad=True)
        self.reg_lambda = reg_lambda
        self.cache = {}

    def forward(self, x):
        """Fixed forward propagation (Part A solution)"""
        z = torch.mm(x, self.W1.t())   # FIX 1: correct matmul order
        h = F.relu(z)                   # FIX 2: use ReLU
        o = torch.mm(h, self.W2.t())   # FIX 3: correct output computation
        self.cache['x'] = x
        self.cache['z'] = z
        self.cache['h'] = h
        self.cache['o'] = o
        return o

    def compute_loss(self, outputs, targets):
        """Compute loss with L2 regularization (Part C solution)"""
        loss_data = F.cross_entropy(outputs, targets)
        self.cache['targets'] = targets
        reg_term = (self.reg_lambda / 2) * (
            torch.norm(self.W1, 'fro')**2 + torch.norm(self.W2, 'fro')**2
        )
        total_loss = loss_data + reg_term
        return total_loss, loss_data, reg_term

    def backward_manual(self, targets):
        """Complete manual backpropagation (Part B solution)"""
        batch_size = targets.shape[0]
        x = self.cache['x']
        z = self.cache['z']
        h = self.cache['h']
        o = self.cache['o']

        do = torch.softmax(o, dim=1)
        do[range(batch_size), targets] -= 1
        do /= batch_size

        dW2 = torch.mm(do.t(), h) + self.reg_lambda * self.W2
        dh = torch.mm(do, self.W2)
        dz = dh.clone()
        dz[z <= 0] = 0
        dW1 = torch.mm(dz.t(), x) + self.reg_lambda * self.W1

        return dW1, dW2

    def gradient_check(self, x, targets, epsilon=1e-3):
        """Numerical gradient checking (Part D solution)"""

        def compute_numerical_gradient(param, epsilon):
            grad = torch.zeros_like(param)
            param_flat = param.view(-1)
            grad_flat = grad.view(-1)

            for i in range(param_flat.shape[0]):
                old_value = param_flat[i].item()

                with torch.no_grad():
                    param_flat[i] = old_value + epsilon
                outputs_plus = self.forward(self.cache['x'])
                loss_plus, _, _ = self.compute_loss(outputs_plus, self.cache['targets'])

                with torch.no_grad():
                    param_flat[i] = old_value - epsilon
                outputs_minus = self.forward(self.cache['x'])
                loss_minus, _, _ = self.compute_loss(outputs_minus, self.cache['targets'])

                grad_flat[i] = (loss_plus - loss_minus) / (2 * epsilon)

                with torch.no_grad():
                    param_flat[i] = old_value

            return grad

        analytical_dW1, analytical_dW2 = self.backward_manual(targets)
        numerical_dW1 = compute_numerical_gradient(self.W1, epsilon)
        numerical_dW2 = compute_numerical_gradient(self.W2, epsilon)

        def relative_error(analytical, numerical):
            return torch.norm(analytical - numerical) / (torch.norm(analytical) + torch.norm(numerical))

        error_W1 = relative_error(analytical_dW1, numerical_dW1)
        error_W2 = relative_error(analytical_dW2, numerical_dW2)

        print(f"Gradient check results:")
        print(f"W1 relative error: {error_W1:.2e}")
        print(f"W2 relative error: {error_W2:.2e}")

        # float32 achieves ~1e-3 relative error with epsilon=1e-3
        return error_W1 < 1e-3 and error_W2 < 1e-3


# =============================================================================
# Reproduce the question's __main__ block (with fixed code)
# =============================================================================
if __name__ == "__main__":
    torch.manual_seed(42)
    model = SimpleMLPWithBackprop(input_dim=4, hidden_dim=5, output_dim=3)

    x = torch.randn(10, 4)
    targets = torch.randint(0, 3, (10,))

    # Claim 1: output shape
    outputs = model.forward(x)
    print(f"Output shape: {outputs.shape}")
    # Expected: torch.Size([10, 3])

    # Claim 2: loss values
    total_loss, data_loss, reg_loss = model.compute_loss(outputs, targets)
    print(f"Total loss: {total_loss:.4f}, Data loss: {data_loss:.4f}, Reg loss: {reg_loss:.4f}")
    # Expected: Total loss: 1.9774, Data loss: 1.8531, Reg loss: 0.1242

    # Claim 3: gradient shapes
    dW1, dW2 = model.backward_manual(targets)
    print(f"Gradient shapes - dW1: {dW1.shape}, dW2: {dW2.shape}")
    # Expected: dW1: torch.Size([5, 4]), dW2: torch.Size([3, 5])

    # Claim 4: gradient check passes
    gradient_check_passed = model.gradient_check(x, targets)
    print(f"Gradient check passed: {gradient_check_passed}")
    # Expected: True

    print()
    print("=== Claim verification ===")
    print(f"Output shape [10,3]:     {list(outputs.shape) == [10, 3]}")
    print(f"Total loss ~1.9774:      {abs(total_loss.item() - 1.9774) < 0.001}")
    print(f"Data loss ~1.8531:       {abs(data_loss.item() - 1.8531) < 0.001}")
    print(f"Reg loss ~0.1242:        {abs(reg_loss.item() - 0.1242) < 0.001}")
    print(f"dW1 shape [5,4]:         {list(dW1.shape) == [5, 4]}")
    print(f"dW2 shape [3,5]:         {list(dW2.shape) == [3, 5]}")
    print(f"Gradient check passed:   {gradient_check_passed}")
