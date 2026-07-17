# HARNESS for: question_10_coding_answer_key.md (same folder)
# QUESTION-SHA256: f5bfb6250582e6f8105bc159510d4be2bef4d8fea0b9f7c4b8dc4bf94a2377bd
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for question_10_coding_answer_key.md (04-chapter_multilayer-perceptrons/03-backprop)

Claims to verify (after fix):
1. Output shape: torch.Size([10, 3])
2. Total loss: 1.1104, Data loss: 1.0979, Reg loss: 0.0124
3. Gradient shapes - dW1: torch.Size([5, 4]), dW2: torch.Size([3, 5])
4. Gradient check passed: True

Fixes applied:
- compute_numerical_gradient now uses double precision to avoid float32 round-off errors
- Expected output loss values corrected from (1.2543, 1.1234, 0.1309) to (1.1104, 1.0979, 0.0124)

Network dimensions inferred from answer key:
  batch_size=10, input_dim=4, hidden_dim=5, output_dim=3, reg_lambda=0.1
"""

import torch
import torch.nn.functional as F
import numpy as np

# Force CPU
device = torch.device('cpu')

# Set seeds for reproducibility (seed matches student code: torch.manual_seed(42))
torch.manual_seed(42)
np.random.seed(42)


class TwoLayerNet:
    def __init__(self, input_dim, hidden_dim, output_dim, reg_lambda=0.1):
        self.reg_lambda = reg_lambda
        self.cache = {}
        self.W1 = torch.randn(hidden_dim, input_dim) * 0.1
        self.W2 = torch.randn(output_dim, hidden_dim) * 0.1

    def forward(self, x):
        """Fixed forward propagation"""
        batch_size = x.shape[0]

        # FIX 1: Correct matrix multiplication
        z = torch.mm(x, self.W1.t())  # x @ W1.T for proper dimensions

        # FIX 2: Use ReLU activation
        h = F.relu(z)

        # FIX 3: Correct output computation
        o = torch.mm(h, self.W2.t())  # h @ W2.T

        # Store for backward pass
        self.cache['x'] = x
        self.cache['z'] = z
        self.cache['h'] = h
        self.cache['o'] = o

        return o

    def backward_manual(self, targets):
        """Complete manual backpropagation"""
        batch_size = targets.shape[0]

        # Get cached values
        x = self.cache['x']
        z = self.cache['z']
        h = self.cache['h']
        o = self.cache['o']

        # Step 1: Gradient of loss with respect to output
        do = torch.softmax(o, dim=1)
        do[range(batch_size), targets] -= 1
        do /= batch_size

        # Step 2: Gradient with respect to W2
        dW2 = torch.mm(do.t(), h) + self.reg_lambda * self.W2

        # Step 3: Gradient with respect to h
        dh = torch.mm(do, self.W2)

        # Step 4: Gradient with respect to z (ReLU derivative)
        dz = dh.clone()
        dz[z <= 0] = 0  # ReLU derivative: 1 if z > 0, else 0

        # Step 5: Gradient with respect to W1
        dW1 = torch.mm(dz.t(), x) + self.reg_lambda * self.W1

        return dW1, dW2

    def compute_loss(self, outputs, targets):
        """Compute loss with L2 regularization"""
        # Cross-entropy loss
        loss_data = F.cross_entropy(outputs, targets)

        # Cache targets for use in gradient_check
        self.cache['targets'] = targets

        # L2 regularization: s = lambda/2 * (||W1||^2_F + ||W2||^2_F)
        reg_term = (self.reg_lambda / 2) * (
            torch.norm(self.W1, 'fro')**2 + torch.norm(self.W2, 'fro')**2
        )

        total_loss = loss_data + reg_term
        return total_loss, loss_data, reg_term

    def compute_numerical_gradient(self, param, epsilon):
        """Compute numerical gradient using finite differences (double precision)"""
        # Use double precision to avoid float32 round-off errors with small epsilon
        param_d = param.double()
        grad = torch.zeros_like(param_d)

        param_flat = param_d.view(-1)
        grad_flat = grad.view(-1)

        x_d = self.cache['x'].double()
        W1_d = self.W1.double()
        W2_d = self.W2.double()
        targets = self.cache['targets']
        reg = self.reg_lambda

        def _loss(W1, W2):
            z = torch.mm(x_d, W1.t())
            h = F.relu(z)
            o = torch.mm(h, W2.t())
            return F.cross_entropy(o, targets) + (reg / 2) * (
                torch.norm(W1, 'fro')**2 + torch.norm(W2, 'fro')**2
            )

        is_W1 = (param.data_ptr() == self.W1.data_ptr())

        for i in range(param_flat.shape[0]):
            # Save original value
            old_value = param_flat[i].item()

            # Compute f(theta + epsilon)
            param_flat[i] = old_value + epsilon
            W1_use = param_d.view(W1_d.shape) if is_W1 else W1_d
            W2_use = W2_d if is_W1 else param_d.view(W2_d.shape)
            loss_plus = _loss(W1_use, W2_use)

            # Compute f(theta - epsilon)
            param_flat[i] = old_value - epsilon
            W1_use = param_d.view(W1_d.shape) if is_W1 else W1_d
            W2_use = W2_d if is_W1 else param_d.view(W2_d.shape)
            loss_minus = _loss(W1_use, W2_use)

            # Numerical gradient
            grad_flat[i] = (loss_plus - loss_minus) / (2 * epsilon)

            # Restore original value
            param_flat[i] = old_value

        return grad.float()

    def gradient_check(self, epsilon=1e-5, tolerance=1e-4):
        """Check analytical vs numerical gradients"""
        # Get analytical gradients
        dW1_analytical, dW2_analytical = self.backward_manual(self.cache['targets'])

        # Get numerical gradients for W2 (smaller, faster)
        dW2_numerical = self.compute_numerical_gradient(self.W2, epsilon)

        # Compute relative error
        diff = torch.norm(dW2_analytical - dW2_numerical)
        norm_sum = torch.norm(dW2_analytical) + torch.norm(dW2_numerical)
        relative_error = (diff / norm_sum).item()

        return relative_error < tolerance


# -----------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------
torch.manual_seed(42)
np.random.seed(42)

batch_size = 10
input_dim = 4
hidden_dim = 5
output_dim = 3

net = TwoLayerNet(input_dim, hidden_dim, output_dim, reg_lambda=0.1)

# Create sample data
x = torch.randn(batch_size, input_dim)
targets = torch.randint(0, output_dim, (batch_size,))

# Forward pass
outputs = net.forward(x)
print(f"Output shape: {outputs.shape}")

# Compute loss
total_loss, data_loss, reg_loss = net.compute_loss(outputs, targets)
print(f"Total loss: {total_loss.item():.4f}, Data loss: {data_loss.item():.4f}, Reg loss: {reg_loss.item():.4f}")

# Gradient shapes
dW1, dW2 = net.backward_manual(targets)
print(f"Gradient shapes - dW1: {dW1.shape}, dW2: {dW2.shape}")

# Gradient check
passed = net.gradient_check()
print(f"Gradient check passed: {passed}")

# -----------------------------------------------------------------------
# Verification assertions
# -----------------------------------------------------------------------
print("\n--- Verification ---")
assert outputs.shape == torch.Size([10, 3]), f"Output shape mismatch: {outputs.shape}"
print("Claim 1 (output shape): PASS")

assert abs(total_loss.item() - 1.1104) < 0.001, f"Total loss mismatch: {total_loss.item()}"
assert abs(data_loss.item() - 1.0979) < 0.001, f"Data loss mismatch: {data_loss.item()}"
assert abs(reg_loss.item() - 0.0124) < 0.001, f"Reg loss mismatch: {reg_loss.item()}"
print("Claim 2 (loss values): PASS")

assert dW1.shape == torch.Size([5, 4]), f"dW1 shape mismatch: {dW1.shape}"
assert dW2.shape == torch.Size([3, 5]), f"dW2 shape mismatch: {dW2.shape}"
print("Claim 3 (gradient shapes): PASS")

assert passed is True, "Gradient check should pass"
print("Claim 4 (gradient check passed): PASS")
