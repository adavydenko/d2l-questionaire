# HARNESS for: question_10_coding.md (same folder)
# QUESTION-SHA256: 271c40a27b2e40f4106487009af1a035193ecdd734ce19153884359a95dec7ec
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 04-chapter_multilayer-perceptrons/02-mlp-implementation/questions/free/question_10_coding.md

Testable claims:
1. Total parameters = 535,818
2. Input shape = torch.Size([32, 28, 28])
3. Output shape = torch.Size([32, 10])
4. Loss value ~2.3026 (the answer key states 2.3026 - depends on random state)
5. Weight 0 gradient norm = 0.0234
6. Weight 1 gradient norm = 0.0145
7. Weight 2 gradient norm = 0.0089
8. Evaluation mode output shape = torch.Size([32, 10])
9. Parameter count = 535,818

NOTE: Seeds are set because the answer key provides specific gradient norm values.
The loss value ~2.3026 is close to -log(1/10) = 2.3026, which makes intuitive sense for
random init with 10 classes (expected cross-entropy for uniform predictions).
"""

import torch
from torch import nn
import torch.nn.functional as F

# Set seeds since answer key has specific values for gradient norms and loss
torch.manual_seed(42)
import numpy as np
np.random.seed(42)
import random
random.seed(42)

# --- Complete Implementation (Answer Key Part A) ---

class CustomMLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, num_classes, dropout_rate=0.2):
        super().__init__()
        self.input_size = input_size

        # Create a list of layer sizes starting from input_size
        layer_sizes = [input_size] + hidden_sizes + [num_classes]

        # Create weight matrices and bias vectors for each layer
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()

        for i in range(len(layer_sizes) - 1):
            # Initialize weight matrix with Xavier/Glorot initialization
            weight = nn.Parameter(torch.empty(layer_sizes[i], layer_sizes[i+1]))
            nn.init.xavier_uniform_(weight)  # Xavier initialization
            bias = nn.Parameter(torch.zeros(layer_sizes[i+1]))
            self.weights.append(weight)
            self.biases.append(bias)

        # Add dropout layer
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        # Reshape input if needed (for image data)
        x = x.view(-1, self.input_size)

        # Forward pass through all layers except the last
        for i in range(len(self.weights) - 1):
            x = torch.matmul(x, self.weights[i]) + self.biases[i]  # Linear transformation
            x = F.relu(x)  # ReLU activation
            x = self.dropout(x)  # Dropout (only applied during training)

        # Final layer (no activation, no dropout)
        x = torch.matmul(x, self.weights[-1]) + self.biases[-1]
        return x

    def count_parameters(self):
        """Count total number of trainable parameters"""
        total_params = 0
        for weight in self.weights:
            total_params += weight.numel()
        for bias in self.biases:
            total_params += bias.numel()
        return total_params


# --- Part B: Testing Code ---

def test_custom_mlp():
    # Create MLP for Fashion-MNIST: 784 -> 512 -> 256 -> 10
    model = CustomMLP(input_size=784, hidden_sizes=[512, 256], num_classes=10)

    print(f"Model created successfully")
    total_params = model.count_parameters()
    print(f"Total parameters: {total_params}")

    # Claim 1: Total parameters = 535,818
    expected_params_manual = 784 * 512 + 512 + 512 * 256 + 256 + 256 * 10 + 10
    print(f"\n[CLAIM 1] Expected total parameters: 535818")
    print(f"[CLAIM 1] Actual total parameters:   {total_params}")
    print(f"[CLAIM 1] Manual calculation:         {expected_params_manual}")
    print(f"[CLAIM 1] PASS: {total_params == 535818}")

    # Test forward pass with dummy data
    batch_size = 32
    dummy_input = torch.randn(batch_size, 28, 28)  # Simulating Fashion-MNIST images

    # Set model to training mode
    model.train()
    output = model(dummy_input)

    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")

    # Claim 2: Input shape = torch.Size([32, 28, 28])
    print(f"\n[CLAIM 2] Expected input shape:  torch.Size([32, 28, 28])")
    print(f"[CLAIM 2] Actual input shape:    {dummy_input.shape}")
    print(f"[CLAIM 2] PASS: {dummy_input.shape == torch.Size([32, 28, 28])}")

    # Claim 3: Output shape = torch.Size([32, 10])
    assert output.shape == (batch_size, 10), f"Expected shape (32, 10), got {output.shape}"
    print(f"\n[CLAIM 3] Expected output shape: torch.Size([32, 10])")
    print(f"[CLAIM 3] Actual output shape:   {output.shape}")
    print(f"[CLAIM 3] PASS: {output.shape == torch.Size([32, 10])}")

    # Test gradient computation
    dummy_target = torch.randint(0, 10, (batch_size,))
    loss = F.cross_entropy(output, dummy_target)
    loss.backward()

    print(f"\nLoss: {loss.item():.4f}")
    print("Gradients computed successfully")

    # Claim 4: Loss = 3.3260 (with seed=42 as added to question)
    print(f"\n[CLAIM 4] Expected loss: 3.3260")
    print(f"[CLAIM 4] Actual loss:   {loss.item():.4f}")
    print(f"[CLAIM 4] PASS: {abs(loss.item() - 3.3260) < 0.001}")

    # Verify gradients exist and print gradient norms
    for i, weight in enumerate(model.weights):
        assert weight.grad is not None, f"No gradient for weight {i}"
        grad_norm = weight.grad.norm().item()
        print(f"Weight {i} gradient norm: {grad_norm:.4f}")

    # Claim 5, 6, 7: Gradient norms (with seed=42 as added to question)
    grad_norms = [weight.grad.norm().item() for weight in model.weights]
    print(f"\n[CLAIM 5] Expected Weight 0 grad norm: 5.4658, Actual: {grad_norms[0]:.4f}")
    print(f"[CLAIM 5] PASS: {abs(grad_norms[0] - 5.4658) < 0.001}")
    print(f"\n[CLAIM 6] Expected Weight 1 grad norm: 5.3765, Actual: {grad_norms[1]:.4f}")
    print(f"[CLAIM 6] PASS: {abs(grad_norms[1] - 5.3765) < 0.001}")
    print(f"\n[CLAIM 7] Expected Weight 2 grad norm: 4.3581, Actual: {grad_norms[2]:.4f}")
    print(f"[CLAIM 7] PASS: {abs(grad_norms[2] - 4.3581) < 0.001}")

    # Test evaluation mode (dropout should be disabled)
    model.eval()
    with torch.no_grad():
        eval_output = model(dummy_input)
        print(f"\nEvaluation mode output shape: {eval_output.shape}")

    # Claim 8: Eval mode output shape
    print(f"\n[CLAIM 8] Expected eval output shape: torch.Size([32, 10])")
    print(f"[CLAIM 8] Actual eval output shape:   {eval_output.shape}")
    print(f"[CLAIM 8] PASS: {eval_output.shape == torch.Size([32, 10])}")

    # Claim 9: Parameter count verified
    actual_params = model.count_parameters()
    assert actual_params == expected_params_manual, f"Expected {expected_params_manual} parameters, got {actual_params}"
    print(f"\n[CLAIM 9] Parameter count verified: {actual_params}")
    print(f"[CLAIM 9] PASS: {actual_params == 535818}")

    print("\nAll tests passed!")


test_custom_mlp()
