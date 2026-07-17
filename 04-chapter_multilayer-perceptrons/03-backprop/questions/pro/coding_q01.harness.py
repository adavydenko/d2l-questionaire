# HARNESS for: coding_q01.md (same folder)
# QUESTION-SHA256: 9267451aa42b112a8a320db0e4abaa18cb9dcaf2f41ca6a0ec2fe0c8e29d10bc
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 04-chapter_multilayer-perceptrons/03-backprop/questions/pro/coding_q01.md
Verifies claims in the answer key about the fixed forward propagation implementation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# -----------------------------------------------------------------------
# CLAIM 1: The original buggy code errors (to verify error descriptions)
# -----------------------------------------------------------------------

print("=== Checking original buggy code ===")

# Error 1: Incorrect weight initialization dimensions
# Error 5: Incorrect input tensor shape [784, 32] instead of [32, 784]
class BuggyNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(BuggyNetwork, self).__init__()
        self.fc1 = nn.Linear(hidden_size, input_size)   # Bug: swapped dims
        self.fc2 = nn.Linear(output_size, hidden_size)  # Bug: swapped dims

    def forward(self, x):
        h1 = self.fc1(x)                  # Bug: no activation
        output = self.fc2(h1) + x         # Bug: adds x (dimension mismatch when shapes differ)
        return F.softmax(output)           # Bug: softmax without dim

# Test that the buggy code raises an error with wrong input shape
torch.manual_seed(42)
buggy_model = BuggyNetwork(784, 128, 10)
test_input_bad = torch.randn(784, 32)  # Bug: shape (784, 32) instead of (32, 784)

try:
    out = buggy_model(test_input_bad)
    print(f"Buggy code ran without error, output shape: {out.shape}")
except Exception as e:
    print(f"Buggy code raised error (as expected): {type(e).__name__}: {e}")

# -----------------------------------------------------------------------
# CLAIM 2: Error 3 - adding x (shape [32, 784]) to fc2(h1) (shape [32, 10]) causes error
# -----------------------------------------------------------------------

print("\n=== Checking Error 3: dimension mismatch when adding x to fc2(h1) ===")
# Simulate a partially-fixed network where dimensions are correct but Error 3 remains
class PartiallyFixedNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(PartiallyFixedNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)   # Fixed dims
        self.fc2 = nn.Linear(hidden_size, output_size)  # Fixed dims

    def forward(self, x):
        h1 = F.relu(self.fc1(x))          # Fixed: with relu
        output = self.fc2(h1) + x         # Still buggy: adds x
        return output

torch.manual_seed(42)
partial_model = PartiallyFixedNetwork(784, 128, 10)
test_input_correct = torch.randn(32, 784)  # Correct shape
try:
    out = partial_model(test_input_correct)
    print(f"Error 3 check: code ran without error, output shape: {out.shape}")
except Exception as e:
    print(f"Error 3 confirmed: dimension mismatch raised: {type(e).__name__}: {e}")

# -----------------------------------------------------------------------
# CLAIM 3: Fixed code produces output.shape == [32, 10]
# -----------------------------------------------------------------------

print("\n=== Fixed code verification ===")

class SimpleNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNetwork, self).__init__()
        # Fix 1: Correct weight dimensions (input_size -> hidden_size)
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Fix 2: Add ReLU activation after first layer
        h1 = F.relu(self.fc1(x))
        # Fix 3: Remove incorrect addition with input (dimension mismatch)
        output = self.fc2(h1)
        # Fix 4: Return raw logits; apply softmax during inference only
        return output

torch.manual_seed(42)
model = SimpleNetwork(784, 128, 10)
# Fix 5: Correct batch dimension (batch_size, input_size)
test_input = torch.randn(32, 784)
output = model(test_input)
print(f"Output shape: {output.shape}")  # Should be [32, 10]
print(f"CLAIM - output shape == [32, 10]: {list(output.shape) == [32, 10]}")

# -----------------------------------------------------------------------
# Additional checks: verify layer parameter shapes
# -----------------------------------------------------------------------

print("\n=== Parameter shape checks ===")
fc1_weight_shape = list(model.fc1.weight.shape)
fc2_weight_shape = list(model.fc2.weight.shape)
print(f"fc1 weight shape: {fc1_weight_shape}  (expected [128, 784]): {fc1_weight_shape == [128, 784]}")
print(f"fc2 weight shape: {fc2_weight_shape}  (expected [10, 128]): {fc2_weight_shape == [10, 128]}")

# -----------------------------------------------------------------------
# CLAIM 4: Output is raw logits (not softmax), so values can be negative
# -----------------------------------------------------------------------

print("\n=== Raw logits check (not softmax) ===")
has_negative = (output < 0).any().item()
print(f"Output contains negative values (confirming raw logits, not softmax): {has_negative}")
