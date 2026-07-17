# HARNESS for: question_11_coding.md (same folder)
# QUESTION-SHA256: 88fa9ad620a0cda581387b2c72b124233217feb97e120d73d908078a8df355ba
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 04-chapter_multilayer-perceptrons/06-dropout/questions/free/question_11_coding.md
Tests the corrected dropout implementation and expected value property.
"""

import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn

# ---- Corrected implementation from answer key ----

def correct_dropout_layer(X, dropout_prob, training=True):
    """Correct dropout implementation"""
    if not training or dropout_prob == 0:
        return X
    if dropout_prob == 1:
        return torch.zeros_like(X)
    # Correct: keep neurons with probability (1 - dropout_prob)
    mask = (torch.rand(X.shape) > dropout_prob).float()
    # Correct: scale by 1/(1-dropout_prob) to maintain expected value
    return mask * X / (1.0 - dropout_prob)


class CorrectedDropoutMLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout_prob):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        self.dropout_prob = dropout_prob
        self.relu = nn.ReLU()

    def forward(self, x):
        h1 = self.relu(self.linear1(x))
        # Correct: use self.training to check model mode
        h1_dropped = correct_dropout_layer(h1, self.dropout_prob, self.training)
        output = self.linear2(h1_dropped)
        return output


# ---- Test function from answer key ----

def test_dropout_expected_value(num_trials=1000, tolerance=0.1):
    """Test that dropout maintains expected value"""
    torch.manual_seed(42)
    # Create test tensor
    X = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    dropout_prob = 0.3

    # Run multiple trials
    results = []
    for _ in range(num_trials):
        output = correct_dropout_layer(X, dropout_prob, training=True)
        results.append(output)

    # Calculate mean across trials
    mean_output = torch.stack(results).mean(dim=0)

    # Check if close to original (within tolerance)
    is_close = torch.allclose(mean_output, X, atol=tolerance)

    print(f"Original: {X}")
    print(f"Mean after dropout: {mean_output}")
    print(f"Expected value preserved: {is_close}")

    return is_close


# ---- Additional checks ----

print("=== Claim 1: Buggy model output shape ===")
# Buggy model — output shape should be (32, 10)
def buggy_dropout_layer(X, dropout_prob, training=True):
    if not training:
        return X
    mask = (torch.rand(X.shape) < dropout_prob).float()
    return mask * X

class BuggyDropoutMLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout_prob):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        self.dropout_prob = dropout_prob
        self.relu = nn.ReLU()

    def forward(self, x):
        h1 = self.relu(self.linear1(x))
        h1_dropped = buggy_dropout_layer(h1, self.dropout_prob, training=True)
        output = self.linear2(h1_dropped)
        return output

torch.manual_seed(42)
model = BuggyDropoutMLP(784, 256, 10, 0.3)
X_test = torch.randn(32, 784)
model.eval()
y = model(X_test)
print(f"Output shape: {y.shape}")
assert y.shape == torch.Size([32, 10]), f"Expected (32, 10), got {y.shape}"
print("Output shape claim: PASS")

print()
print("=== Claim 2: Expected value preservation test ===")
result = test_dropout_expected_value()
assert result == True, "Expected value not preserved!"
print("Expected value preservation claim: PASS")

print()
print("=== Claim 3: CorrectedDropoutMLP eval mode - no dropout ===")
torch.manual_seed(0)
corrected_model = CorrectedDropoutMLP(784, 256, 10, 0.3)
X2 = torch.randn(32, 784)
corrected_model.eval()
with torch.no_grad():
    y_eval1 = corrected_model(X2)
    y_eval2 = corrected_model(X2)
# In eval mode, outputs should be identical (no randomness)
assert torch.allclose(y_eval1, y_eval2), "Eval mode outputs differ - training mode not properly handled!"
print("Eval mode determinism: PASS")

print()
print("=== Claim 4: CorrectedDropoutMLP train mode - dropout active ===")
corrected_model.train()
results_train = []
for _ in range(10):
    out = corrected_model(X2)
    results_train.append(out)
# Training outputs should differ due to dropout randomness
all_same = all(torch.allclose(results_train[0], r) for r in results_train[1:])
print(f"Train mode outputs all same: {all_same} (expected False for dropout)")
assert not all_same, "Training mode outputs should differ due to dropout!"
print("Train mode stochasticity: PASS")

print()
print("All checks passed.")
