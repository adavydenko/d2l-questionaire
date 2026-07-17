# HARNESS for: question_19_coding.md (same folder)
# QUESTION-SHA256: 83bce06421bba98d5deee70c04e4aa46b1e343664d1b56abd394f8d4bef816f0
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying question_19_coding.md (MLP Forward Pass).
Tests all claims in the answer key.
"""
import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import torch.nn.functional as F

# Set seed for reproducibility
torch.manual_seed(42)

# ===== Answer-key implementation =====

class SimpleMLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, activation='relu'):
        super(SimpleMLP, self).__init__()

        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.activation = activation

        # Validate inputs
        if not isinstance(hidden_sizes, list) or len(hidden_sizes) == 0:
            raise ValueError("hidden_sizes must be a non-empty list")
        if input_size <= 0 or output_size <= 0:
            raise ValueError("input_size and output_size must be positive")
        if activation not in ['relu', 'tanh', 'sigmoid']:
            raise ValueError(f"Unsupported activation: {activation}")

        self.layers = nn.ModuleList()

        prev_size = input_size
        for hidden_size in hidden_sizes:
            if hidden_size <= 0:
                raise ValueError("All hidden layer sizes must be positive")
            self.layers.append(nn.Linear(prev_size, hidden_size))
            prev_size = hidden_size

        self.layers.append(nn.Linear(prev_size, output_size))
        self.activation_fn = self.get_activation_function()

    def forward(self, x):
        if x.dim() != 2:
            raise ValueError(f"Expected 2D input, got {x.dim()}D")
        if x.size(1) != self.input_size:
            raise ValueError(f"Expected input size {self.input_size}, got {x.size(1)}")

        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            x = self.activation_fn(x)

        x = self.layers[-1](x)
        return x

    def get_activation_function(self):
        if self.activation == 'relu':
            return F.relu
        elif self.activation == 'tanh':
            return torch.tanh
        elif self.activation == 'sigmoid':
            return torch.sigmoid
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")

    def count_parameters(self):
        total_params = 0
        for param in self.parameters():
            total_params += param.numel()
        return total_params

    def get_parameter_breakdown(self):
        breakdown = {}
        total_params = 0

        for i, layer in enumerate(self.layers):
            layer_params = sum(p.numel() for p in layer.parameters())
            layer_name = f"Layer_{i+1}" if i < len(self.layers) - 1 else "Output_Layer"
            breakdown[layer_name] = {
                'weights': layer.weight.numel(),
                'biases': layer.bias.numel(),
                'total': layer_params
            }
            total_params += layer_params

        breakdown['Total'] = total_params
        return breakdown

    def check_gradient_flow(self, x, target):
        x.requires_grad_(True)
        output = self.forward(x)
        loss = F.mse_loss(output, target)
        loss.backward()

        grad_stats = {}
        for i, layer in enumerate(self.layers):
            layer_name = f"Layer_{i+1}" if i < len(self.layers) - 1 else "Output_Layer"

            if layer.weight.grad is not None:
                weight_grad = layer.weight.grad
                grad_stats[layer_name] = {
                    'weight_grad_norm': weight_grad.norm().item(),
                    'weight_grad_mean': weight_grad.mean().item(),
                    'weight_grad_std': weight_grad.std().item(),
                    'weight_grad_max': weight_grad.max().item(),
                    'weight_grad_min': weight_grad.min().item()
                }
            else:
                grad_stats[layer_name] = {'error': 'No gradients computed'}

        return grad_stats


# ===== Claim verification =====

print("=" * 60)
print("CLAIM 1: Basic forward pass output shape == (32, 5)")
print("=" * 60)

batch_size = 32
input_size = 10
hidden_sizes = [64, 32]
output_size = 5

model = SimpleMLP(input_size, hidden_sizes, output_size)
x = torch.randn(batch_size, input_size)
output = model(x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")
print(f"Expected output shape: ({batch_size}, {output_size})")
expected_shape = (batch_size, output_size)
shape_match = tuple(output.shape) == expected_shape
print(f"Shape match: {shape_match}")
assert shape_match, f"Shape mismatch: got {tuple(output.shape)}, expected {expected_shape}"
print("PASS")

print()
print("=" * 60)
print("CLAIM 2: count_parameters() returns correct total")
print("=" * 60)

# Manual calculation:
# Layer 1: 10->64: weights=640, biases=64 => 704
# Layer 2: 64->32: weights=2048, biases=32 => 2080
# Output: 32->5: weights=160, biases=5 => 165
# Total: 704 + 2080 + 165 = 2949
total_params = model.count_parameters()
expected_params = (10 * 64 + 64) + (64 * 32 + 32) + (32 * 5 + 5)
print(f"Computed total parameters: {total_params}")
print(f"Expected total parameters: {expected_params}")
assert total_params == expected_params, f"Param count mismatch: got {total_params}, expected {expected_params}"
print("PASS")

print()
print("=" * 60)
print("CLAIM 3: get_parameter_breakdown() is correct")
print("=" * 60)

breakdown = model.get_parameter_breakdown()
for layer_name, stats in breakdown.items():
    if layer_name != 'Total':
        print(f"{layer_name}: weights={stats['weights']}, biases={stats['biases']}, total={stats['total']}")
    else:
        print(f"Total: {stats}")

# Verify breakdown
assert breakdown['Layer_1']['weights'] == 10 * 64
assert breakdown['Layer_1']['biases'] == 64
assert breakdown['Layer_1']['total'] == 10 * 64 + 64
assert breakdown['Layer_2']['weights'] == 64 * 32
assert breakdown['Layer_2']['biases'] == 32
assert breakdown['Layer_2']['total'] == 64 * 32 + 32
assert breakdown['Output_Layer']['weights'] == 32 * 5
assert breakdown['Output_Layer']['biases'] == 5
assert breakdown['Output_Layer']['total'] == 32 * 5 + 5
assert breakdown['Total'] == expected_params
print("PASS")

print()
print("=" * 60)
print("CLAIM 4: Activation functions work for relu, tanh, sigmoid")
print("=" * 60)

activations = ['relu', 'tanh', 'sigmoid']
for act in activations:
    torch.manual_seed(42)
    model_act = SimpleMLP(input_size, hidden_sizes, output_size, activation=act)
    out = model_act(x)
    assert tuple(out.shape) == (batch_size, output_size), f"Shape wrong for {act}"
    print(f"Activation {act}: output range [{out.min():.3f}, {out.max():.3f}] - PASS")

print()
print("=" * 60)
print("CLAIM 5: Gradient flow - all layers have non-None gradients")
print("=" * 60)

model_grad = SimpleMLP(input_size, hidden_sizes, output_size, activation='relu')
x_grad = torch.randn(batch_size, input_size)
target = torch.randn(batch_size, output_size)
grad_stats = model_grad.check_gradient_flow(x_grad, target)

for layer_name, stats in grad_stats.items():
    if 'error' in stats:
        print(f"{layer_name}: ERROR - {stats['error']}")
        assert False, f"Gradient not computed for {layer_name}"
    else:
        print(f"{layer_name}: grad_norm={stats['weight_grad_norm']:.6f}, grad_mean={stats['weight_grad_mean']:.6f} - PASS")

# Verify all three layers have gradients
expected_layers = {'Layer_1', 'Layer_2', 'Output_Layer'}
assert set(grad_stats.keys()) == expected_layers, f"Missing gradient layers: {expected_layers - set(grad_stats.keys())}"
print("All layers have gradients - PASS")

print()
print("=" * 60)
print("CLAIM 6: Error handling - empty hidden_sizes raises ValueError")
print("=" * 60)

try:
    bad_model = SimpleMLP(input_size, [], output_size)
    print("FAIL - no error raised")
    assert False
except ValueError as e:
    print(f"Caught expected error: {e} - PASS")

print()
print("=" * 60)
print("CLAIM 7: Error handling - invalid activation raises ValueError")
print("=" * 60)

try:
    bad_model = SimpleMLP(input_size, hidden_sizes, output_size, activation='invalid')
    print("FAIL - no error raised")
    assert False
except ValueError as e:
    print(f"Caught expected error: {e} - PASS")

print()
print("=" * 60)
print("CLAIM 8: Error handling - wrong input size raises ValueError")
print("=" * 60)

model_err = SimpleMLP(input_size, hidden_sizes, output_size)
try:
    wrong_input = torch.randn(batch_size, input_size + 1)
    model_err(wrong_input)
    print("FAIL - no error raised")
    assert False
except ValueError as e:
    print(f"Caught expected error: {e} - PASS")

print()
print("=" * 60)
print("CLAIM 9: Single hidden layer - output shape (16, 3)")
print("=" * 60)

model1 = SimpleMLP(5, [10], 3)
x1 = torch.randn(16, 5)
out1 = model1(x1)
print(f"Single hidden layer output shape: {out1.shape}")
assert tuple(out1.shape) == (16, 3), f"Expected (16, 3), got {tuple(out1.shape)}"
print("PASS")

print()
print("=" * 60)
print("CLAIM 10: Many hidden layers - output shape (8, 2)")
print("=" * 60)

model2 = SimpleMLP(10, [64, 32, 16, 8], 2)
x2 = torch.randn(8, 10)
out2 = model2(x2)
print(f"Many hidden layers output shape: {out2.shape}")
assert tuple(out2.shape) == (8, 2), f"Expected (8, 2), got {tuple(out2.shape)}"
print("PASS")

print()
print("=" * 60)
print("CLAIM 11: Variable batch sizes produce correct output shapes")
print("=" * 60)

for bs in [1, 7, 128]:
    x_test = torch.randn(bs, 10)
    out_test = model2(x_test)
    expected = (bs, 2)
    assert tuple(out_test.shape) == expected, f"Batch {bs}: expected {expected}, got {tuple(out_test.shape)}"
    print(f"Batch size {bs}: output shape {out_test.shape} - PASS")

print()
print("=" * 60)
print("ALL CLAIMS VERIFIED SUCCESSFULLY")
print("=" * 60)
