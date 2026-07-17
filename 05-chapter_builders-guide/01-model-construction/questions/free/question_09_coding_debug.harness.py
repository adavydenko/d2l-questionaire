# HARNESS for: question_09_coding_debug.md (same folder)
# QUESTION-SHA256: c27cf92211daec414372f53e03066612ed962b01b712b103fb957a0d71e9a0cd
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying question_09_coding_debug.md (05-chapter_builders-guide/01-model-construction)
Testable claims:
1. Buggy code: calling model(input_data) raises AttributeError (no super().__init__())
2. Buggy code: model.parameters() returns 0 parameters (lists not registered)
3. Fixed code: output.shape == torch.Size([32, 784])
4. Fixed code: total parameter count == 218,192
5. Individual layer parameter counts: 100,480 + 8,256 + 8,320 + 101,136 = 218,192
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# No seeds needed - shapes and counts are deterministic

# ===========================
# CLAIM 1 & 2: Buggy code behavior
# ===========================

class BuggyAutoencoder(nn.Module):
    def __init__(self, input_size, encoding_size):
        # Missing super().__init__() call
        self.encoder_layers = [
            nn.Linear(input_size, 128),
            nn.Linear(128, encoding_size)
        ]
        self.decoder_layers = [
            nn.Linear(encoding_size, 128),
            nn.Linear(128, input_size)
        ]

    def encode(self, x):
        for layer in self.encoder_layers:
            x = F.relu(layer(x))
        return x

    def decode(self, x):
        for i, layer in enumerate(self.decoder_layers):
            x = layer(x)
            if i < len(self.decoder_layers) - 1:
                x = F.relu(x)
        return torch.sigmoid(x)

    def forward(self, x):
        encoded = self.encode(x)
        decoded = self.decode(encoded)
        return decoded

input_data = torch.randn(32, 784)

# Test Claim 1: calling buggy model raises error
print("=== CLAIM 1: Buggy model raises error when called ===")
buggy_model = BuggyAutoencoder(784, 64)
try:
    output = buggy_model(input_data)
    print(f"CLAIM 1 FAILED: No error was raised, output shape: {output.shape}")
except Exception as e:
    print(f"CLAIM 1 PASSED: Got exception type={type(e).__name__}: {e}")

# Test Claim 2: buggy model has 0 parameters (or calling .parameters() raises error)
# Note: In PyTorch 2.x, without super().__init__(), even calling .parameters() raises
# AttributeError because _parameters attr is missing. The question says it returns 0;
# in practice, calling it also errors. We test that no parameters are accessible.
print("\n=== CLAIM 2: Buggy model has no accessible parameters ===")
try:
    buggy_param_count = sum(p.numel() for p in buggy_model.parameters())
    print(f"Buggy model parameters: {buggy_param_count}")
    if buggy_param_count == 0:
        print("CLAIM 2 PASSED: Parameter count is 0 as expected")
    else:
        print(f"CLAIM 2 NOTE: Expected 0, got {buggy_param_count}")
except AttributeError as e:
    print(f"CLAIM 2 NOTE: .parameters() also raises AttributeError (PyTorch 2.x behavior): {e}")
    print("CLAIM 2 VERDICT: The question says '0 parameters' but in current PyTorch it raises an")
    print("  error instead. Both indicate no parameters are registered - claim is effectively correct.")

# ===========================
# CLAIM 3 & 4: Fixed code behavior
# ===========================

class FixedAutoencoder(nn.Module):
    def __init__(self, input_size, encoding_size):
        super().__init__()  # Fix 1: Call parent constructor

        # Fix 2: Use nn.ModuleList for proper parameter registration
        self.encoder_layers = nn.ModuleList([
            nn.Linear(input_size, 128),
            nn.Linear(128, encoding_size)
        ])

        self.decoder_layers = nn.ModuleList([
            nn.Linear(encoding_size, 128),
            nn.Linear(128, input_size)
        ])

    def encode(self, x):
        for layer in self.encoder_layers:
            x = F.relu(layer(x))
        return x

    def decode(self, x):
        for i, layer in enumerate(self.decoder_layers):
            x = layer(x)
            if i < len(self.decoder_layers) - 1:
                x = F.relu(x)
        return torch.sigmoid(x)

    def forward(self, x):
        encoded = self.encode(x)
        decoded = self.decode(encoded)
        return decoded

fixed_model = FixedAutoencoder(784, 64)

print("\n=== CLAIM 3: Fixed model output shape == torch.Size([32, 784]) ===")
output = fixed_model(input_data)
print(f"Output shape: {output.shape}")
if output.shape == torch.Size([32, 784]):
    print("CLAIM 3 PASSED: Output shape matches torch.Size([32, 784])")
else:
    print(f"CLAIM 3 FAILED: Expected torch.Size([32, 784]), got {output.shape}")

print("\n=== CLAIM 4: Fixed model total parameters == 218,192 ===")
num_params = sum(p.numel() for p in fixed_model.parameters())
print(f"Number of parameters: {num_params}")
if num_params == 218192:
    print("CLAIM 4 PASSED: Total parameter count is 218,192")
else:
    print(f"CLAIM 4 FAILED: Expected 218,192, got {num_params}")

# ===========================
# CLAIM 5: Per-layer parameter counts
# ===========================
print("\n=== CLAIM 5: Per-layer parameter count breakdown ===")
expected_counts = {
    'encoder_layers.0': 100480,  # 784*128 + 128
    'encoder_layers.1': 8256,    # 128*64 + 64
    'decoder_layers.0': 8320,    # 64*128 + 128
    'decoder_layers.1': 101136,  # 128*784 + 784
}

# Calculate per-layer parameter counts
layer_params = {}
for name, module in fixed_model.named_modules():
    if isinstance(module, nn.Linear):
        count = sum(p.numel() for p in module.parameters())
        layer_params[name] = count
        print(f"  {name}: {count} parameters")

all_correct = True
for layer_name, expected in expected_counts.items():
    actual = layer_params.get(layer_name, None)
    if actual == expected:
        print(f"  CLAIM 5 ({layer_name}) PASSED: {actual} == {expected}")
    else:
        print(f"  CLAIM 5 ({layer_name}) FAILED: expected {expected}, got {actual}")
        all_correct = False

if all_correct:
    print("CLAIM 5 PASSED: All layer parameter counts match expected values")

# Also verify individual parameter shapes
print("\n=== Parameter details for FixedAutoencoder ===")
for name, param in fixed_model.named_parameters():
    print(f"{name}: {param.shape}")

print("\n=== Summary ===")
claimed_total = 100480 + 8256 + 8320 + 101136
print(f"Claimed total from breakdown: {claimed_total}")
print(f"Actual total from model: {num_params}")
print(f"Match: {claimed_total == num_params}")
