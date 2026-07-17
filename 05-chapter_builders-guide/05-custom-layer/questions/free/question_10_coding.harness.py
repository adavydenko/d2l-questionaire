# HARNESS for: question_10_coding.md (same folder)
# QUESTION-SHA256: 7d5c99049194f601601ced94861b326100bc83c41672d8f1dbd618859d97beb4
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness to verify claims in:
05-chapter_builders-guide/05-custom-layer/questions/free/question_10_coding.md
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# ============================================================
# PART A: Original code (with "bug") - verify it actually runs
# ============================================================
print("=" * 60)
print("PART A: Original AdaptiveLayer")
print("=" * 60)

class AdaptiveLayer(nn.Module):
    def __init__(self, num_features, dropout_rate=0.5):
        super().__init__()
        self.num_features = num_features
        self.dropout_rate = dropout_rate
        self.batch_norm = nn.BatchNorm1d(num_features)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        if self.training == True:
            return self.dropout(x)
        else:
            return self.batch_norm(x)

# Test the layer
layer = AdaptiveLayer(128)
layer.train()  # Set to training mode

torch.manual_seed(42)
input_tensor = torch.randn(32, 128)
output = layer(input_tensor)
print(f"Training output shape: {output.shape}")
print(f"  CLAIM: shape == torch.Size([32, 128]) -> {output.shape == torch.Size([32, 128])}")

# Switch to evaluation mode
layer.eval()
output = layer(input_tensor)
print(f"Evaluation output shape: {output.shape}")
print(f"  CLAIM: shape == torch.Size([32, 128]) -> {output.shape == torch.Size([32, 128])}")

print()
print("  CLAIM: Original code runs without crashing -> VERIFIED (ran successfully)")
print()

# ============================================================
# PART B: EnhancedAdaptiveLayer
# ============================================================
print("=" * 60)
print("PART B: EnhancedAdaptiveLayer")
print("=" * 60)

class EnhancedAdaptiveLayer(nn.Module):
    def __init__(self, num_features, dropout_rate=0.5):
        super().__init__()
        self.num_features = num_features
        self.dropout_rate = dropout_rate

        # Learnable parameters
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

        # Normalization and dropout layers
        self.batch_norm_1d = nn.BatchNorm1d(num_features)
        self.batch_norm_2d = nn.BatchNorm2d(num_features)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        # Apply learnable parameters first
        if x.dim() == 2:  # (batch_size, features)
            x = x * self.weight + self.bias
            if self.training:
                x = self.dropout(x)
            else:
                x = self.batch_norm_1d(x)
        elif x.dim() == 4:  # (batch_size, channels, height, width)
            weight = self.weight.view(1, -1, 1, 1)
            bias = self.bias.view(1, -1, 1, 1)
            x = x * weight + bias
            if self.training:
                x = self.dropout(x)
            else:
                x = self.batch_norm_2d(x)
        else:
            raise ValueError(f"Input must be 2D or 4D tensor, got {x.dim()}D")

        return x

    def get_mode_status(self):
        """Returns current mode and configuration"""
        return {
            'mode': 'training' if self.training else 'evaluation',
            'dropout_rate': self.dropout_rate,
            'num_features': self.num_features,
            'learnable_params': {
                'weight_shape': self.weight.shape,
                'bias_shape': self.bias.shape
            }
        }

def test_enhanced_layer():
    layer = EnhancedAdaptiveLayer(64, dropout_rate=0.3)

    # Test 1D input (batch_size, features)
    print("=== Testing 1D input ===")
    torch.manual_seed(42)
    input_1d = torch.randn(16, 64)

    layer.train()
    output_train = layer(input_1d)
    print(f"Training mode - Input: {input_1d.shape}, Output: {output_train.shape}")
    print(f"  CLAIM: output shape == torch.Size([16, 64]) -> {output_train.shape == torch.Size([16, 64])}")
    mode_status = layer.get_mode_status()
    print(f"Mode status: {mode_status}")
    print(f"  CLAIM: mode == 'training' -> {mode_status['mode'] == 'training'}")

    layer.eval()
    output_eval = layer(input_1d)
    print(f"Eval mode - Input: {input_1d.shape}, Output: {output_eval.shape}")
    print(f"  CLAIM: output shape == torch.Size([16, 64]) -> {output_eval.shape == torch.Size([16, 64])}")
    mode_status_eval = layer.get_mode_status()
    print(f"Mode status: {mode_status_eval}")
    print(f"  CLAIM: mode == 'evaluation' -> {mode_status_eval['mode'] == 'evaluation'}")

    # Test 2D input (batch_size, channels, height, width)
    print("\n=== Testing 2D input ===")
    torch.manual_seed(0)
    input_2d = torch.randn(8, 64, 32, 32)

    layer.train()
    output_train_2d = layer(input_2d)
    print(f"Training mode - Input: {input_2d.shape}, Output: {output_train_2d.shape}")
    print(f"  CLAIM: output shape == torch.Size([8, 64, 32, 32]) -> {output_train_2d.shape == torch.Size([8, 64, 32, 32])}")

    layer.eval()
    output_eval_2d = layer(input_2d)
    print(f"Eval mode - Input: {input_2d.shape}, Output: {output_eval_2d.shape}")
    print(f"  CLAIM: output shape == torch.Size([8, 64, 32, 32]) -> {output_eval_2d.shape == torch.Size([8, 64, 32, 32])}")

    # Test learnable parameters (initialized: weight=ones, bias=zeros)
    print(f"\n=== Learnable Parameters ===")
    weight_mean = layer.weight.mean().item()
    weight_std = layer.weight.std().item()
    bias_mean = layer.bias.mean().item()
    bias_std = layer.bias.std().item()
    print(f"Weight stats - Mean: {weight_mean:.4f}, Std: {weight_std:.4f}")
    print(f"Bias stats - Mean: {bias_mean:.4f}, Std: {bias_std:.4f}")
    print(f"  CLAIM: weight mean == 1.0000 -> {abs(weight_mean - 1.0) < 1e-4}")
    print(f"  CLAIM: weight std == 0.0000 -> {abs(weight_std - 0.0) < 1e-4}")
    print(f"  CLAIM: bias mean == 0.0000 -> {abs(bias_mean - 0.0) < 1e-4}")
    print(f"  CLAIM: bias std == 0.0000 -> {abs(bias_std - 0.0) < 1e-4}")

test_enhanced_layer()

print()
print("=" * 60)
print("HARNESS COMPLETE")
print("=" * 60)
