# HARNESS for: question_06_application.md (same folder)
# QUESTION-SHA256: 31aade06438868cb01a3fb7174e1804ae187d1f6a3703a971309c76d768e0cef
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 05-chapter_builders-guide/04-lazy-init/questions/free/question_06_application.md
Verifies testable claims about CNN feature map shapes and FC1 weight shapes
for 224x224 and 299x299 inputs.
"""

import torch
import torch.nn as nn

# No seeds needed - no random claims, only deterministic shape claims

class FlexibleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Convolutional layers - input channels will be inferred
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)  # Assumes RGB input
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        # Pooling layers
        self.pool = nn.MaxPool2d(2, 2)

        # Fully connected layers with lazy initialization
        self.fc1 = nn.LazyLinear(512)
        self.fc2 = nn.Linear(512, 10)

        self.relu = nn.ReLU()

    def forward(self, x):
        # Capture intermediate shapes
        x = self.pool(self.relu(self.conv1(x)))
        self._after_conv1_pool = x.shape
        x = self.pool(self.relu(self.conv2(x)))
        self._after_conv2_pool = x.shape

        # Flatten for fully connected layers
        x = torch.flatten(x, 1)  # Keep batch dimension
        self._after_flatten = x.shape

        # Fully connected layers
        x = self.relu(self.fc1(x))
        x = self.fc2(x)

        return x


# ===== Test 1: 224x224 images =====
print("=== Testing with 224x224 images ===")
model_224 = FlexibleCNN()
input_224 = torch.randn(1, 3, 224, 224)
output_224 = model_224(input_224)

print(f"Input shape: {input_224.shape}")
print(f"After conv1+pool shape: {model_224._after_conv1_pool}")
print(f"After conv2+pool shape: {model_224._after_conv2_pool}")
print(f"After flatten shape:    {model_224._after_flatten}")
print(f"FC1 weight shape: {model_224.fc1.weight.shape}")
print(f"Output shape: {output_224.shape}")

# Claims for 224x224:
claimed_after_conv1_pool_224 = (1, 32, 112, 112)
claimed_after_conv2_pool_224 = (1, 64, 56, 56)
claimed_flatten_size_224 = 200704  # 64 * 56 * 56
claimed_fc1_weight_224 = (512, 200704)

print()
print("--- Claim checks for 224x224 ---")
print(f"After conv1+pool: expected {claimed_after_conv1_pool_224}, got {model_224._after_conv1_pool} => {'PASS' if model_224._after_conv1_pool == claimed_after_conv1_pool_224 else 'FAIL'}")
print(f"After conv2+pool: expected {claimed_after_conv2_pool_224}, got {model_224._after_conv2_pool} => {'PASS' if model_224._after_conv2_pool == claimed_after_conv2_pool_224 else 'FAIL'}")
actual_flatten_224 = model_224._after_flatten[1]
print(f"Flatten size: expected {claimed_flatten_size_224}, got {actual_flatten_224} => {'PASS' if actual_flatten_224 == claimed_flatten_size_224 else 'FAIL'}")
actual_fc1_w_224 = tuple(model_224.fc1.weight.shape)
print(f"FC1 weight shape: expected {claimed_fc1_weight_224}, got {actual_fc1_w_224} => {'PASS' if actual_fc1_w_224 == claimed_fc1_weight_224 else 'FAIL'}")


# ===== Test 2: 299x299 images =====
print()
print("=== Testing with 299x299 images ===")
model_299 = FlexibleCNN()
input_299 = torch.randn(1, 3, 299, 299)
output_299 = model_299(input_299)

print(f"Input shape: {input_299.shape}")
print(f"After conv1+pool shape: {model_299._after_conv1_pool}")
print(f"After conv2+pool shape: {model_299._after_conv2_pool}")
print(f"After flatten shape:    {model_299._after_flatten}")
print(f"FC1 weight shape: {model_299.fc1.weight.shape}")
print(f"Output shape: {output_299.shape}")

# Claims for 299x299:
claimed_after_conv1_pool_299 = (1, 32, 149, 149)
claimed_after_conv2_pool_299 = (1, 64, 74, 74)
claimed_flatten_size_299 = 350464  # 64 * 74 * 74
claimed_fc1_weight_299 = (512, 350464)

print()
print("--- Claim checks for 299x299 ---")
print(f"After conv1+pool: expected {claimed_after_conv1_pool_299}, got {model_299._after_conv1_pool} => {'PASS' if model_299._after_conv1_pool == claimed_after_conv1_pool_299 else 'FAIL'}")
print(f"After conv2+pool: expected {claimed_after_conv2_pool_299}, got {model_299._after_conv2_pool} => {'PASS' if model_299._after_conv2_pool == claimed_after_conv2_pool_299 else 'FAIL'}")
actual_flatten_299 = model_299._after_flatten[1]
print(f"Flatten size: expected {claimed_flatten_size_299}, got {actual_flatten_299} => {'PASS' if actual_flatten_299 == claimed_flatten_size_299 else 'FAIL'}")
actual_fc1_w_299 = tuple(model_299.fc1.weight.shape)
print(f"FC1 weight shape: expected {claimed_fc1_weight_299}, got {actual_fc1_w_299} => {'PASS' if actual_fc1_w_299 == claimed_fc1_weight_299 else 'FAIL'}")

# Math verification
print()
print("=== Math verification ===")
print(f"64 * 56 * 56 = {64 * 56 * 56} (claimed 200704: {'PASS' if 64*56*56 == 200704 else 'FAIL'})")
print(f"64 * 74 * 74 = {64 * 74 * 74} (claimed 350464: {'PASS' if 64*74*74 == 350464 else 'FAIL'})")
