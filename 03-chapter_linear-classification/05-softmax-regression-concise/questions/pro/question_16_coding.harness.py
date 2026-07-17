# HARNESS for: question_16_coding.md (same folder)
# QUESTION-SHA256: 6967737e174f0eeeb4c63afd8034bfae32634b33ecf2a75bcea5279d79dc8148
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for question_16_coding.md (05-softmax-regression-concise / pro)
Framework Comparison and Performance Analysis

Testable claims (PyTorch only — TF not installed):
  1. LazyLinear initializes with 784 input features on first forward pass
  2. Weight matrix shape: [784, 1000], bias shape: [1000]
  3. Total parameters: 785,000
  4. FP32 memory: 785,000 × 4 = 3,140,000 bytes ≈ 3.14 MB
  5. Logits shape after forward: [64, 1000]
  6. Loss is a scalar
  7. SampledSoftmax: sampled_weights shape [batch, samples+1, input_size]
  8. SampledSoftmax: logits shape [batch, samples+1]
  9. SampledSoftmax: target_labels shape [batch], all zeros
  10. 784 × 1000 = 784,000 parameters (weight matrix stated in Part B)
  11. 784 × 50,000 = 39,200,000 parameters (large-class scenario)
  12. 39.2M × 4 bytes = 156,800,000 bytes ≈ 156.8 MB
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# ── PyTorch softmax model from question ──────────────────────────────────────

class PyTorchSoftmax(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.linear = nn.LazyLinear(num_classes)

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        logits = self.linear(x)
        return logits

    def train_step(self, x, y):
        logits = self.forward(x)
        loss = F.cross_entropy(logits, y)
        return loss


# ── Test scenario ─────────────────────────────────────────────────────────────

input_shape = (64, 28, 28)
num_classes = 1000

torch_model = PyTorchSoftmax(784, num_classes)
torch_x = torch.randn(*input_shape)
torch_y = torch.randint(0, num_classes, (64,))

# Forward pass to materialise LazyLinear
logits_check = torch_model(torch_x)

print("=== Claim 1: LazyLinear initialized on first forward pass ===")
print(f"  linear.weight shape: {torch_model.linear.weight.shape}")  # should be [1000, 784]

print("\n=== Claim 2: Weight matrix shape [1000, 784] (stored transposed), bias [1000] ===")
weight_shape = tuple(torch_model.linear.weight.shape)
bias_shape = tuple(torch_model.linear.bias.shape)
print(f"  weight: {weight_shape}  (PyTorch stores as [out, in] = [1000, 784])")
print(f"  bias:   {bias_shape}")

print("\n=== Claim 3: Total parameters = 785,000 ===")
total_params = sum(p.numel() for p in torch_model.parameters())
print(f"  total parameters: {total_params}")
print(f"  784×1000 + 1000 = {784*1000 + 1000}")
assert total_params == 785_000, f"Expected 785000, got {total_params}"

print("\n=== Claim 4: FP32 memory ≈ 3.14 MB ===")
bytes_fp32 = total_params * 4
mb = bytes_fp32 / 1_000_000
print(f"  {total_params} × 4 bytes = {bytes_fp32} bytes = {mb:.2f} MB")
# question says 3.14 MB; 785000*4 = 3,140,000 bytes = 3.14 MB
assert abs(mb - 3.14) < 0.01, f"Expected ~3.14 MB, got {mb:.4f} MB"

print("\n=== Claim 5: Logits shape [64, 1000] ===")
print(f"  logits_check.shape: {logits_check.shape}")
assert logits_check.shape == (64, 1000), f"Unexpected shape: {logits_check.shape}"

print("\n=== Claim 6: Loss is a scalar ===")
torch_loss = torch_model.train_step(torch_x, torch_y)
print(f"  loss.shape: {torch_loss.shape}  (should be torch.Size([]))")
print(f"  loss.ndim:  {torch_loss.ndim}   (should be 0)")
assert torch_loss.ndim == 0, "Loss is not a scalar"
print(f"  loss value: {torch_loss.item():.4f}")

# ── SampledSoftmax ────────────────────────────────────────────────────────────

class SampledSoftmax(nn.Module):
    def __init__(self, input_size, num_classes, num_samples=1000):
        super().__init__()
        self.num_classes = num_classes
        self.num_samples = num_samples
        self.weights = nn.Parameter(torch.randn(num_classes, input_size))
        self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, x, targets=None):
        if self.training and targets is not None:
            negative_samples = torch.randint(
                0, self.num_classes, (x.size(0), self.num_samples)
            )
            sampled_indices = torch.cat([targets.unsqueeze(1), negative_samples], dim=1)
            sampled_weights = self.weights[sampled_indices]  # [batch, samples+1, input_size]
            sampled_bias = self.bias[sampled_indices]         # [batch, samples+1]
            logits = torch.bmm(sampled_weights, x.unsqueeze(-1)).squeeze(-1) + sampled_bias
            target_labels = torch.zeros(x.size(0), dtype=torch.long)
            return F.cross_entropy(logits, target_labels)
        else:
            return F.linear(x, self.weights, self.bias)


input_size = 784
large_classes = 50_000
num_samples = 1000
batch_size = 64

ss_model = SampledSoftmax(input_size, large_classes, num_samples)
ss_model.train()

x_in = torch.randn(batch_size, input_size)
targets = torch.randint(0, large_classes, (batch_size,))

# Manually check intermediate shapes
negative_samples = torch.randint(0, large_classes, (batch_size, num_samples))
sampled_indices = torch.cat([targets.unsqueeze(1), negative_samples], dim=1)
sampled_weights = ss_model.weights[sampled_indices]
sampled_bias = ss_model.bias[sampled_indices]

print("\n=== Claim 7: sampled_weights shape [batch, samples+1, input_size] ===")
print(f"  sampled_weights.shape: {sampled_weights.shape}")
assert sampled_weights.shape == (batch_size, num_samples + 1, input_size), \
    f"Unexpected: {sampled_weights.shape}"

print("\n=== Claim 8: sampled_bias / logits shape [batch, samples+1] ===")
print(f"  sampled_bias.shape: {sampled_bias.shape}")
assert sampled_bias.shape == (batch_size, num_samples + 1), \
    f"Unexpected: {sampled_bias.shape}"

logits_ss = torch.bmm(sampled_weights, x_in.unsqueeze(-1)).squeeze(-1) + sampled_bias
print(f"  logits.shape: {logits_ss.shape}")
assert logits_ss.shape == (batch_size, num_samples + 1), \
    f"Unexpected: {logits_ss.shape}"

print("\n=== Claim 9: target_labels shape [batch], all zeros ===")
target_labels = torch.zeros(batch_size, dtype=torch.long)
print(f"  target_labels.shape: {target_labels.shape}")
print(f"  all zeros: {target_labels.sum().item() == 0}")
assert target_labels.sum().item() == 0

# Full forward (returns scalar loss)
ss_loss = ss_model(x_in, targets)
print(f"  SampledSoftmax loss (scalar): {ss_loss.item():.4f}")

# ── Large-class memory arithmetic ─────────────────────────────────────────────

print("\n=== Claim 10: 784 × 1000 = 784,000 (weight params, Part B) ===")
print(f"  784 × 1000 = {784 * 1000}")
assert 784 * 1000 == 784_000

print("\n=== Claim 11: 784 × 50,000 = 39,200,000 ===")
print(f"  784 × 50,000 = {784 * 50_000}")
assert 784 * 50_000 == 39_200_000

print("\n=== Claim 12: 39.2M × 4 bytes ≈ 156.8 MB ===")
large_bytes = 39_200_000 * 4
large_mb = large_bytes / 1_000_000
print(f"  {39_200_000} × 4 = {large_bytes} bytes = {large_mb:.1f} MB")
assert abs(large_mb - 156.8) < 0.1, f"Expected 156.8, got {large_mb}"

print("\n=== TensorFlow claims: SKIPPED (tensorflow not installed) ===")

print("\n=== ALL CHECKS PASSED ===")
