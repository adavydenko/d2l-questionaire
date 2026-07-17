# HARNESS for: question_11_application.md (same folder)
# QUESTION-SHA256: 3f5f7d8349e6a3fc753b32070cbc1ca743dfa5377d88db569ff69275b57918ca
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 03-chapter_linear-classification/05-softmax-regression-concise/questions/pro/question_11_application.md
Tests all numerical claims about parameter counts and dimension flows for the 3 scenarios.
"""
import torch
import torch.nn as nn

# ---------------------------------------------------------------
# Verify CIFAR-10 dimensions
# ---------------------------------------------------------------
print("=" * 60)
print("SCENARIO A: CIFAR-10 (32x32x3, 10 classes)")
print("=" * 60)

# Claim: 32 * 32 * 3 = 3072 features
cifar_features = 32 * 32 * 3
print(f"Flattened features (32x32x3): {cifar_features}")
assert cifar_features == 3072, f"Expected 3072, got {cifar_features}"
print("Claim 'Flatten (32,32,3) -> 3072-dimensional vector': PASS")

# Claim: 3072 * 10 = 30720 weight parameters
cifar_weight_params = cifar_features * 10
print(f"Weight parameters (3072 * 10): {cifar_weight_params}")
assert cifar_weight_params == 30720, f"Expected 30720, got {cifar_weight_params}"
print("Claim '3072 features x 10 classes = 30,720 parameters': PASS")

# Verify with actual PyTorch model
net_cifar = nn.Sequential(
    nn.Flatten(),
    nn.LazyLinear(10)
)
# Forward pass to trigger lazy init
dummy_cifar = torch.zeros(1, 32, 32, 3)  # batch of 1 CIFAR image
out_cifar = net_cifar(dummy_cifar)
print(f"Output shape (should be [1, 10]): {list(out_cifar.shape)}")
assert list(out_cifar.shape) == [1, 10], f"Expected [1, 10], got {list(out_cifar.shape)}"

# Count actual parameters
total_params_cifar = sum(p.numel() for p in net_cifar.parameters())
weight_params_cifar = net_cifar[1].weight.numel()
bias_params_cifar = net_cifar[1].bias.numel()
print(f"Actual weight params: {weight_params_cifar}, bias params: {bias_params_cifar}, total: {total_params_cifar}")
assert weight_params_cifar == 30720, f"Expected 30720, got {weight_params_cifar}"
print("PyTorch LazyLinear CIFAR-10 model: PASS")

# ---------------------------------------------------------------
# Verify MNIST dimensions
# ---------------------------------------------------------------
print()
print("=" * 60)
print("SCENARIO B: MNIST (28x28, 10 classes)")
print("=" * 60)

# Claim: 28 * 28 = 784 features
mnist_features = 28 * 28
print(f"Flattened features (28x28): {mnist_features}")
assert mnist_features == 784, f"Expected 784, got {mnist_features}"
print("Claim 'Flatten (28,28) -> 784-dimensional vector': PASS")

# Claim: 784 * 10 = 7840 weight parameters
mnist_weight_params = mnist_features * 10
print(f"Weight parameters (784 * 10): {mnist_weight_params}")
assert mnist_weight_params == 7840, f"Expected 7840, got {mnist_weight_params}"
print("Claim '784 x 10 = 7,840 parameters': PASS")

# Verify with actual PyTorch model
net_mnist = nn.Sequential(
    nn.Flatten(),
    nn.LazyLinear(10)
)
dummy_mnist = torch.zeros(1, 28, 28)  # batch of 1 MNIST image (grayscale)
out_mnist = net_mnist(dummy_mnist)
print(f"Output shape (should be [1, 10]): {list(out_mnist.shape)}")
assert list(out_mnist.shape) == [1, 10], f"Expected [1, 10], got {list(out_mnist.shape)}"

weight_params_mnist = net_mnist[1].weight.numel()
bias_params_mnist = net_mnist[1].bias.numel()
total_params_mnist = sum(p.numel() for p in net_mnist.parameters())
print(f"Actual weight params: {weight_params_mnist}, bias params: {bias_params_mnist}, total: {total_params_mnist}")
assert weight_params_mnist == 7840, f"Expected 7840, got {weight_params_mnist}"
print("PyTorch LazyLinear MNIST model: PASS")

# ---------------------------------------------------------------
# Verify Text Classification dimensions
# ---------------------------------------------------------------
print()
print("=" * 60)
print("SCENARIO C: Text Classification (1000-D, 5 classes)")
print("=" * 60)

# Claim: 1000 * 5 = 5000 weight parameters
text_weight_params = 1000 * 5
print(f"Weight parameters (1000 * 5): {text_weight_params}")
assert text_weight_params == 5000, f"Expected 5000, got {text_weight_params}"
print("Claim '1000 x 5 = 5,000 parameters': PASS")

# Verify with actual PyTorch model (no Flatten needed)
net_text = nn.Sequential(
    nn.LazyLinear(5)
)
dummy_text = torch.zeros(1, 1000)  # batch of 1 text vector
out_text = net_text(dummy_text)
print(f"Output shape (should be [1, 5]): {list(out_text.shape)}")
assert list(out_text.shape) == [1, 5], f"Expected [1, 5], got {list(out_text.shape)}"

weight_params_text = net_text[0].weight.numel()
bias_params_text = net_text[0].bias.numel()
total_params_text = sum(p.numel() for p in net_text.parameters())
print(f"Actual weight params: {weight_params_text}, bias params: {bias_params_text}, total: {total_params_text}")
assert weight_params_text == 5000, f"Expected 5000, got {weight_params_text}"
print("PyTorch LazyLinear text model: PASS")

# ---------------------------------------------------------------
# Parameter count ordering check
# ---------------------------------------------------------------
print()
print("=" * 60)
print("SCALABILITY: Parameter Count Ordering")
print("=" * 60)
print(f"CIFAR-10 weight params: {weight_params_cifar} (largest)")
print(f"MNIST weight params:    {weight_params_mnist} (medium)")
print(f"Text weight params:     {weight_params_text} (smallest)")
assert weight_params_cifar > weight_params_mnist > weight_params_text, \
    "Ordering should be CIFAR > MNIST > Text"
print("Ordering CIFAR > MNIST > Text: PASS")

# ---------------------------------------------------------------
# Summary
# ---------------------------------------------------------------
print()
print("=" * 60)
print("ALL CLAIMS VERIFIED SUCCESSFULLY")
print("=" * 60)
print(f"CIFAR-10: {cifar_features} features, {cifar_weight_params} weight params")
print(f"MNIST:    {mnist_features} features, {mnist_weight_params} weight params")
print(f"Text:     1000 features, {text_weight_params} weight params")
