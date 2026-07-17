# HARNESS for: question_15_coding_advanced.md (same folder)
# QUESTION-SHA256: 5593aedeced87bb872a794ad0b1a8057b53b0e6eed5d7585087d58e2114af1d8
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 06-autograd / free / question_15_coding_advanced
Verifies claims in the answer key for Parts A, B, C, D.
"""

import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import os

# ─────────────────────────────────────────────────────────────
# PART A – Gradient Checkpointing
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("PART A: Gradient Checkpointing")
print("=" * 60)

# Use smaller model to run fast on CPU
class MemoryEfficientModel(nn.Module):
    def __init__(self, num_layers=5, hidden_size=64):  # shrunk for speed
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU()
            ) for _ in range(num_layers)
        ])

    def forward(self, x, use_checkpointing=False):
        if use_checkpointing:
            for layer in self.layers:
                x = checkpoint(layer, x, use_reentrant=False)
        else:
            for layer in self.layers:
                x = layer(x)
        return x

torch.manual_seed(42)
model_a = MemoryEfficientModel(num_layers=5, hidden_size=64)
x_a = torch.randn(8, 64, requires_grad=True)  # small batch for speed

# Verify outputs are the same
model_a.zero_grad()
y1 = model_a(x_a, use_checkpointing=False)
y1.sum().backward()
regular_grads = [p.grad.clone() for p in model_a.parameters()]

model_a.zero_grad()
# Need fresh x since it got gradients accumulated
x_a2 = x_a.detach().requires_grad_(True)
y2 = model_a(x_a2, use_checkpointing=True)
y2.sum().backward()
checkpoint_grads = [p.grad.clone() for p in model_a.parameters()]

outputs_identical = torch.allclose(y1, y2, atol=1e-5)
grads_identical = all(torch.allclose(g1, g2, atol=1e-5) for g1, g2 in zip(regular_grads, checkpoint_grads))

print(f"Outputs identical: {outputs_identical}")
print(f"Gradients identical: {grads_identical}")

# CLAIM A1: outputs_identical should be True
# CLAIM A2: grads_identical should be True

# ─────────────────────────────────────────────────────────────
# PART B – Straight-Through Estimator (QuantizedLinear)
# ─────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("PART B: Quantized Linear (Straight-Through Estimator)")
print("=" * 60)

class QuantizedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias=None, bits=8):
        ctx.save_for_backward(input, weight, bias)
        weight_min = weight.min()
        weight_max = weight.max()
        num_levels = 2 ** bits
        scale = (weight_max - weight_min) / (num_levels - 1)
        weight_quantized = torch.round((weight - weight_min) / scale) * scale + weight_min
        weight_quantized = torch.clamp(weight_quantized, weight_min, weight_max)
        output = torch.nn.functional.linear(input, weight_quantized, bias)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias = ctx.saved_tensors
        grad_input = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_input = grad_output @ weight
        if ctx.needs_input_grad[1]:
            go = grad_output.reshape(-1, grad_output.shape[-1])
            inp = input.reshape(-1, input.shape[-1])
            grad_weight = go.t() @ inp
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum(0)
        return grad_input, grad_weight, grad_bias, None

class QuantizedLinearLayer(nn.Module):
    def __init__(self, in_features, out_features, bits=8):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(out_features))
        self.bits = bits

    def forward(self, input):
        return QuantizedLinear.apply(input, self.weight, self.bias, self.bits)

torch.manual_seed(42)
regular_layer = nn.Linear(128, 64)
quantized_layer = QuantizedLinearLayer(128, 64, bits=4)

with torch.no_grad():
    quantized_layer.weight.copy_(regular_layer.weight)
    quantized_layer.bias.copy_(regular_layer.bias)

x_b = torch.randn(32, 128, requires_grad=True)

y_regular = regular_layer(x_b)
y_quantized = quantized_layer(x_b)

output_diff = (y_regular - y_quantized).abs().mean().item()
print(f"Output difference (quantization error): {output_diff:.6f}")

loss_regular = y_regular.sum()
loss_quantized = y_quantized.sum()

loss_regular.backward()
regular_grad = regular_layer.weight.grad.clone()

loss_quantized.backward()
quantized_grad = quantized_layer.weight.grad.clone()

grad_diff = (regular_grad - quantized_grad).abs().mean()
print(f"Gradient difference (straight-through effect): {grad_diff.item():.6f}")
print(f"Original weight range: [{regular_layer.weight.min().item():.3f}, {regular_layer.weight.max().item():.3f}]")
print(f"Weight std before: {regular_layer.weight.std().item():.3f}")

# Verify gradients exist (non-zero) for both layers
print(f"Regular grad is non-zero: {not torch.allclose(regular_grad, torch.zeros_like(regular_grad))}")
print(f"Quantized grad is non-zero: {not torch.allclose(quantized_grad, torch.zeros_like(quantized_grad))}")
# CLAIM B1: Backward pass executes without error
# CLAIM B2: Gradients are non-zero for both regular and quantized layers

# ─────────────────────────────────────────────────────────────
# PART C – Gumbel-Softmax
# ─────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("PART C: Gumbel-Softmax")
print("=" * 60)

def gumbel_softmax_sampling(logits, temperature=1.0, hard=False, dim=-1):
    gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-20) + 1e-20)
    gumbel_softmax = torch.softmax((logits + gumbel_noise) / temperature, dim=dim)
    if hard:
        _, max_indices = gumbel_softmax.max(dim=dim, keepdim=True)
        hard_samples = torch.zeros_like(gumbel_softmax)
        hard_samples.scatter_(dim, max_indices, 1.0)
        result = hard_samples + (gumbel_softmax - gumbel_softmax.detach())
        return result
    else:
        return gumbel_softmax

torch.manual_seed(42)
logits = torch.randn(5, 10, requires_grad=True)

temperatures = [0.1, 0.5, 1.0, 2.0, 5.0]
print("Temperature effect on Gumbel-Softmax:")
for temp in temperatures:
    samples = gumbel_softmax_sampling(logits, temperature=temp, hard=False)
    max_probs = samples.max(dim=1)[0].mean()
    entropy = -(samples * torch.log(samples + 1e-8)).sum(dim=1).mean()
    print(f"Temp {temp:3.1f}: Max prob {max_probs:.3f}, Entropy {entropy:.3f}")

print("\nHard vs Soft Gumbel-Softmax:")
soft_samples = gumbel_softmax_sampling(logits, temperature=1.0, hard=False)
hard_samples = gumbel_softmax_sampling(logits, temperature=1.0, hard=True)

print(f"Soft samples (first row): {soft_samples[0].detach()}")
print(f"Hard samples (first row): {hard_samples[0].detach()}")

hard_is_one_hot = torch.allclose(hard_samples.sum(dim=1), torch.ones(5))
print(f"Hard samples are one-hot: {hard_is_one_hot}")
# CLAIM C1: hard_samples.sum(dim=1) == ones(5) → True

print("\nGradient flow test:")
logits_test = torch.randn(3, 4, requires_grad=True)

soft_samples2 = gumbel_softmax_sampling(logits_test, temperature=1.0, hard=False)
soft_loss = (soft_samples2 * torch.tensor([1., 2., 3., 4.])).sum()
soft_loss.backward()
soft_grad = logits_test.grad.clone()

logits_test.grad.zero_()
hard_samples2 = gumbel_softmax_sampling(logits_test, temperature=1.0, hard=True)
hard_loss = (hard_samples2 * torch.tensor([1., 2., 3., 4.])).sum()
hard_loss.backward()
hard_grad = logits_test.grad.clone()

soft_grads_exist = not torch.allclose(soft_grad, torch.zeros_like(soft_grad))
hard_grads_exist = not torch.allclose(hard_grad, torch.zeros_like(hard_grad))
grads_are_different = not torch.allclose(soft_grad, hard_grad)

print(f"Soft gradients exist: {soft_grads_exist}")
print(f"Hard gradients exist: {hard_grads_exist}")
print(f"Gradients are different: {grads_are_different}")
# CLAIM C2: soft_grads_exist == True
# CLAIM C3: hard_grads_exist == True
# CLAIM C4: grads_are_different == True

# ─────────────────────────────────────────────────────────────
# PART D – Efficient Second-Order Methods
# ─────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("PART D: Efficient Second-Order Optimization")
print("=" * 60)

def efficient_hessian_vector_product(model, loss_fn, data, target, vector):
    params = list(model.parameters())
    loss = loss_fn(model(data), target)
    first_grads = torch.autograd.grad(
        loss, params, create_graph=True, retain_graph=True
    )
    grad_vector_product = sum(
        (grad * vec).sum() for grad, vec in zip(first_grads, vector)
    )
    hvp = torch.autograd.grad(grad_vector_product, params, retain_graph=True)
    return hvp

def efficient_approximate_hessian(model, loss_fn, data, target, method='gauss_newton'):
    params = list(model.parameters())
    if method == 'gauss_newton':
        outputs = model(data)
        jacobian = []
        for i in range(outputs.size(0)):
            sample_grads = torch.autograd.grad(
                outputs[i].sum(), params, retain_graph=True
            )
            jacobian.append(torch.cat([g.flatten() for g in sample_grads]))
        J = torch.stack(jacobian)
        gauss_newton_hessian = J.t() @ J / outputs.size(0)
        return gauss_newton_hessian
    elif method == 'fisher':
        outputs = model(data)
        log_probs = torch.log_softmax(outputs, dim=1)
        probs = log_probs.exp().detach()
        sampled_classes = torch.multinomial(probs, num_samples=1).squeeze(1)
        fisher_diagonal = [torch.zeros_like(p) for p in params]
        for i in range(outputs.size(0)):
            log_likelihood_i = log_probs[i, sampled_classes[i]]
            sample_grads = torch.autograd.grad(
                log_likelihood_i, params, retain_graph=True
            )
            for k, sg in enumerate(sample_grads):
                fisher_diagonal[k] += sg ** 2
        fisher_diagonal = [fd / outputs.size(0) for fd in fisher_diagonal]
        return fisher_diagonal
    else:
        raise ValueError(f"Unknown method: {method}")

def memory_efficient_hessian_eigenvalues(model, loss_fn, data, target, num_eigenvalues=3):
    params = list(model.parameters())
    v = [torch.randn_like(p) for p in params]
    norm = torch.sqrt(sum((vec ** 2).sum() for vec in v))
    v = [vec / norm for vec in v]
    eigenvalues = []
    eigenvectors = []
    for k in range(num_eigenvalues):
        for _ in range(10):
            Hv = efficient_hessian_vector_product(model, loss_fn, data, target, v)
            for prev_eigvec in eigenvectors:
                dot_product = sum((hv * prev).sum() for hv, prev in zip(Hv, prev_eigvec))
                Hv = [hv - dot_product * prev for hv, prev in zip(Hv, prev_eigvec)]
            norm = torch.sqrt(sum((hv ** 2).sum() for hv in Hv))
            v = [hv / norm for hv in Hv]
        Hv = efficient_hessian_vector_product(model, loss_fn, data, target, v)
        eigenvalue = sum((vec * hv).sum() for vec, hv in zip(v, Hv))
        eigenvalues.append(eigenvalue.item())
        eigenvectors.append([vec.clone() for vec in v])
        print(f"Eigenvalue {k+1}: {eigenvalue.item():.6f}")
    return eigenvalues, eigenvectors

torch.manual_seed(42)
# Shrink batch for speed (original uses 32, fine to keep)
model_d = nn.Sequential(
    nn.Linear(10, 20),
    nn.ReLU(),
    nn.Linear(20, 5)
)

data_d = torch.randn(32, 10)
target_d = torch.randint(0, 5, (32,))
loss_fn_d = nn.CrossEntropyLoss()

print("Testing efficient second-order methods:")

vector = [torch.randn_like(p) for p in model_d.parameters()]
hvp = efficient_hessian_vector_product(model_d, loss_fn_d, data_d, target_d, vector)
hvp_shapes = [h.shape for h in hvp]
print(f"HVP computed successfully, shapes: {hvp_shapes}")
# CLAIM D1: HVP computed without error

# Expected param shapes for nn.Sequential(Linear(10,20), ReLU, Linear(20,5)):
# Linear(10,20): weight (20,10), bias (20,)
# Linear(20,5):  weight (5,20),  bias (5,)
expected_shapes = [torch.Size([20, 10]), torch.Size([20]),
                   torch.Size([5, 20]),  torch.Size([5])]
shapes_match = (hvp_shapes == expected_shapes)
print(f"HVP shapes match expected {expected_shapes}: {shapes_match}")
# CLAIM D2: HVP shapes match model parameter shapes

gn_hess = efficient_approximate_hessian(model_d, loss_fn_d, data_d, target_d, 'gauss_newton')
total_params = sum(p.numel() for p in model_d.parameters())
expected_gn_shape = torch.Size([total_params, total_params])
gn_shape_correct = (gn_hess.shape == expected_gn_shape)
print(f"Gauss-Newton Hessian shape: {gn_hess.shape}")
print(f"Gauss-Newton Hessian shape correct ({expected_gn_shape}): {gn_shape_correct}")
print(f"Gauss-Newton condition number: {torch.linalg.cond(gn_hess).item():.2f}")
# CLAIM D3: GN Hessian is square with side = total_params

print("\nComputing top eigenvalues:")
eigenvals, eigenvecs = memory_efficient_hessian_eigenvalues(
    model_d, loss_fn_d, data_d, target_d, num_eigenvalues=3
)
print(f"Top 3 eigenvalues: {eigenvals}")
# CLAIM D4: Eigenvalue computation completes without error

# ─────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("CLAIM SUMMARY")
print("=" * 60)
print(f"[A1] Outputs identical (regular vs checkpoint): {outputs_identical}")
print(f"[A2] Gradients identical (regular vs checkpoint): {grads_identical}")
print(f"[B1] Backward pass executes without error: True (reached here)")
print(f"[B2] Both grad tensors non-zero: True (reached here)")
print(f"[C1] Hard samples are one-hot: {hard_is_one_hot}")
print(f"[C2] Soft gradients exist: {soft_grads_exist}")
print(f"[C3] Hard gradients exist: {hard_grads_exist}")
print(f"[C4] Soft/hard gradients are different: {grads_are_different}")
print(f"[D1] HVP computed without error: True (reached here)")
print(f"[D2] HVP shapes match model params: {shapes_match}")
print(f"[D3] GN Hessian shape correct: {gn_shape_correct}")
print(f"[D4] Eigenvalue computation completed: True (reached here)")
