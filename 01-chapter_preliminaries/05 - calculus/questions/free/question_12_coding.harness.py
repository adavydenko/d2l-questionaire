# HARNESS for: question_12_coding.md (same folder)
# QUESTION-SHA256: fa9bc7857d44f89cbd34c1ac7b3d8d34936ab43ae132c74bf609f29955a43e57
# VERIFIED: 2026-07-17 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Testable claims (reworked question: diagnosing vanishing gradients in a
5-layer polynomial network):
1. Reference solution runs: DeepPolyNet(5), seed 0, x=[[0.5]], y=[[1.0]].
2. Gradient norms: layers.0.a vanishing (<1e-4); layers.4.a and out.weight
   much larger; late/early ratio >= 3 orders of magnitude.
3. Activation norms h_0..h_5 shrink monotonically toward zero.
4. Chain-rule explanation: each local derivative f'(h) ~ c = 0.1 for small h,
   so the product across the 4 intervening layers is ~0.1^4.
5. Fix with c=1.0: layers.0.a gradient becomes comparable to layers.4.a.
"""
import torch
import torch.nn as nn


class PolynomialLayer(nn.Module):
    def __init__(self, c_init=0.1):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(0.1))
        self.b = nn.Parameter(torch.tensor(0.1))
        self.c = nn.Parameter(torch.tensor(c_init))
        self.d = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return self.a * x**3 + self.b * x**2 + self.c * x + self.d


class DeepPolyNet(nn.Module):
    def __init__(self, n_layers=5, c_init=0.1):
        super().__init__()
        self.layers = nn.ModuleList([PolynomialLayer(c_init) for _ in range(n_layers)])
        self.out = nn.Linear(1, 1)

    def forward(self, x):
        activations = [x]
        h = x
        for layer in self.layers:
            h = layer(h)
            activations.append(h)
        return self.out(h), activations


def log_gradient_norms(model):
    return {name: (p.grad.norm().item() if p.grad is not None else None)
            for name, p in model.named_parameters()}


def single_training_step(net, x, y):
    net.zero_grad()
    output, activations = net(x)
    loss = nn.MSELoss()(output, y)
    loss.backward()
    return loss.item(), log_gradient_norms(net), [h.detach().norm().item() for h in activations]


print("=" * 60)
print("CLAIM 1+2: baseline run; d-gradients vanish in early layers")
torch.manual_seed(0)
net = DeepPolyNet(n_layers=5)
x = torch.tensor([[0.5]])
y = torch.tensor([[1.0]])
loss, grads, acts = single_training_step(net, x, y)
print(f"loss={loss:.4f}")
for k in ("layers.0.d", "layers.2.d", "layers.4.d", "out.bias"):
    print(f"  {k}: {grads[k]:.3e}")
d0, d2, d4 = grads["layers.0.d"], grads["layers.2.d"], grads["layers.4.d"]
assert 5e-7 < d0 < 1.5e-6, f"layers.0.d {d0:.2e} != claimed ~8.5e-7"
assert 4e-5 < d2 < 1e-4, f"layers.2.d {d2:.2e} != claimed ~7.0e-5"
assert 4e-3 < d4 < 1e-2, f"layers.4.d {d4:.2e} != claimed ~6.9e-3"
assert 5e3 < d4 / d0 < 2e4, f"late/early d ratio {d4/d0:.1e} not ~1e4 (0.1^-4)"
assert 0.8 < grads["out.bias"] < 1.1, f"out.bias {grads['out.bias']:.2e} != claimed ~0.93"

print()
print("CLAIM: a-gradients show the OPPOSITE pattern (h^3 factor collapses late layers)")
a0, a4 = grads["layers.0.a"], grads["layers.4.a"]
print(f"  layers.0.a: {a0:.3e}, layers.4.a: {a4:.3e}")
assert 5e-8 < a0 < 5e-7, f"layers.0.a {a0:.2e} != claimed ~1e-7"
assert a4 < 1e-12, f"layers.4.a {a4:.2e} not collapsed as claimed (~6e-15)"

print()
print("CLAIM 3: activation norms shrink ~10x per layer")
print("  h:", [f"{a:.4g}" for a in acts])
expected = [0.5, 0.0875, 0.0096, 0.00097, 9.7e-5, 9.7e-6]
for got, exp in zip(acts, expected):
    assert abs(got - exp) / exp < 0.15, f"activation {got:.4g} != claimed {exp:.4g}"

print()
print("CLAIM 4: local derivatives ~ c = 0.1; product across 4 layers ~ 0.1^4")
derivs = []
h = 0.5
for _ in range(4):
    h = 0.1 * h**3 + 0.1 * h**2 + 0.1 * h
    derivs.append(3 * 0.1 * h**2 + 2 * 0.1 * h + 0.1)
prod = 1.0
for d in derivs:
    prod *= d
print(f"  local derivatives: {[f'{d:.4f}' for d in derivs]}, product={prod:.2e}")
assert all(0.09 < d < 0.14 for d in derivs), "local derivatives not ~0.1"
assert 0.5e-4 < prod < 2.5e-4, f"chain product {prod:.2e} not ~1e-4"

print()
print("CLAIM 5: c=1.0 fix makes first-layer gradients comparable to last")
torch.manual_seed(0)
net_fixed = DeepPolyNet(n_layers=5, c_init=1.0)
_, grads_f, acts_f = single_training_step(net_fixed, x, y)
fd0, fd4 = grads_f["layers.0.d"], grads_f["layers.4.d"]
fa0, fa4 = grads_f["layers.0.a"], grads_f["layers.4.a"]
print(f"  fixed layers.0.d: {fd0:.3e}, layers.4.d: {fd4:.3e}, ratio {fd0/fd4:.2f}")
print(f"  fixed layers.0.a: {fa0:.3e}, layers.4.a: {fa4:.3e}")
assert 0.1 < fd0 / fd4 < 10, "fixed d-gradients not within one order of magnitude"
assert 0.1 < fa0 / fa4 < 10, "fixed a-gradients not within one order of magnitude"

print()
print("ALL CLAIMS PASS")
