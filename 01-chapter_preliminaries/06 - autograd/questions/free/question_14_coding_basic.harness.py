# HARNESS for: question_14_coding_basic.md (same folder)
# QUESTION-SHA256: 318d0b286de12cdc44eee924a47589e87d7251b25f4de59af9729530072aa7af
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 06 - autograd / free / question_14_coding_basic.md
Tests all executable claims in Part A-D and the complete test.
"""

import torch
import numpy as np

# ─────────────────────────────────────────────────────────────────
# Part A – SimpleAutograd implementation (from answer key)
# ─────────────────────────────────────────────────────────────────

class SimpleAutograd:
    def __init__(self, data, requires_grad=False):
        self.data = data if isinstance(data, (int, float)) else float(data)
        self.grad = None
        self.requires_grad = requires_grad
        self._backward_fn = None
        self._children = []

    def __add__(self, other):
        other_val = other.data if isinstance(other, SimpleAutograd) else other
        result = SimpleAutograd(self.data + other_val,
                                requires_grad=self.requires_grad or
                                (isinstance(other, SimpleAutograd) and other.requires_grad))
        if result.requires_grad:
            result._children = [self]
            if isinstance(other, SimpleAutograd):
                result._children.append(other)

            def backward_fn(grad):
                if self.requires_grad:
                    if self.grad is None:
                        self.grad = 0.0
                    self.grad += grad
                if isinstance(other, SimpleAutograd) and other.requires_grad:
                    if other.grad is None:
                        other.grad = 0.0
                    other.grad += grad

            result._backward_fn = backward_fn
        return result

    def __mul__(self, other):
        other_val = other.data if isinstance(other, SimpleAutograd) else other
        result = SimpleAutograd(self.data * other_val,
                                requires_grad=self.requires_grad or
                                (isinstance(other, SimpleAutograd) and other.requires_grad))
        if result.requires_grad:
            result._children = [self]
            if isinstance(other, SimpleAutograd):
                result._children.append(other)

            def backward_fn(grad):
                if self.requires_grad:
                    if self.grad is None:
                        self.grad = 0.0
                    self.grad += grad * other_val
                if isinstance(other, SimpleAutograd) and other.requires_grad:
                    if other.grad is None:
                        other.grad = 0.0
                    other.grad += grad * self.data

            result._backward_fn = backward_fn
        return result

    def backward(self, gradient=None):
        if gradient is None:
            gradient = 1.0
        if self._backward_fn is not None:
            self._backward_fn(gradient)
        # Recursively call backward on children, passing the accumulated gradient
        for child in self._children:
            if child.requires_grad and child.grad is not None:
                child.backward(child.grad)

    def zero_grad(self):
        self.grad = None
        for child in self._children:
            child.zero_grad()

    def __repr__(self):
        return f"SimpleAutograd(data={self.data}, grad={self.grad}, requires_grad={self.requires_grad})"


# ─────────────────────────────────────────────────────────────────
# Part B – y = (x+2)*(x+3) at x=1 → y=12, dy/dx=7
# ─────────────────────────────────────────────────────────────────
print("=== Part B ===")

x = SimpleAutograd(1.0, requires_grad=True)
y = (x + 2) * (x + 3)
y.backward()
print(f"CLAIM: Our implementation: y = {y.data}, dy/dx = {x.grad}")
assert y.data == 12.0, f"Expected y=12.0, got {y.data}"
assert x.grad == 7.0, f"Expected dy/dx=7.0, got {x.grad}"
print(f"  CHECK: y==12.0 -> {'PASS' if y.data == 12.0 else 'FAIL'}")
print(f"  CHECK: dy/dx==7.0 -> {'PASS' if x.grad == 7.0 else 'FAIL'}")

# PyTorch comparison
x_torch = torch.tensor(1.0, requires_grad=True)
y_torch = (x_torch + 2) * (x_torch + 3)
y_torch.backward()
print(f"CLAIM: PyTorch result: y = {y_torch.item()}, dy/dx = {x_torch.grad.item()}")
assert y_torch.item() == 12.0, f"Expected y_torch=12.0, got {y_torch.item()}"
assert x_torch.grad.item() == 7.0, f"Expected dy/dx_torch=7.0, got {x_torch.grad.item()}"
print(f"  CHECK: y_torch==12.0 -> {'PASS' if y_torch.item() == 12.0 else 'FAIL'}")
print(f"  CHECK: dy/dx_torch==7.0 -> {'PASS' if x_torch.grad.item() == 7.0 else 'FAIL'}")

print("Manual calculation: dy/dx = 2*1 + 5 = 7")


# ─────────────────────────────────────────────────────────────────
# Part C – Bug analysis: gradient accumulation
# ─────────────────────────────────────────────────────────────────
print("\n=== Part C – Bug Analysis ===")

x = torch.tensor(2.0, requires_grad=True)
y = x * x * x
y.backward()
print(f"CLAIM: First backward: {x.grad}")  # 12.0
assert x.grad.item() == 12.0, f"Expected 12.0, got {x.grad.item()}"
print(f"  CHECK: first_backward==12.0 -> {'PASS' if x.grad.item() == 12.0 else 'FAIL'}")

expected_grads = [24.0, 36.0, 48.0]
for i in range(3):
    z = x * x * x
    z.backward()
    print(f"CLAIM: Iteration {i}: gradient = {x.grad}")
    assert x.grad.item() == expected_grads[i], f"Expected {expected_grads[i]}, got {x.grad.item()}"
    print(f"  CHECK: iter{i}=={expected_grads[i]} -> {'PASS' if x.grad.item() == expected_grads[i] else 'FAIL'}")

print("\n=== Part C – Fixed Version ===")

x = torch.tensor(2.0, requires_grad=True)
y = x * x * x
y.backward()
print(f"CLAIM: Initial gradient: {x.grad}")  # 12.0
assert x.grad.item() == 12.0, f"Expected 12.0, got {x.grad.item()}"
print(f"  CHECK: initial==12.0 -> {'PASS' if x.grad.item() == 12.0 else 'FAIL'}")

for i in range(3):
    x.grad.zero_()
    z = x * x * x
    z.backward()
    print(f"CLAIM: Iteration {i}: gradient = {x.grad}")  # Always 12.0
    assert x.grad.item() == 12.0, f"Expected 12.0 at iter {i}, got {x.grad.item()}"
    print(f"  CHECK: iter{i}==12.0 -> {'PASS' if x.grad.item() == 12.0 else 'FAIL'}")


# ─────────────────────────────────────────────────────────────────
# Part D – Vector backward raises RuntimeError
# ─────────────────────────────────────────────────────────────────
print("\n=== Part D – Error Behavior ===")

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x * x  # [1, 4, 9]
error_raised = False
try:
    y.backward()
except RuntimeError as e:
    error_raised = True
    print(f"CLAIM: RuntimeError raised: {e}")
print(f"  CHECK: RuntimeError raised -> {'PASS' if error_raised else 'FAIL'}")

print("\n=== Part D – Solution 1: sum() then backward ===")
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x * x
y_sum = y.sum()
y_sum.backward()
print(f"CLAIM: Solution 1 - Sum first: x.grad = {x.grad}")  # [2, 4, 6]
expected = torch.tensor([2.0, 4.0, 6.0])
assert torch.allclose(x.grad, expected), f"Expected [2,4,6], got {x.grad}"
print(f"  CHECK: x.grad==[2,4,6] -> {'PASS' if torch.allclose(x.grad, expected) else 'FAIL'}")

print("\n=== Part D – Solution 2: gradient argument ===")
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x * x
x.grad = None  # reset
gradient_weights = torch.ones_like(y)
y.backward(gradient=gradient_weights)
print(f"CLAIM: Solution 2 - Gradient argument: x.grad = {x.grad}")  # [2, 4, 6]
assert torch.allclose(x.grad, expected), f"Expected [2,4,6], got {x.grad}"
print(f"  CHECK: x.grad==[2,4,6] -> {'PASS' if torch.allclose(x.grad, expected) else 'FAIL'}")


# ─────────────────────────────────────────────────────────────────
# Complete test – Test 1
# ─────────────────────────────────────────────────────────────────
print("\n=== Complete Test – Test 1 ===")

x = SimpleAutograd(2.0, requires_grad=True)
y = x * x + x * 3  # y = x² + 3x = 4+6=10, dy/dx = 2x+3 = 7
y.backward()
print(f"CLAIM: y = {y.data}, dy/dx = {x.grad}")
assert y.data == 10.0, f"Expected y=10.0, got {y.data}"
assert x.grad == 7.0, f"Expected dy/dx=7.0, got {x.grad}"
print(f"  CHECK: y==10.0 -> {'PASS' if y.data == 10.0 else 'FAIL'}")
print(f"  CHECK: dy/dx==7.0 -> {'PASS' if x.grad == 7.0 else 'FAIL'}")

print("\n=== Complete Test – Test 2 (gradient accumulation) ===")

x.zero_grad()
for i in range(3):
    z = x * 2  # dz/dx = 2
    z.backward()
    # After each backward: grad accumulates as (i+1)*2
    print(f"After {i+1} backward passes: x.grad = {x.grad}")
    assert x.grad == (i + 1) * 2.0, f"Expected {(i+1)*2.0}, got {x.grad}"
    print(f"  CHECK: x.grad=={(i+1)*2.0} -> {'PASS' if x.grad == (i+1)*2.0 else 'FAIL'}")

print("\n=== Complete Test – Test 3 (complex expression) ===")

x = SimpleAutograd(1.0, requires_grad=True)
y = (x + 1) * (x + 2) * (x + 3)
# y = (x+1)(x+2)(x+3) at x=1: 2*3*4 = 24
# dy/dx = 3x²+12x+11 at x=1: 3+12+11 = 26
y.backward()
print(f"CLAIM: Complex expression: y = {y.data}, dy/dx = {x.grad}")
assert y.data == 24.0, f"Expected y=24.0, got {y.data}"
assert x.grad == 26.0, f"Expected dy/dx=26.0, got {x.grad}"
print(f"  CHECK: y==24.0 -> {'PASS' if y.data == 24.0 else 'FAIL'}")
print(f"  CHECK: dy/dx==26.0 -> {'PASS' if x.grad == 26.0 else 'FAIL'}")
print(f"Manual verification: 3*1² + 12*1 + 11 = {3*1*1 + 12*1 + 11}")

print("\n=== ALL CHECKS COMPLETE ===")
