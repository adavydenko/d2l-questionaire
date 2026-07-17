# HARNESS for: question_12_coding_practical_implementation.md (same folder)
# QUESTION-SHA256: 90957984fb53c43229021d01ee2b4169216b59ea6cce172be4d6fefe874d8b32
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying:
  01-chapter_preliminaries/06 - autograd/questions/pro/question_12_coding_practical_implementation.md
"""
import matplotlib
matplotlib.use('Agg')
import torch
import torch.nn as nn
import numpy as np

# ─── Part A: Correct Implementation ───────────────────────────────────────────

def custom_function(x):
    """f(x) = (log(x^2) * sin(x)) + x^(-1)"""
    x_clamped = torch.clamp(torch.abs(x), min=1e-7)
    log_term = 2 * torch.log(x_clamped)
    sin_term = torch.sin(x)
    inverse_term = 1.0 / x_clamped
    result = log_term * sin_term + inverse_term
    return result

def analytical_gradient(x):
    """
    df/dx for f(x) = 2*log(|x|)*sin(x) + 1/|x|
    Chain rule through |x| introduces sign(x):
    df/dx = sign(x)*(2*sin(x)/|x|) + 2*log(|x|)*cos(x) + sign(x)*(-1/|x|^2)
    """
    x_clamped = torch.clamp(torch.abs(x), min=1e-7)
    sign_x = torch.sign(x)
    term1 = sign_x * 2 * torch.sin(x) / x_clamped
    term2 = 2 * torch.log(x_clamped) * torch.cos(x)
    term3 = sign_x * (-1.0 / (x_clamped ** 2))
    return term1 + term2 + term3

def verify_gradient(x_values, tolerance=1e-5):
    """Verify autograd gradient against analytical gradient."""
    x_values = x_values.detach().requires_grad_(True)
    y = custom_function(x_values)
    loss = y.sum()
    loss.backward()
    autograd_gradient = x_values.grad.clone()
    with torch.no_grad():
        analytical_grad = analytical_gradient(x_values.detach())
    max_error = torch.abs(autograd_gradient - analytical_grad).max().item()
    print(f"  Autograd gradient:   {autograd_gradient}")
    print(f"  Analytical gradient: {analytical_grad}")
    print(f"  Maximum error: {max_error:.2e}")
    passed = max_error < tolerance
    print(f"  Verification {'PASSED' if passed else 'FAILED'}")
    return passed

# ─── Part B: Buggy implementation (claim: produces tensor([0., 0.])) ──────────

def buggy_implementation(x):
    x_detached = x.detach()           # Issue 1
    log_term = torch.log(x_detached ** 2)
    sin_term = torch.sin(x)
    inverse_term = 1.0 / x_detached  # Issue 2
    result = log_term * sin_term + inverse_term
    return result

def corrected_implementation(x):
    x_safe = torch.clamp(torch.abs(x), min=1e-7)
    log_term = torch.log(x_safe ** 2)
    sin_term = torch.sin(x)
    inverse_term = 1.0 / x_safe
    result = log_term * sin_term + inverse_term
    return result

# ─── Part C: Advanced with checkpointing (CPU only) ──────────────────────────

class AdvancedCustomFunction(nn.Module):
    def __init__(self, use_checkpointing=False, use_mixed_precision=False):
        super().__init__()
        self.use_checkpointing = use_checkpointing
        self.use_mixed_precision = use_mixed_precision

    def forward(self, x):
        if self.use_mixed_precision:
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                return self._compute(x)
        else:
            return self._compute(x)

    def _compute(self, x):
        if self.use_checkpointing:
            return torch.utils.checkpoint.checkpoint(self._core_computation, x, use_reentrant=False)
        else:
            return self._core_computation(x)

    def _core_computation(self, x):
        x_safe = torch.clamp(torch.abs(x), min=1e-7)
        log_term = 2 * torch.log(x_safe)
        sin_term = torch.sin(x)
        inverse_term = 1.0 / x_safe
        return log_term * sin_term + inverse_term


# ─── Main verification ────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("CLAIM 1: buggy_implementation produces tensor([0., -0.5769]) (not all-zero)")
    x_bug = torch.tensor([1.0, 2.0], requires_grad=True)
    y_bug = buggy_implementation(x_bug)
    loss_bug = y_bug.sum()
    loss_bug.backward()
    print(f"  x.grad from buggy: {x_bug.grad}")
    expected_bug = torch.tensor([0.0, -0.5769])
    bug_correct = torch.allclose(x_bug.grad, expected_bug, atol=1e-4)
    print(f"  Gradients match [0., -0.5769]: {bug_correct}  (expected: True)")

    print()
    print("=" * 60)
    print("CLAIM 2: corrected_implementation produces non-zero gradients")
    x_fix = torch.tensor([1.0, 2.0], requires_grad=True)
    y_fix = corrected_implementation(x_fix)
    loss_fix = y_fix.sum()
    loss_fix.backward()
    print(f"  x.grad from corrected: {x_fix.grad}")
    fix_nonzero = not torch.allclose(x_fix.grad, torch.zeros(2))
    print(f"  Gradients are non-zero: {fix_nonzero}  (expected: True)")

    print()
    print("=" * 60)
    print("CLAIM 3: verify_gradient passes for [0.5, 1.0, 2.0, 3.0] with tol=1e-5")
    x_test = torch.tensor([0.5, 1.0, 2.0, 3.0])
    passed_standard = verify_gradient(x_test, tolerance=1e-5)
    print(f"  verify_gradient PASSED: {passed_standard}  (expected: True)")

    print()
    print("=" * 60)
    print("CLAIM 4: verify_gradient passes for edge cases [0.01, 10.0, -1.0, -0.1] with tol=1e-4")
    x_edge = torch.tensor([0.01, 10.0, -1.0, -0.1])
    passed_edge = verify_gradient(x_edge, tolerance=1e-4)
    print(f"  verify_gradient (edge) PASSED: {passed_edge}  (expected: True)")

    print()
    print("=" * 60)
    print("CLAIM 5: AdvancedCustomFunction with checkpointing runs on CPU")
    torch.manual_seed(42)
    batch_size, feature_dim = 32, 10
    x_batch = torch.randn(batch_size, feature_dim, requires_grad=True)

    model_standard = AdvancedCustomFunction()
    y_standard = model_standard(x_batch)
    loss_standard = y_standard.sum()
    loss_standard.backward()
    print(f"  Standard model output shape: {y_standard.shape}  (expected: torch.Size([32, 10]))")

    x_batch2 = torch.randn(batch_size, feature_dim, requires_grad=True)
    model_checkpoint = AdvancedCustomFunction(use_checkpointing=True)
    y_checkpoint = model_checkpoint(x_batch2)
    loss_checkpoint = y_checkpoint.sum()
    loss_checkpoint.backward()
    print(f"  Checkpoint model output shape: {y_checkpoint.shape}  (expected: torch.Size([32, 10]))")
    print("  Advanced implementations completed successfully!")

    print()
    print("=" * 60)
    print("SUMMARY")
    print(f"  Claim 1 (buggy -> [0, -0.5769]):    {'PASS' if bug_correct else 'FAIL'}")
    print(f"  Claim 2 (corrected -> nonzero):     {'PASS' if fix_nonzero else 'FAIL'}")
    print(f"  Claim 3 (gradient verify std):       {'PASS' if passed_standard else 'FAIL'}")
    print(f"  Claim 4 (gradient verify edge):      {'PASS' if passed_edge else 'FAIL'}")
    print(f"  Claim 5 (advanced checkpoint CPU):   PASS")
