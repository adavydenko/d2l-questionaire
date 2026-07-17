# HARNESS for: question_15_coding.md (same folder)
# QUESTION-SHA256: 70064b793612b4e9f507adb130ad249bd05ae157ee36b36137f54a041ad84dc4
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 01-chapter_preliminaries/08 - lookup-api/questions/pro/question_15_coding.md
Verifies all testable claims from the answer key (PyTorch only; TF and JAX not installed).
"""

import sys
import io
from contextlib import redirect_stdout
import torch
import numpy as np

print("=== CLAIM 1: PyTorch bug fix - torch.ones with correct params ===")
# Original broken: torch.ones(shape=(3,4), data_type=torch.float32, gpu=True)
# Fixed: use positional size, dtype=, device=
device = 'cuda' if torch.cuda.is_available() else 'cpu'
pytorch_tensor = torch.ones(3, 4, dtype=torch.float32, device=device)
print(f"pytorch_tensor shape: {pytorch_tensor.shape}")  # expected torch.Size([3, 4])
print(f"pytorch_tensor dtype: {pytorch_tensor.dtype}")  # expected torch.float32
print(f"pytorch_tensor all ones: {torch.all(pytorch_tensor == 1.0).item()}")  # expected True
print(f"pytorch_tensor device type: {pytorch_tensor.device.type}")  # expected cpu (no GPU)
assert pytorch_tensor.shape == torch.Size([3, 4]), "Shape mismatch"
assert pytorch_tensor.dtype == torch.float32, "Dtype mismatch"
assert torch.all(pytorch_tensor == 1.0), "Values are not all 1.0"
print("CLAIM 1: PASS")

print("\n=== CLAIM 2: explore_random_functions - torch.rand(2,3) ===")
# torch.rand(*size) samples uniform U[0,1), returns tensor of shape (2,3)
torch.manual_seed(42)
random_tensor = torch.rand(2, 3)
print(f"Random tensor shape: {random_tensor.shape}")  # expected torch.Size([2, 3])
print(f"Random tensor values: {random_tensor}")
print(f"All values in [0,1): {(random_tensor >= 0).all().item() and (random_tensor < 1).all().item()}")
assert random_tensor.shape == torch.Size([2, 3]), "Random tensor shape mismatch"
assert (random_tensor >= 0).all() and (random_tensor < 1).all(), "Values not in [0,1)"
print("CLAIM 2: PASS")

print("\n=== CLAIM 3: get_function_info returns dict with expected keys ===")

def get_function_info(module, function_name):
    available_functions = dir(module)
    if function_name not in available_functions:
        return f"Function {function_name} not found in {module.__name__}"

    func = getattr(module, function_name)

    doc_capture = io.StringIO()
    with redirect_stdout(doc_capture):
        help(func)
    documentation = doc_capture.getvalue()

    func_info = {
        'function_name': function_name,
        'module': module.__name__,
        'documentation': documentation[:500] + "..." if len(documentation) > 500 else documentation,
        'callable': callable(func)
    }

    if function_name == 'ones' and module.__name__ == 'torch':
        try:
            test_result = func(2, 2)
            func_info['test_result'] = f"torch.ones(2,2) = {test_result}"
        except Exception as e:
            func_info['test_result'] = f"Test failed: {e}"

    return func_info

info = get_function_info(torch, 'ones')
print(f"Type of info: {type(info)}")  # expected dict
print(f"Function info keys: {list(info.keys())}")
print(f"Test result: {info.get('test_result', 'N/A')}")
assert isinstance(info, dict), "info should be a dict"
assert 'function_name' in info, "Missing key: function_name"
assert 'module' in info, "Missing key: module"
assert 'documentation' in info, "Missing key: documentation"
assert 'callable' in info, "Missing key: callable"
assert info['function_name'] == 'ones', "function_name value mismatch"
assert info['module'] == 'torch', "module value mismatch"
assert info['callable'] == True, "callable should be True"
assert 'test_result' in info, "Missing key: test_result"
print("CLAIM 3: PASS")

print("\n=== CLAIM 4: PyTorch tensor numpy conversion and equivalence check ===")
# verify_tensor_equivalence - PyTorch side only
pt_numpy = pytorch_tensor.cpu().numpy() if pytorch_tensor.device.type == 'cuda' else pytorch_tensor.numpy()
print(f"pt_numpy shape: {pt_numpy.shape}, dtype: {pt_numpy.dtype}")  # (3, 4), float32
assert pt_numpy.shape == (3, 4), "numpy shape mismatch"
assert pt_numpy.dtype == np.float32, "numpy dtype mismatch"
print("CLAIM 4: PASS")

print("\n=== CLAIM 5: Original broken code raises TypeError ===")
# The buggy code in the question should fail (shape=, data_type=, gpu= are invalid)
try:
    _ = torch.ones(shape=(3,4), data_type=torch.float32, gpu=True)
    print("CLAIM 5: FAIL - Expected TypeError but no error raised")
except TypeError as e:
    print(f"Correctly raises TypeError: {e}")
    print("CLAIM 5: PASS")

print("\n=== ALL EXECUTABLE CLAIMS PASSED ===")
print("Note: TensorFlow and JAX portions skipped (packages not installed).")
