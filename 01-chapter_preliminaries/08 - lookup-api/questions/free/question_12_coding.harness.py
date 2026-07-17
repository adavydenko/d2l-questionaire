# HARNESS for: question_12_coding.md (same folder)
# QUESTION-SHA256: 7048ca962622c35d7511d8c32ee96921f7e5d5c4c84514a213a4a1613b946a2a
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 01-chapter_preliminaries/08 - lookup-api/questions/free/question_12_coding.md
Verifies:
1. Fixed code runs successfully
2. Found N ReLU-related functions (question claims 6: ['relu', 'relu6', 'leaky_relu', 'prelu', 'rrelu', 'elu'])
3. The list only contains names with 'relu' in them (case-insensitive), not starting with '_'
"""

import torch
import torch.nn.functional as F


def create_and_analyze_tensor():
    # FIX 1: Changed 'data_type' to 'dtype' and 'shape=' to positional args
    tensor1 = torch.ones(3, 4, dtype=torch.float32)

    # FIX 2: Changed 'gpu' to 'cuda' (if CUDA available) or 'cpu'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tensor2 = torch.zeros(2, 3, device=device)

    # COMPLETED: Apply ReLU activation using torch.nn.functional
    activated = F.relu(tensor1)

    # FIX 3: help() should be called on the function, not function call
    # help(torch.ones)  # Commented out as it prints to stdout

    # COMPLETED: Get activation functions containing 'relu'
    activation_functions = []
    all_functions = dir(F)
    for func_name in all_functions:
        if 'relu' in func_name.lower() and not func_name.startswith('_'):
            activation_functions.append(func_name)

    return tensor1, tensor2, activated, activation_functions


def show_debugging_process():
    print("Debugging commands used:")
    print("1. help(torch.ones) - to see correct parameter names")
    print("2. help(torch.zeros) - to see device specifications")
    print("3. dir(torch.nn.functional) - to find activation functions")
    print("4. help(F.relu) - to understand ReLU usage")
    print("5. torch.cuda.is_available() - to check CUDA availability")


# Test the function
result = create_and_analyze_tensor()
print("Function completed successfully!")
print(f"Found {len(result[3])} ReLU-related functions: {result[3]}")
show_debugging_process()

# --- Verification ---
print("\n=== CLAIM VERIFICATION ===")

# Claim 1: function runs without errors (we got here, so True)
print("CLAIM 1: Code runs successfully -> PASS")

# Claim 2: The answer key (corrected for torch 2.13) says 8 functions
expected_list = ['leaky_relu', 'leaky_relu_', 'prelu', 'relu', 'relu6', 'relu_', 'rrelu', 'rrelu_']
actual_list = result[3]
print(f"CLAIM 2: Found {len(actual_list)} ReLU-related functions")
print(f"  Expected count: {len(expected_list)} -> {'PASS' if len(actual_list) == len(expected_list) else 'FAIL (count mismatch)'}")
print(f"  Expected list: {expected_list}")
print(f"  Actual list:   {actual_list}")
all_expected_present = all(f in actual_list for f in expected_list)
no_unexpected = all(f in expected_list for f in actual_list)
print(f"  All expected functions present: {all_expected_present}")
print(f"  No unexpected functions: {no_unexpected}")
if all_expected_present and no_unexpected and len(actual_list) == len(expected_list):
    print("  -> PASS")
else:
    print("  -> FAIL (list mismatch)")

# Claim 3: All listed functions contain 'relu' (case-insensitive) and don't start with '_'
all_valid = all('relu' in f.lower() and not f.startswith('_') for f in actual_list)
print(f"CLAIM 3: All listed functions contain 'relu' and don't start with '_' -> {'PASS' if all_valid else 'FAIL'}")

# Claim 4: tensor shapes
print(f"CLAIM 4: tensor1 shape is torch.Size([3, 4]) -> {'PASS' if result[0].shape == torch.Size([3, 4]) else 'FAIL'}")
print(f"CLAIM 5: tensor2 shape is torch.Size([2, 3]) -> {'PASS' if result[1].shape == torch.Size([2, 3]) else 'FAIL'}")
print(f"CLAIM 6: activated shape is torch.Size([3, 4]) -> {'PASS' if result[2].shape == torch.Size([3, 4]) else 'FAIL'}")
