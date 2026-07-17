# HARNESS for: question_12_coding.md (same folder)
# QUESTION-SHA256: 99f556023651946e344ed19846366da81c78c15ca5ff6b96b37a19d7301fe79d
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying Question 12: Comprehensive Coding Challenge
File: 01-chapter_preliminaries/02 - ndarray/questions/pro/question_12_coding.md
"""
import numpy as np
import torch
import random

# Set seeds for reproducibility where random is used
np.random.seed(42)
random.seed(42)
torch.manual_seed(42)

# ── Solution code from the question file ──────────────────────────────────────

class TensorError(Exception):
    """Custom exception for tensor operations"""
    pass

# Part A: Basic Implementation (Easy)
def create_and_reshape_tensor(framework, size, target_shape):
    """Create a tensor of sequential values and reshape it."""
    if not isinstance(size, int) or size <= 0:
        raise ValueError("Size must be a positive integer")

    if not isinstance(target_shape, (tuple, list)):
        raise ValueError("Target shape must be a tuple or list")

    target_size = 1
    for dim in target_shape:
        if dim <= 0:
            raise ValueError("All dimensions must be positive")
        target_size *= dim

    if target_size != size:
        raise ValueError(f"Target shape {target_shape} incompatible with size {size}")

    if framework == 'numpy':
        tensor = np.arange(size)
        return tensor.reshape(target_shape)

    elif framework == 'pytorch':
        tensor = torch.arange(size, dtype=torch.float32)
        return tensor.reshape(target_shape)

    elif framework == 'jax':
        raise ImportError("JAX not tested in this harness")

    else:
        raise ValueError(f"Unsupported framework: {framework}")


# Part B: Broadcasting Operations (Medium)
def normalize_by_channel(data, means, stds, framework):
    """Normalize data by subtracting channel means and dividing by channel stds."""
    if not hasattr(data, 'shape') or len(data.shape) != 3:
        raise ValueError("Data must be a 3D tensor (C, H, W)")

    if not hasattr(means, 'shape') or len(means.shape) != 1:
        raise ValueError("Means must be a 1D tensor")

    if not hasattr(stds, 'shape') or len(stds.shape) != 1:
        raise ValueError("Stds must be a 1D tensor")

    C, H, W = data.shape

    if means.shape[0] != C or stds.shape[0] != C:
        raise ValueError(f"Means and stds must have {C} elements to match data channels")

    if framework == 'numpy':
        if np.any(stds == 0):
            raise ValueError("Standard deviations cannot be zero")
        means_reshaped = means.reshape(C, 1, 1)
        stds_reshaped = stds.reshape(C, 1, 1)
        return (data - means_reshaped) / stds_reshaped

    elif framework == 'pytorch':
        if torch.any(stds == 0):
            raise ValueError("Standard deviations cannot be zero")
        means_reshaped = means.unsqueeze(1).unsqueeze(2)
        stds_reshaped = stds.unsqueeze(1).unsqueeze(2)
        return (data - means_reshaped) / stds_reshaped

    else:
        raise ValueError(f"Unsupported framework: {framework}")


# Part C: Memory-Efficient Operations (Hard)
def efficient_batch_update(tensors, weights, learning_rate, framework):
    """Update tensors using gradient descent with in-place operations where possible."""
    if len(tensors) != len(weights):
        raise ValueError("Tensors and weights lists must have the same length")

    if not isinstance(learning_rate, (int, float)) or learning_rate < 0:
        raise ValueError("Learning rate must be a non-negative number")

    for i, (tensor, weight) in enumerate(zip(tensors, weights)):
        if not hasattr(tensor, 'shape') or not hasattr(weight, 'shape'):
            raise ValueError(f"Tensors and weights must have shape attribute (index {i})")
        if tensor.shape != weight.shape:
            raise ValueError(f"Shape mismatch at index {i}: {tensor.shape} vs {weight.shape}")

    updated_tensors = []

    if framework == 'numpy':
        for tensor, weight in zip(tensors, weights):
            updated_tensor = tensor.copy()
            updated_tensor -= learning_rate * weight
            updated_tensors.append(updated_tensor)

    elif framework == 'pytorch':
        for tensor, weight in zip(tensors, weights):
            updated_tensor = tensor.clone()
            updated_tensor.sub_(weight * learning_rate)
            updated_tensors.append(updated_tensor)

    else:
        raise ValueError(f"Unsupported framework: {framework}")

    return updated_tensors


# Part D: Error Handling and Integration (Hard)
def integrated_tensor_pipeline(data_size, target_shape, channel_means,
                              channel_stds, gradients, lr, framework):
    """Complete pipeline with comprehensive error handling."""
    try:
        tensor = create_and_reshape_tensor(framework, data_size, target_shape)
        normalized = normalize_by_channel(tensor, channel_means, channel_stds, framework)

        if not isinstance(gradients, list):
            gradients = [gradients]

        updated_tensors = efficient_batch_update([normalized], gradients, lr, framework)

        return {
            'success': True,
            'result': updated_tensors[0],
            'error_message': None
        }

    except ImportError as e:
        return {'success': False, 'result': None, 'error_message': f"Framework import error: {str(e)}"}

    except ValueError as e:
        return {'success': False, 'result': None, 'error_message': f"Value error: {str(e)}"}

    except TensorError as e:
        return {'success': False, 'result': None, 'error_message': f"Tensor operation error: {str(e)}"}

    except Exception as e:
        return {'success': False, 'result': None, 'error_message': f"Unexpected error: {str(e)}"}


# ── Verification section ──────────────────────────────────────────────────────

print("=" * 60)
print("CLAIM 1: create_and_reshape_tensor('pytorch', 12, (3, 4))")
print("Expected: tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])")
result_pt = create_and_reshape_tensor('pytorch', 12, (3, 4))
print(f"Actual:   {result_pt}")
expected_pt = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=torch.float32)
match = torch.allclose(result_pt, expected_pt)
print(f"Match: {match}")

print()
print("=" * 60)
print("CLAIM 2: create_and_reshape_tensor('numpy', 12, (3, 4))")
result_np = create_and_reshape_tensor('numpy', 12, (3, 4))
print(f"Actual:   {result_np}")
expected_np = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
match_np = np.array_equal(result_np, expected_np)
print(f"Match: {match_np}")

print()
print("=" * 60)
print("CLAIM 3: Error handling - invalid shape")
try:
    create_and_reshape_tensor('pytorch', 12, (3, 5))
    print("ERROR: Should have raised ValueError!")
except ValueError as e:
    print(f"Correctly raised ValueError: {e}")

print()
print("=" * 60)
print("CLAIM 4: Error handling - invalid framework")
try:
    create_and_reshape_tensor('tensorflow', 12, (3, 4))
    print("ERROR: Should have raised ValueError!")
except ValueError as e:
    print(f"Correctly raised ValueError: {e}")

print()
print("=" * 60)
print("CLAIM 5: normalize_by_channel - PyTorch")
data_pt = torch.arange(12, dtype=torch.float32).reshape(3, 2, 2)
means_pt = torch.tensor([0.5, 1.0, 1.5])
stds_pt = torch.tensor([0.5, 0.5, 0.5])
norm_pt = normalize_by_channel(data_pt, means_pt, stds_pt, 'pytorch')
print(f"Input shape: {data_pt.shape}, Output shape: {norm_pt.shape}")
print(f"Normalized:\n{norm_pt}")
# Channel 0: (0,1,2,3 - 0.5) / 0.5 = (-1, 1, 3, 5)
expected_ch0 = (torch.tensor([[0., 1.], [2., 3.]]) - 0.5) / 0.5
print(f"Channel 0 expected: {expected_ch0}")
print(f"Channel 0 actual: {norm_pt[0]}")
ch0_match = torch.allclose(norm_pt[0], expected_ch0)
print(f"Channel 0 match: {ch0_match}")

print()
print("=" * 60)
print("CLAIM 6: normalize_by_channel - error on zero std")
stds_zero = torch.tensor([0.5, 0.0, 0.5])
try:
    normalize_by_channel(data_pt, means_pt, stds_zero, 'pytorch')
    print("ERROR: Should have raised ValueError!")
except ValueError as e:
    print(f"Correctly raised ValueError: {e}")

print()
print("=" * 60)
print("CLAIM 7: efficient_batch_update - shape mismatch error")
t1 = np.array([1.0, 2.0, 3.0])
w1 = np.array([0.1, 0.2])  # Wrong shape
try:
    efficient_batch_update([t1], [w1], 0.01, 'numpy')
    print("ERROR: Should have raised ValueError!")
except ValueError as e:
    print(f"Correctly raised ValueError: {e}")

print()
print("=" * 60)
print("CLAIM 8: efficient_batch_update - PyTorch in-place")
t_pt = torch.tensor([1.0, 2.0, 3.0])
w_pt = torch.tensor([0.1, 0.2, 0.3])
result_upd = efficient_batch_update([t_pt], [w_pt], 0.1, 'pytorch')
# Expected: [1.0 - 0.1*0.1, 2.0 - 0.1*0.2, 3.0 - 0.1*0.3] = [0.99, 1.98, 2.97]
expected_upd = torch.tensor([0.99, 1.98, 2.97])
print(f"Actual: {result_upd[0]}")
print(f"Expected: {expected_upd}")
print(f"Match: {torch.allclose(result_upd[0], expected_upd, atol=1e-4)}")
# Original should be unchanged
print(f"Original tensor unchanged: {torch.allclose(t_pt, torch.tensor([1.0, 2.0, 3.0]))}")

print()
print("=" * 60)
print("CLAIM 9: integrated_tensor_pipeline - numpy test case (from question example usage)")
# Use seeded random for reproducibility
np.random.seed(42)
test_case = {
    'data_size': 12,
    'target_shape': (3, 2, 2),
    'channel_means': np.array([0.5, 1.0, 1.5]),
    'channel_stds': np.array([0.5, 0.5, 0.5]),
    'gradients': np.random.randn(3, 2, 2),
    'lr': 0.01,
    'framework': 'numpy'
}
result = integrated_tensor_pipeline(**test_case)
print(f"Success: {result['success']}")
print(f"Expected: success=True")
if result['success']:
    print(f"Result shape: {result['result'].shape}")
    print(f"Expected shape: (3, 2, 2)")
    shape_match = result['result'].shape == (3, 2, 2)
    print(f"Shape match: {shape_match}")
    print(f"Result mean: {np.mean(result['result']):.4f}")
else:
    print(f"Error: {result['error_message']}")

print()
print("=" * 60)
print("CLAIM 10: integrated_tensor_pipeline - error handling for bad shape")
test_case_bad = {
    'data_size': 12,
    'target_shape': (3, 5),  # 15 != 12
    'channel_means': np.array([0.5, 1.0, 1.5]),
    'channel_stds': np.array([0.5, 0.5, 0.5]),
    'gradients': np.zeros((3, 4)),
    'lr': 0.01,
    'framework': 'numpy'
}
result_bad = integrated_tensor_pipeline(**test_case_bad)
print(f"Success: {result_bad['success']} (expected False)")
print(f"Error message: {result_bad['error_message']}")

print()
print("=" * 60)
print("CLAIM 11: integrated_tensor_pipeline - PyTorch framework")
pt_gradients = torch.zeros(3, 2, 2)
test_case_pt = {
    'data_size': 12,
    'target_shape': (3, 2, 2),
    'channel_means': torch.tensor([0.5, 1.0, 1.5]),
    'channel_stds': torch.tensor([0.5, 0.5, 0.5]),
    'gradients': pt_gradients,
    'lr': 0.01,
    'framework': 'pytorch'
}
result_pt_pipeline = integrated_tensor_pipeline(**test_case_pt)
print(f"Success: {result_pt_pipeline['success']} (expected True)")
if result_pt_pipeline['success']:
    print(f"Result shape: {result_pt_pipeline['result'].shape} (expected torch.Size([3, 2, 2]))")

print()
print("=" * 60)
print("ALL CHECKS COMPLETE")
