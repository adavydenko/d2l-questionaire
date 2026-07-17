# HARNESS for: question_11_coding.md (same folder)
# QUESTION-SHA256: 634b5c63a94cd04b9cfb3d9495205b32d03d822ef26a15db7ca20ef7a98bc08a
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 03-chapter_linear-classification/01-softmax-regression/questions/free/question_11_coding.md
Verifies numerically stable softmax implementation claims.
"""

import numpy as np

# No seeding needed - the random batch test only checks shape and allclose (sum to 1),
# which hold regardless of seed. We set a seed for reproducibility anyway.
np.random.seed(42)

def softmax(logits, axis=-1):
    """
    Compute the softmax of input logits with numerical stability.

    The softmax function converts a vector of real numbers into a probability
    distribution. For numerical stability, we use the log-sum-exp trick by
    subtracting the maximum value before computing exponentials.

    Mathematical formula:
    softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)) for all j)

    Args:
        logits (np.ndarray): Input array of shape (..., num_classes)
        axis (int): Axis along which to compute softmax (default: -1)

    Returns:
        np.ndarray: Array of same shape as logits containing probabilities.
                   Each slice along the specified axis sums to 1.0.

    Raises:
        TypeError: If logits is not a numpy array or array-like
        ValueError: If axis is out of bounds
    """
    # Input validation
    logits = np.asarray(logits)
    if logits.size == 0:
        raise ValueError("Input array cannot be empty")

    if abs(axis) > len(logits.shape):
        raise ValueError(f"Axis {axis} is out of bounds for array of dimension {len(logits.shape)}")

    # Numerical stability: subtract max to prevent overflow
    # keepdims=True ensures broadcasting works correctly
    max_logits = np.max(logits, axis=axis, keepdims=True)
    shifted_logits = logits - max_logits

    # Compute exponentials
    exp_logits = np.exp(shifted_logits)

    # Compute sum of exponentials
    sum_exp = np.sum(exp_logits, axis=axis, keepdims=True)

    # Compute softmax probabilities
    probabilities = exp_logits / sum_exp

    return probabilities

# ---- Test cases ----
test_cases = [
    [1.0, 2.0, 3.0],                    # Simple case
    [1000, 1001, 1002],                 # Large values (numerical stability test)
    [[1, 2], [3, 4], [5, 6]],          # Batch processing
    [-1000, -999, -998]                 # Large negative values
]

print("Testing numerically stable softmax implementation:\n")

all_claims_passed = True

for i, test_input in enumerate(test_cases):
    result = softmax(np.array(test_input, dtype=float))
    sums = np.sum(result, axis=-1)
    all_in_range = np.all((result >= 0) & (result <= 1))
    no_nans = not np.any(np.isnan(result))
    sums_to_one = np.allclose(sums, 1.0)

    print(f"Test {i+1}: Input = {test_input}")
    print(f"         Output = {result}")
    print(f"         Sum = {sums}")
    print(f"         All probabilities in [0,1]: {all_in_range}")
    print(f"         No NaNs: {no_nans}")
    print(f"         Sums to 1.0 (allclose): {sums_to_one}")

    # Claim checks
    if not all_in_range:
        print(f"  CLAIM FAILED: probabilities not in [0,1] for test {i+1}")
        all_claims_passed = False
    if not no_nans:
        print(f"  CLAIM FAILED: NaN values in output for test {i+1}")
        all_claims_passed = False
    if not sums_to_one:
        print(f"  CLAIM FAILED: sums not close to 1.0 for test {i+1}")
        all_claims_passed = False
    print()

# Additional test for batch processing
batch_input = np.random.randn(3, 4)  # 3 samples, 4 classes each
batch_result = softmax(batch_input)
batch_shape_ok = batch_result.shape == (3, 4)
each_row_sums = np.allclose(np.sum(batch_result, axis=1), 1.0)

print(f"Batch test shape: {batch_result.shape}")
print(f"Expected shape: (3, 4)")
print(f"Shape matches (3, 4): {batch_shape_ok}")
print(f"Each row sums to 1: {each_row_sums}")

if not batch_shape_ok:
    print("CLAIM FAILED: batch result shape is not (3, 4)")
    all_claims_passed = False
if not each_row_sums:
    print("CLAIM FAILED: not all batch rows sum to 1.0")
    all_claims_passed = False

# Test ValueError for empty input
try:
    softmax(np.array([]))
    print("\nCLAIM FAILED: No ValueError raised for empty input")
    all_claims_passed = False
except ValueError as e:
    print(f"\nEmpty input raises ValueError as expected: {e}")

# Test ValueError for out-of-bounds axis
try:
    softmax(np.array([1.0, 2.0, 3.0]), axis=5)
    print("CLAIM FAILED: No ValueError raised for invalid axis")
    all_claims_passed = False
except ValueError as e:
    print(f"Invalid axis raises ValueError as expected: {e}")

print(f"\n--- OVERALL RESULT: {'ALL CLAIMS PASSED' if all_claims_passed else 'SOME CLAIMS FAILED'} ---")
