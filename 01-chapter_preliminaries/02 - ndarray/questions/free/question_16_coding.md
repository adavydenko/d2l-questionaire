# Question 16: Debug and Fix Tensor Operations

**Question Type:** Debugging/Code Correction  
**Difficulty Level:** Medium  
**Learning Objective:** Students can identify and fix common tensor operation mistakes  
**Estimated Time:** 8 minutes  

## Question Text

A junior developer wrote the following PyTorch code to implement a batch normalization function, but it contains several errors related to tensor operations. The function should normalize each feature across the batch dimension.

```python
import torch

def buggy_batch_norm(X, epsilon=1e-5):
    """
    Apply batch normalization to input tensor X
    X shape: (batch_size, num_features)
    Returns normalized tensor with same shape
    """
    # Bug 1: Incorrect dimension for mean calculation
    mean = X.mean(dim=1)
    
    # Bug 2: Incorrect dimension for std calculation  
    std = X.std(dim=1)
    
    # Bug 3: Broadcasting issue in normalization
    normalized = (X - mean) / (std + epsilon)
    
    # Bug 4: Unnecessary and incorrect memory operation
    result = normalized.copy()
    
    return result

# Test data
batch_data = torch.randn(32, 128)  # 32 samples, 128 features
result = buggy_batch_norm(batch_data)
print(f"Input shape: {batch_data.shape}")
print(f"Output shape: {result.shape}")
```

**Part A:** Identify all the bugs in the code and explain why each is incorrect.

**Part B:** Provide the corrected version of the function.

**Part C:** Write a test to verify your corrected function works properly.

**Part D:** What would happen if you tried to run the buggy version? Provide the specific error messages you would expect.

## Expected Answer

**Part A: Bug Identification**

**Bug 1: Incorrect mean dimension**
```python
mean = X.mean(dim=1)  # WRONG: computes mean across features for each sample
# Should be: mean = X.mean(dim=0)  # Mean across samples for each feature
```
**Problem:** Batch normalization requires computing statistics across the batch (samples), not across features.

**Bug 2: Incorrect std dimension**
```python
std = X.std(dim=1)  # WRONG: computes std across features for each sample
# Should be: std = X.std(dim=0)  # Std across samples for each feature
```
**Problem:** Same issue as Bug 1 - wrong dimension for batch statistics.

**Bug 3: Broadcasting shape mismatch**
```python
normalized = (X - mean) / (std + epsilon)  # WRONG: shapes don't broadcast correctly
```
**Problem:** After Bug 1 and 2, mean and std have shape (32,) instead of (128,). Even if fixed, broadcasting would work but it's clearer to be explicit.

**Bug 4: Incorrect copy method**
```python
result = normalized.copy()  # WRONG: PyTorch tensors don't have .copy() method
# Should be: result = normalized.clone() or just return normalized directly
```
**Problem:** `.copy()` is a NumPy method, not PyTorch. PyTorch uses `.clone()`.

**Part B: Corrected Function**

```python
import torch

def corrected_batch_norm(X, epsilon=1e-5):
    """
    Apply batch normalization to input tensor X
    X shape: (batch_size, num_features)
    Returns normalized tensor with same shape
    """
    # Fix 1: Compute mean across batch dimension (dim=0)
    mean = X.mean(dim=0, keepdim=True)  # Shape: (1, num_features)
    
    # Fix 2: Compute std across batch dimension (dim=0) 
    std = X.std(dim=0, keepdim=True)   # Shape: (1, num_features)
    
    # Fix 3: Broadcasting now works correctly
    # X: (batch_size, num_features)
    # mean: (1, num_features) 
    # std: (1, num_features)
    normalized = (X - mean) / (std + epsilon)
    
    # Fix 4: Return directly (or use .clone() if copy is needed)
    return normalized

# Alternative version without keepdim (relies on broadcasting rules)
def corrected_batch_norm_v2(X, epsilon=1e-5):
    mean = X.mean(dim=0)  # Shape: (num_features,)
    std = X.std(dim=0)    # Shape: (num_features,)
    return (X - mean) / (std + epsilon)  # Broadcasting: (32,128) - (128,) works
```

**Part C: Test Function**

```python
def test_batch_norm():
    # Test data
    torch.manual_seed(42)  # For reproducible results
    X = torch.randn(100, 50)  # 100 samples, 50 features
    
    # Apply our batch normalization
    normalized = corrected_batch_norm(X)
    
    # Test 1: Shape should be preserved
    assert normalized.shape == X.shape, f"Shape mismatch: {normalized.shape} vs {X.shape}"
    
    # Test 2: Each feature should have approximately zero mean
    feature_means = normalized.mean(dim=0)
    assert torch.allclose(feature_means, torch.zeros_like(feature_means), atol=1e-6), \
        f"Mean not zero: {feature_means.abs().max().item()}"
    
    # Test 3: Each feature should have approximately unit variance
    # Note: atol=1e-4 accounts for the epsilon=1e-5 in the denominator,
    # which causes std to deviate from exactly 1 by ~epsilon/std (order of 1e-5).
    feature_stds = normalized.std(dim=0)
    assert torch.allclose(feature_stds, torch.ones_like(feature_stds), atol=1e-4), \
        f"Std not one: {(feature_stds - 1).abs().max().item()}"
    
    # Test 4: Verify no sample's normalized values are identical to input
    # (confirms actual normalization occurred rather than a no-op)
    assert not torch.allclose(normalized, X), \
        "Normalized output is identical to input — normalization did not occur"
    
    print("All tests passed!")

# Run the test
test_batch_norm()
```

**Part D: Expected Error Messages**

If you run the buggy version, you would encounter:

**Error from Bug 3 (most immediate):**
```
RuntimeError: The size of tensor a (128) must match the size of tensor b (32) at non-singleton dimension 1
```
**Reason:** `X` has shape `(32, 128)` and `mean`/`std` have shape `(32,)`. PyTorch broadcasting aligns from the right, so it tries to match dimension 1 of `X` (size 128) with `mean` (size 32), which fails. Execution never reaches Bug 4.

**Bug 4 error (AttributeError) would appear only if Bugs 1–3 were fixed first:**
```
AttributeError: 'Tensor' object has no attribute 'copy'
```
**Reason:** PyTorch tensors don't have a `.copy()` method.

**If Bug 4 was fixed but others remained:**
```python
# After fixing Bug 4, you'd get:
batch_data = torch.randn(32, 128)
result = buggy_batch_norm_fixed(batch_data)

# This would run without error but produce wrong results:
print(f"Feature 0 mean: {result[:, 0].mean():.6f}")  # Should be ~0, but isn't
print(f"Feature 0 std: {result[:, 0].std():.6f}")    # Should be ~1, but isn't

# Output might be:
# Feature 0 mean: 0.123456  # Wrong! Should be ~0
# Feature 0 std: 1.234567   # Wrong! Should be ~1
```

**Silent correctness issues:**
The most dangerous bugs are Bugs 1-3 because they don't cause runtime errors but produce incorrect results:
- Each sample would be normalized across its own features (instance normalization)
- Instead of each feature being normalized across the batch (batch normalization)
- This changes the model's behavior significantly

## Detailed Explanation

**Key Learning Points:**

1. **Dimension awareness:** Understanding which dimension to aggregate over is crucial
2. **Broadcasting rules:** Knowing how tensor shapes interact during operations
3. **Framework differences:** `.copy()` vs `.clone()` between NumPy and PyTorch
4. **Silent errors:** Some bugs don't crash but produce wrong results
5. **Testing importance:** Proper tests catch these subtle bugs

**Common Mistakes:**
- Confusing batch normalization with layer/instance normalization
- Not understanding the `dim` parameter in reduction operations
- Mixing NumPy and PyTorch syntax
- Forgetting about broadcasting shape requirements

**Best Practices:**
- Always test statistical properties of normalization functions
- Use `keepdim=True` when you want explicit broadcasting
- Write comprehensive tests for mathematical operations
- Compare against reference implementations when possible

## Related Concepts/Topics
- Tensor reduction operations (`mean`, `std`)
- Broadcasting mechanics
- Batch normalization algorithms
- PyTorch vs NumPy API differences
- Testing mathematical functions
- Debugging tensor shape issues

## References
- Section 2.1.3: Operations and aggregation
- Section 2.1.4: Broadcasting mechanism
- Section 2.1.6: Framework conversion considerations