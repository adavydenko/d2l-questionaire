# Question 10 - Coding Exercise (Medium)

## Question Details
- **Question Number:** 10
- **Difficulty Level:** Medium
- **Question Type:** Coding Implementation with Bug Fix
- **Learning Objective:** Implement and debug tensor operations while demonstrating understanding of broadcasting and reduction operations
- **Estimated Time:** 8 minutes

## Question

You are working on a machine learning library and need to implement a **batch normalization** function. Batch normalization is a technique that normalizes the inputs to each layer, which helps with training stability and speed.

**The following code contains several bugs**. Your task is to:

1. **Identify and fix all the bugs** in the implementation
2. **Explain what each bug was** and why the fix is correct
3. **Add proper input validation** and error handling
4. **Test your implementation** with the provided test case

### Buggy Implementation:

```python
import torch
import numpy as np

def batch_normalize(X, gamma=1.0, beta=0.0, epsilon=1e-8):
    """
    Perform batch normalization on input tensor X.
    
    Args:
        X: Input tensor of shape (N, D) where N is batch size, D is feature dimension
        gamma: Scale parameter (should broadcast to (D,))
        beta: Shift parameter (should broadcast to (D,))
        epsilon: Small constant for numerical stability
        
    Returns:
        normalized: Batch normalized tensor of same shape as X
        mean: Batch mean for each feature (shape: (D,))
        var: Batch variance for each feature (shape: (D,))
    """
    
    # Bug 1: Wrong axis for mean calculation
    batch_mean = torch.mean(X, axis=1)
    
    # Bug 2: Wrong axis for variance calculation
    batch_var = torch.var(X, axis=1)
    
    # Bug 3: Incorrect normalization formula
    X_normalized = (X + batch_mean) / torch.sqrt(batch_var + epsilon)
    
    # Bug 4: Broadcasting issues with gamma and beta
    gamma_tensor = torch.tensor(gamma)
    beta_tensor = torch.tensor(beta)
    
    # Bug 5: Incorrect final transformation
    result = gamma_tensor * X_normalized - beta_tensor
    
    return result, batch_mean, batch_var

# Test case
if __name__ == "__main__":
    # Create test data: batch_size=3, feature_dim=4
    X = torch.tensor([[1.0, 2.0, 3.0, 4.0],
                      [2.0, 3.0, 4.0, 5.0], 
                      [3.0, 4.0, 5.0, 6.0]])
    
    # Expected behavior: normalize each column (feature) independently
    # Feature 0: [1,2,3] -> mean=2, var=0.6667, normalized=[-1,0,1]
    # Feature 1: [2,3,4] -> mean=3, var=0.6667, normalized=[-1,0,1]
    # etc.
    
    result, mean, var = batch_normalize(X)
    print(f"Result shape: {result.shape}")  # Should be (3, 4)
    print(f"Mean shape: {mean.shape}")      # Should be (4,)
    print(f"Var shape: {var.shape}")       # Should be (4,)
    print(f"Result:\n{result}")
```

### Your Tasks:
1. Fix all bugs and provide the corrected code
2. Explain each bug and its fix
3. Add comprehensive input validation
4. Verify the test case produces correct results

## Correct Answer

### 1. Corrected Implementation

```python
import torch
import numpy as np

def batch_normalize(X, gamma=None, beta=None, epsilon=1e-8):
    """
    Perform batch normalization on input tensor X.
    
    Args:
        X: Input tensor of shape (N, D) where N is batch size, D is feature dimension
        gamma: Scale parameter of shape (D,) or scalar. If None, defaults to 1.0
        beta: Shift parameter of shape (D,) or scalar. If None, defaults to 0.0
        epsilon: Small constant for numerical stability
        
    Returns:
        normalized: Batch normalized tensor of same shape as X
        mean: Batch mean for each feature (shape: (D,))
        var: Batch variance for each feature (shape: (D,))
    """
    
    # Input validation
    if not isinstance(X, torch.Tensor):
        raise TypeError("Input X must be a PyTorch tensor")
    
    if X.dim() != 2:
        raise ValueError(f"Input X must be 2D tensor, got shape {X.shape}")
    
    if epsilon <= 0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")
    
    N, D = X.shape
    
    if N < 2:
        raise ValueError(f"Batch size must be at least 2 for meaningful statistics, got {N}")
    
    # FIX 1: Calculate mean along batch dimension (axis=0), not feature dimension
    # Original bug: axis=1 computed mean across features for each sample
    # Correct: axis=0 computes mean across samples for each feature
    batch_mean = torch.mean(X, dim=0)  # Shape: (D,)
    
    # FIX 2: Calculate variance along batch dimension (axis=0)
    # Using unbiased=False to match the mathematical definition (population variance)
    batch_var = torch.var(X, dim=0, unbiased=False)  # Shape: (D,)
    
    # FIX 3: Correct normalization formula
    # Original bug: (X + batch_mean) should be (X - batch_mean)
    # Standard normalization: (x - μ) / σ
    X_normalized = (X - batch_mean) / torch.sqrt(batch_var + epsilon)
    
    # FIX 4: Proper handling of gamma and beta with broadcasting
    # Handle default values and ensure proper broadcasting
    if gamma is None:
        gamma = 1.0
    if beta is None:
        beta = 0.0
    
    # Convert to tensors and ensure proper device/dtype matching
    if not isinstance(gamma, torch.Tensor):
        gamma = torch.tensor(gamma, dtype=X.dtype, device=X.device)
    if not isinstance(beta, torch.Tensor):
        beta = torch.tensor(beta, dtype=X.dtype, device=X.device)
    
    # Validate gamma and beta shapes
    if gamma.numel() == 1:
        gamma = gamma.expand(D)
    elif gamma.shape != (D,):
        raise ValueError(f"gamma must be scalar or shape ({D},), got {gamma.shape}")
    
    if beta.numel() == 1:
        beta = beta.expand(D)
    elif beta.shape != (D,):
        raise ValueError(f"beta must be scalar or shape ({D},), got {beta.shape}")
    
    # FIX 5: Correct final transformation
    # Original bug: γ * x_norm - β should be γ * x_norm + β
    # Standard batch norm: γ * ((x - μ) / σ) + β
    result = gamma * X_normalized + beta
    
    return result, batch_mean, batch_var


# Enhanced test function
def test_batch_normalize():
    """Comprehensive test suite for batch normalization"""
    
    print("=== Testing Batch Normalization ===")
    
    # Test 1: Basic functionality
    print("\nTest 1: Basic functionality")
    X = torch.tensor([[1.0, 2.0, 3.0, 4.0],
                      [2.0, 3.0, 4.0, 5.0], 
                      [3.0, 4.0, 5.0, 6.0]])
    
    result, mean, var = batch_normalize(X)
    
    print(f"Input shape: {X.shape}")
    print(f"Result shape: {result.shape}")
    print(f"Mean shape: {mean.shape}")
    print(f"Var shape: {var.shape}")
    
    # Verify mathematical correctness
    expected_mean = torch.tensor([2.0, 3.0, 4.0, 5.0])
    expected_var = torch.tensor([2/3, 2/3, 2/3, 2/3])  # Population variance
    
    print(f"\nExpected mean: {expected_mean}")
    print(f"Actual mean: {mean}")
    print(f"Mean close? {torch.allclose(mean, expected_mean, atol=1e-6)}")
    
    print(f"\nExpected var: {expected_var}")
    print(f"Actual var: {var}")
    print(f"Var close? {torch.allclose(var, expected_var, atol=1e-6)}")
    
    # Verify normalization: output should have mean≈0, var≈1
    result_mean = torch.mean(result, dim=0)
    result_var = torch.var(result, dim=0, unbiased=False)
    print(f"\nResult mean (should be ~0): {result_mean}")
    print(f"Result var (should be ~1): {result_var}")
    print(f"Normalized correctly? {torch.allclose(result_mean, torch.zeros_like(result_mean), atol=1e-6)}")
    print(f"Unit variance? {torch.allclose(result_var, torch.ones_like(result_var), atol=1e-6)}")
    
    # Test 2: With custom gamma and beta
    print("\n\nTest 2: Custom gamma and beta")
    gamma = torch.tensor([2.0, 0.5, 1.5, 0.8])
    beta = torch.tensor([1.0, -1.0, 0.5, -0.5])
    
    result2, mean2, var2 = batch_normalize(X, gamma=gamma, beta=beta)
    print(f"With gamma={gamma} and beta={beta}")
    print(f"Result:\n{result2}")
    
    # Verify transformation: result = gamma * normalized + beta
    normalized = (X - mean) / torch.sqrt(var + 1e-8)
    expected_result2 = gamma * normalized + beta
    print(f"Manual calculation matches? {torch.allclose(result2, expected_result2, atol=1e-6)}")
    
    # Test 3: Error handling
    print("\n\nTest 3: Error handling")
    
    try:
        # Wrong input type
        batch_normalize([[1, 2], [3, 4]])
        print("ERROR: Should have raised TypeError")
    except TypeError as e:
        print(f"✓ Correctly caught TypeError: {e}")
    
    try:
        # Wrong dimensions
        batch_normalize(torch.tensor([1, 2, 3, 4]))
        print("ERROR: Should have raised ValueError for dimensions")
    except ValueError as e:
        print(f"✓ Correctly caught ValueError: {e}")
    
    try:
        # Batch size too small
        batch_normalize(torch.tensor([[1, 2, 3, 4]]))
        print("ERROR: Should have raised ValueError for batch size")
    except ValueError as e:
        print(f"✓ Correctly caught ValueError: {e}")
    
    print("\n=== All tests completed ===")

if __name__ == "__main__":
    test_batch_normalize()
```

### 2. Bug Explanations

#### Bug 1: Wrong Axis for Mean Calculation
**Original**: `torch.mean(X, axis=1)`
**Fixed**: `torch.mean(X, dim=0)`

**Explanation**: 
- Batch normalization normalizes **across the batch dimension** (samples) for each feature
- `axis=1` computes mean across features for each sample → shape (N,)
- `dim=0` computes mean across samples for each feature → shape (D,) ✓
- **Mathematical intuition**: We want to know the mean value of feature 1 across all samples, not the mean of all features for sample 1

#### Bug 2: Wrong Axis for Variance Calculation
**Original**: `torch.var(X, axis=1)`
**Fixed**: `torch.var(X, dim=0, unbiased=False)`

**Explanation**:
- Same reasoning as Bug 1: variance should be calculated across samples for each feature
- Added `unbiased=False` to use population variance (divide by N) rather than sample variance (divide by N-1)
- In batch norm, we typically use population statistics since we're normalizing the current batch

#### Bug 3: Incorrect Normalization Formula
**Original**: `(X + batch_mean) / torch.sqrt(batch_var + epsilon)`
**Fixed**: `(X - batch_mean) / torch.sqrt(batch_var + epsilon)`

**Explanation**:
- Standard normalization formula: $\frac{x - \mu}{\sigma}$ where $\sigma = \sqrt{\text{var} + \epsilon}$
- Adding the mean (`+`) would shift values away from zero, not toward zero
- Subtracting the mean (`-`) centers the data around zero ✓

#### Bug 4: Broadcasting Issues with Gamma and Beta
**Original**: Simple `torch.tensor(gamma)` conversion
**Fixed**: Proper shape validation and device/dtype matching

**Explanation**:
- Original code didn't handle the case where gamma/beta should broadcast to shape (D,)
- Didn't ensure tensors were on the same device or had the same dtype as input
- Fixed version handles scalars, validates shapes, and ensures compatibility
- Added proper default handling (None → default values)

#### Bug 5: Incorrect Final Transformation
**Original**: `gamma_tensor * X_normalized - beta_tensor`
**Fixed**: `gamma * X_normalized + beta`

**Explanation**:
- Batch normalization formula: $\text{BN}(x) = \gamma \cdot \frac{x - \mu}{\sigma} + \beta$
- The beta parameter is a **shift** (additive), not subtractive
- Subtracting beta (`-`) would shift in the wrong direction
- Adding beta (`+`) allows the network to shift the normalized values ✓

### 3. Input Validation Added

**Type Checking**: Ensures input is a PyTorch tensor
**Dimension Checking**: Validates 2D input (batch_size, features)
**Parameter Validation**: Checks epsilon > 0, batch_size ≥ 2
**Shape Validation**: Ensures gamma and beta have compatible shapes
**Device/Dtype Consistency**: Matches tensor properties

### 4. Test Case Verification

**Expected Results for the test case**:
```
Input: [[1,2,3,4],
        [2,3,4,5],
        [3,4,5,6]]

Feature means: [2, 3, 4, 5]
Feature vars:  [2/3, 2/3, 2/3, 2/3] ≈ [0.667, 0.667, 0.667, 0.667]

Normalized output (γ=1, β=0):
[[-1.225, -1.225, -1.225, -1.225],
 [ 0.000,  0.000,  0.000,  0.000],
 [ 1.225,  1.225,  1.225,  1.225]]
```

The corrected implementation produces these mathematically correct results, demonstrating proper understanding of:
- Tensor dimension management
- Broadcasting semantics
- Statistical operations across specified axes
- Parameter validation and error handling

## Related Concepts
- **Layer normalization**: Normalizes across features instead of batch
- **Instance normalization**: Normalizes each sample independently 
- **Group normalization**: Normalizes within feature groups
- **Gradient flow**: How batch norm helps with vanishing/exploding gradients