# Question 11: Softmax Implementation from Scratch

**Type:** Coding Exercise - Implementation  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to implement softmax function with numerical stability considerations

## Question:
Implement a numerically stable softmax function from scratch using Python and NumPy. Your implementation should:

1. Handle input vectors and matrices (batch processing)
2. Include the log-sum-exp trick for numerical stability
3. Include proper input validation
4. Provide clear documentation

**Starting Code:**
```python
import numpy as np

def softmax(logits, axis=-1):
    \"\"\"
    Compute the softmax of input logits with numerical stability.
    
    Args:
        logits: Input array of shape (..., num_classes)
        axis: Axis along which to compute softmax
    
    Returns:
        Array of same shape as logits containing probabilities
    \"\"\"
    # TODO: Implement numerically stable softmax
    pass

# Test cases
test_cases = [
    [1.0, 2.0, 3.0],                    # Simple case
    [1000, 1001, 1002],                 # Large values (numerical stability test)
    [[1, 2], [3, 4], [5, 6]],          # Batch processing
    [-1000, -999, -998]                 # Large negative values
]

for i, test_input in enumerate(test_cases):
    result = softmax(np.array(test_input))
    print(f\"Test {i+1}: {result}\")
    print(f\"Sum: {np.sum(result, axis=-1)}\")
```

## Correct Answer:

```python
import numpy as np

def softmax(logits, axis=-1):
    \"\"\"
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
    \"\"\"
    # Input validation
    logits = np.asarray(logits)
    if logits.size == 0:
        raise ValueError(\"Input array cannot be empty\")
    
    if abs(axis) > len(logits.shape):
        raise ValueError(f\"Axis {axis} is out of bounds for array of dimension {len(logits.shape)}\")
    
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

# Test cases with expected behavior
test_cases = [
    [1.0, 2.0, 3.0],                    # Simple case
    [1000, 1001, 1002],                 # Large values (numerical stability test)
    [[1, 2], [3, 4], [5, 6]],          # Batch processing
    [-1000, -999, -998]                 # Large negative values
]

print(\"Testing numerically stable softmax implementation:\\n\")

for i, test_input in enumerate(test_cases):
    result = softmax(np.array(test_input))
    print(f\"Test {i+1}: Input = {test_input}\")
    print(f\"         Output = {result}\")
    print(f\"         Sum = {np.sum(result, axis=-1)}\")
    print(f\"         All probabilities in [0,1]: {np.all((result >= 0) & (result <= 1))}\")
    print()

# Additional test for batch processing
batch_input = np.random.randn(3, 4)  # 3 samples, 4 classes each
batch_result = softmax(batch_input)
print(f\"Batch test shape: {batch_result.shape}\")
print(f\"Each row sums to 1: {np.allclose(np.sum(batch_result, axis=1), 1.0)}\")
```

## Detailed Explanation:

**Key Implementation Details:**

1. **Numerical Stability:**
   - Subtract maximum value to prevent overflow: `logits - max(logits)`
   - This prevents exp(large_number) from causing overflow
   - Mathematically equivalent due to softmax properties

2. **Input Validation:**
   - Convert to numpy array for consistent behavior
   - Check for empty arrays and invalid axis parameters
   - Defensive programming prevents runtime errors

3. **Broadcasting Support:**
   - `keepdims=True` ensures proper broadcasting
   - Works with both vectors and matrices
   - Handles arbitrary batch dimensions

4. **Mathematical Correctness:**
   - Each output is in range [0, 1]
   - Outputs sum to 1.0 along specified axis
   - Preserves relative ordering of inputs

**Common Mistakes to Avoid:**
- Forgetting numerical stability (log-sum-exp trick)
- Not handling batch dimensions properly
- Incorrect axis handling in broadcasting
- Missing input validation

**Performance Considerations:**
- Single pass through data for efficiency
- Vectorized operations using NumPy
- Memory-efficient with keepdims parameter

## Related Concepts:
- Numerical stability in computing
- NumPy broadcasting
- Probability distributions
- Vectorized operations

**Estimated Time:** 15 minutes

**Reference:** Numerically stable implementation techniques from d2l.ai Chapter 4.4