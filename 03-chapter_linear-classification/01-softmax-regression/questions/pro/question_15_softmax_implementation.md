# Question 15: Implementing Stable Softmax from Scratch

## Question Details
- **Question Number**: 15
- **Question Type**: Coding Exercise (Implementation)
- **Difficulty Level**: Coding (Basic to Medium)
- **Learning Objective**: Students can implement numerically stable softmax function and understand the underlying computational considerations.
- **Estimated Time**: 12 minutes
- **Related Concepts**: Softmax implementation, numerical stability, Python programming, vectorization

## Question Text

Implement a numerically stable softmax function from scratch using only NumPy. Your implementation should handle both single examples and batches, avoid overflow/underflow issues, and include proper error handling.

### Part A: Basic Implementation (6 points)

Complete the following function:

```python
import numpy as np

def stable_softmax(logits, axis=-1):
    """
    Compute numerically stable softmax.
    
    Args:
        logits: numpy array of any shape
        axis: axis along which to compute softmax
    
    Returns:
        numpy array of same shape as logits with softmax probabilities
    """
    # YOUR CODE HERE
    pass
```

### Part B: Testing and Validation (4 points)

Write test cases to validate your implementation:

1. **Test with extreme values**: logits = [1000, 999, 998]
2. **Test with negative values**: logits = [-1000, -999, -998]
3. **Test with batch processing**: 2D array with multiple examples
4. **Test mathematical properties**: outputs sum to 1, non-negative
5. **Compare with naive implementation**: show your version doesn't overflow

### Requirements

- Use **only NumPy** (no PyTorch/TensorFlow)
- Handle **arbitrary input shapes**
- Ensure **numerical stability** for extreme inputs
- Include **comprehensive test cases**
- Add **documentation** and **error checking**

## Expected Solution

### Part A: Stable Softmax Implementation

```python
import numpy as np

def stable_softmax(logits, axis=-1):
    """
    Compute numerically stable softmax.
    
    Args:
        logits: numpy array of any shape
        axis: axis along which to compute softmax
        
    Returns:
        numpy array of same shape as logits with softmax probabilities
        
    Raises:
        ValueError: if logits is not a numpy array or has invalid shape
    """
    # Input validation
    if not isinstance(logits, np.ndarray):
        raise ValueError("logits must be a numpy array")
    
    if logits.size == 0:
        raise ValueError("logits cannot be empty")
    
    # Convert to float to avoid integer overflow
    logits = logits.astype(np.float64)
    
    # Numerical stability: subtract max along the specified axis
    # keepdims=True preserves the dimension for broadcasting
    max_logits = np.max(logits, axis=axis, keepdims=True)
    shifted_logits = logits - max_logits
    
    # Compute exponentials (now safe from overflow)
    exp_logits = np.exp(shifted_logits)
    
    # Compute normalization factor
    sum_exp = np.sum(exp_logits, axis=axis, keepdims=True)
    
    # Avoid division by zero (though this shouldn't happen with exponentials)
    if np.any(sum_exp == 0):
        raise ValueError("Zero sum in softmax computation")
    
    # Compute softmax probabilities
    probabilities = exp_logits / sum_exp
    
    return probabilities


def naive_softmax(logits, axis=-1):
    """
    Naive softmax implementation for comparison (prone to overflow).
    """
    exp_logits = np.exp(logits)
    sum_exp = np.sum(exp_logits, axis=axis, keepdims=True)
    return exp_logits / sum_exp
```

### Part B: Comprehensive Test Suite

```python
def test_stable_softmax():
    """
    Comprehensive test suite for stable softmax implementation.
    """
    print("Testing Stable Softmax Implementation")
    print("=" * 40)
    
    # Test 1: Extreme positive values
    print("\nTest 1: Extreme positive values")
    logits_extreme_pos = np.array([1000, 999, 998])
    
    try:
        result_stable = stable_softmax(logits_extreme_pos)
        print(f"Stable result: {result_stable}")
        print(f"Sum: {np.sum(result_stable):.6f}")
        
        # This should fail or give inf/nan
        result_naive = naive_softmax(logits_extreme_pos)
        print(f"Naive result: {result_naive}")
        print(f"Contains inf/nan: {np.any(np.isinf(result_naive)) or np.any(np.isnan(result_naive))}")
        
    except Exception as e:
        print(f"Error in naive implementation: {e}")
    
    # Test 2: Extreme negative values
    print("\nTest 2: Extreme negative values")
    logits_extreme_neg = np.array([-1000, -999, -998])
    
    result_stable = stable_softmax(logits_extreme_neg)
    print(f"Stable result: {result_stable}")
    print(f"Sum: {np.sum(result_stable):.6f}")
    
    # Test 3: Normal values
    print("\nTest 3: Normal values")
    logits_normal = np.array([2.0, 1.0, 0.1])
    
    result_stable = stable_softmax(logits_normal)
    result_naive = naive_softmax(logits_normal)
    
    print(f"Stable result: {result_stable}")
    print(f"Naive result: {result_naive}")
    print(f"Results match: {np.allclose(result_stable, result_naive)}")
    
    # Test 4: Batch processing (2D array)
    print("\nTest 4: Batch processing")
    logits_batch = np.array([
        [2.0, 1.0, 0.1],
        [1000, 999, 998],
        [-1000, -999, -998]
    ])
    
    result_batch = stable_softmax(logits_batch, axis=1)
    print(f"Batch shape: {result_batch.shape}")
    print(f"Batch results:")
    for i, row in enumerate(result_batch):
        print(f"  Row {i}: {row}, sum: {np.sum(row):.6f}")
    
    # Test 5: Mathematical properties
    print("\nTest 5: Mathematical properties")
    test_logits = np.random.randn(10, 5)
    result = stable_softmax(test_logits, axis=1)
    
    # Check non-negativity
    all_non_negative = np.all(result >= 0)
    print(f"All values non-negative: {all_non_negative}")
    
    # Check normalization
    sums = np.sum(result, axis=1)
    all_normalized = np.allclose(sums, 1.0)
    print(f"All rows sum to 1: {all_normalized}")
    print(f"Sum range: [{np.min(sums):.6f}, {np.max(sums):.6f}]")
    
    # Test 6: Edge cases
    print("\nTest 6: Edge cases")
    
    # Single value
    single_value = np.array([5.0])
    result_single = stable_softmax(single_value)
    print(f"Single value [5.0] -> {result_single}")
    
    # Identical values
    identical = np.array([2.0, 2.0, 2.0])
    result_identical = stable_softmax(identical)
    print(f"Identical values [2.0, 2.0, 2.0] -> {result_identical}")
    
    # Test 7: Different axes
    print("\nTest 7: Different axes")
    logits_3d = np.random.randn(2, 3, 4)
    
    result_axis0 = stable_softmax(logits_3d, axis=0)
    result_axis1 = stable_softmax(logits_3d, axis=1)
    result_axis2 = stable_softmax(logits_3d, axis=2)
    
    print(f"Original shape: {logits_3d.shape}")
    print(f"Axis 0 - sum along first axis: {np.sum(result_axis0, axis=0)[0, 0]:.6f}")
    print(f"Axis 1 - sum along second axis: {np.sum(result_axis1, axis=1)[0, 0]:.6f}")
    print(f"Axis 2 - sum along third axis: {np.sum(result_axis2, axis=2)[0, 0]:.6f}")
    
    # Test 8: Error handling
    print("\nTest 8: Error handling")
    
    try:
        stable_softmax("not an array")
        print("ERROR: Should have raised ValueError for string input")
    except ValueError as e:
        print(f"Correctly caught error: {e}")
    
    try:
        stable_softmax(np.array([]))
        print("ERROR: Should have raised ValueError for empty array")
    except ValueError as e:
        print(f"Correctly caught error: {e}")
    
    print("\n" + "=" * 40)
    print("All tests completed!")


# Additional utility functions for demonstration
def compare_implementations():
    """
    Compare stable vs naive implementations across different input ranges.
    """
    print("\nComparison: Stable vs Naive Softmax")
    print("=" * 40)
    
    test_cases = [
        ("Small values", np.array([0.1, 0.2, 0.3])),
        ("Medium values", np.array([1, 2, 3])),
        ("Large values", np.array([10, 20, 30])),
        ("Very large values", np.array([100, 200, 300])),
        ("Extreme values", np.array([500, 600, 700])),
    ]
    
    for name, logits in test_cases:
        print(f"\n{name}: {logits}")
        
        # Stable implementation
        stable_result = stable_softmax(logits)
        stable_valid = not (np.any(np.isinf(stable_result)) or np.any(np.isnan(stable_result)))
        
        # Naive implementation
        try:
            naive_result = naive_softmax(logits)
            naive_valid = not (np.any(np.isinf(naive_result)) or np.any(np.isnan(naive_result)))
            results_match = np.allclose(stable_result, naive_result) if naive_valid else False
        except:
            naive_result = np.array([np.inf, np.inf, np.inf])
            naive_valid = False
            results_match = False
        
        print(f"  Stable: {stable_result} (valid: {stable_valid})")
        print(f"  Naive:  {naive_result} (valid: {naive_valid})")
        print(f"  Match:  {results_match}")


# Performance comparison function
def performance_comparison():
    """
    Compare performance of stable vs naive implementations.
    """
    import time
    
    print("\nPerformance Comparison")
    print("=" * 40)
    
    # Generate test data
    batch_sizes = [100, 1000, 10000]
    num_classes = 1000
    
    for batch_size in batch_sizes:
        logits = np.random.randn(batch_size, num_classes)
        
        # Time stable implementation
        start_time = time.time()
        for _ in range(10):
            _ = stable_softmax(logits, axis=1)
        stable_time = (time.time() - start_time) / 10
        
        # Time naive implementation (for smaller batches only)
        if batch_size <= 1000:  # Avoid overflow issues
            start_time = time.time()
            for _ in range(10):
                _ = naive_softmax(logits, axis=1)
            naive_time = (time.time() - start_time) / 10
            speedup = naive_time / stable_time
        else:
            naive_time = float('inf')
            speedup = 0
        
        print(f"Batch size {batch_size}:")
        print(f"  Stable: {stable_time:.4f}s")
        print(f"  Naive:  {naive_time:.4f}s")
        print(f"  Speedup: {speedup:.2f}x" if speedup > 0 else "  Speedup: N/A (overflow)")


if __name__ == "__main__":
    # Run all tests
    test_stable_softmax()
    compare_implementations()
    performance_comparison()
```

## Detailed Explanation

### Implementation Key Points

#### 1. Numerical Stability Technique

**Max Subtraction**:
- **Subtract maximum**: Prevents exp(large_number) overflow
- **Preserves ratios**: softmax(x) = softmax(x - c) for any constant c
- **Mathematical proof**: 
  ```
  softmax(x_i - max) = exp(x_i - max) / sum(exp(x_j - max))
                     = exp(x_i)/exp(max) / (sum(exp(x_j))/exp(max))
                     = exp(x_i) / sum(exp(x_j))
                     = softmax(x_i)
  ```

#### 2. Vectorization Considerations

**Axis Parameter**:
- **Flexibility**: Handle multi-dimensional arrays
- **Broadcasting**: Proper dimension handling with keepdims=True
- **Efficiency**: Vectorized operations across batches

**Memory Efficiency**:
- **In-place operations**: Minimize intermediate arrays
- **Float64 precision**: Avoid precision loss in critical computations

#### 3. Error Handling

**Input Validation**:
- **Type checking**: Ensure numpy array input
- **Empty array**: Handle edge case gracefully
- **Shape validation**: Verify meaningful dimensions

**Numerical Issues**:
- **Zero division**: Though rare with exponentials, include safeguards
- **Infinite values**: Detection and handling of problematic inputs

### Testing Strategy

#### 1. Extreme Value Testing

**Purpose**: Verify numerical stability
- **Large positive**: Test overflow prevention
- **Large negative**: Test underflow handling
- **Comparison**: Show naive implementation fails

#### 2. Mathematical Property Verification

**Probability Distribution**:
- **Non-negativity**: All outputs ≥ 0
- **Normalization**: Sum equals 1
- **Range**: All outputs ∈ [0, 1]

#### 3. Batch Processing Validation

**Multi-dimensional Arrays**:
- **Different shapes**: 1D, 2D, 3D arrays
- **Different axes**: Softmax along various dimensions
- **Consistency**: Results independent of batch size

### Performance Analysis

#### 1. Computational Complexity

**Time Complexity**: O(n) where n is array size
- **Max operation**: O(n)
- **Element-wise operations**: O(n)
- **Sum operation**: O(n)
- **Overall**: Linear in input size

**Space Complexity**: O(n)
- **Intermediate arrays**: Same size as input
- **In-place optimizations**: Possible for memory-constrained scenarios

#### 2. Comparison with Framework Implementations

**PyTorch/TensorFlow**:
- **Similar approach**: Use log-sum-exp trick
- **Optimizations**: Hardware-specific implementations
- **Gradients**: Automatic differentiation support

### Real-World Applications

#### 1. Deep Learning Integration

**Neural Network Outputs**:
- **Final layer**: Classification probability computation
- **Attention mechanisms**: Attention weight normalization
- **Temperature scaling**: Model calibration

#### 2. Production Considerations

**Scalability**:
- **Batch processing**: Efficient handling of multiple examples
- **Memory usage**: Consideration for large-scale deployment
- **Numerical precision**: Balance between speed and accuracy

### Common Mistakes and Debugging

#### 1. Implementation Errors

**Axis Confusion**:
- **Wrong dimension**: Normalizing along incorrect axis
- **Broadcasting issues**: Dimension mismatch in operations
- **Shape preservation**: Losing or gaining dimensions unexpectedly

#### 2. Numerical Issues

**Precision Loss**:
- **Integer inputs**: Convert to float before computation
- **Single precision**: Consider double precision for critical applications
- **Gradient computation**: Numerical stability affects derivatives

### Extension Opportunities

#### 1. Advanced Features

**Temperature Scaling**:
```python
def temperature_softmax(logits, temperature=1.0, axis=-1):
    scaled_logits = logits / temperature
    return stable_softmax(scaled_logits, axis=axis)
```

**Log-Softmax**:
```python
def log_softmax(logits, axis=-1):
    max_logits = np.max(logits, axis=axis, keepdims=True)
    shifted_logits = logits - max_logits
    log_sum_exp = np.log(np.sum(np.exp(shifted_logits), axis=axis, keepdims=True))
    return shifted_logits - log_sum_exp
```

#### 2. Optimization Techniques

**SIMD Operations**:
- **Vectorization**: Leverage CPU vector instructions
- **Memory alignment**: Optimize cache usage
- **Parallel processing**: Multi-threading for large arrays

**Reference**: This implementation directly addresses the numerical stability concerns mentioned in the chapter while providing comprehensive testing and real-world applicability.