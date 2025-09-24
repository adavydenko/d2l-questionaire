# Question 15

**Type:** Coding Implementation and Analysis  
**Difficulty Level:** Medium to Hard  
**Learning Objective:** Implement and analyze the numerical stability improvements in softmax computation

## Question Text

**Scenario:** You need to implement a numerically stable version of softmax and cross-entropy loss from scratch to demonstrate the LogSumExp trick's effectiveness.

**Your Task:**

**Part A:** Implement both a "naive" and "stable" version of softmax computation.  
**Part B:** Implement both versions of cross-entropy loss.  
**Part C:** Write a comprehensive test that demonstrates the numerical stability differences.  
**Part D:** Analyze the results and explain when each version fails and why.

**Requirements:**
- Use PyTorch tensors but implement the core logic manually
- Test with edge cases that trigger numerical instability
- Provide detailed comments explaining the mathematical concepts
- Include performance comparison

## Correct Answer

**Part A: Softmax Implementations**

```python
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

class SoftmaxComparison:
    """Compare naive vs stable softmax implementations"""
    
    @staticmethod
    def naive_softmax(logits):
        """
        Naive softmax implementation - prone to overflow/underflow
        
        Formula: softmax(x_i) = exp(x_i) / sum(exp(x_j) for all j)
        
        Issues:
        - exp(large_number) -> overflow (inf)
        - exp(very_negative) -> underflow (0)
        - Division by sum of zeros -> NaN
        """
        exp_logits = torch.exp(logits)
        sum_exp = torch.sum(exp_logits, dim=-1, keepdim=True)
        probabilities = exp_logits / sum_exp
        return probabilities
    
    @staticmethod
    def stable_softmax(logits):
        """
        Numerically stable softmax using LogSumExp trick
        
        Formula: softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
        
        Stability improvements:
        - Subtracting max ensures all exponents are <= 0
        - Prevents overflow since exp(x - max(x)) <= exp(0) = 1
        - Prevents underflow in the numerator for the maximum element
        """
        # Step 1: Find maximum for numerical stability
        max_logits = torch.max(logits, dim=-1, keepdim=True)[0]
        
        # Step 2: Subtract max to prevent overflow
        shifted_logits = logits - max_logits
        
        # Step 3: Compute softmax on shifted values
        exp_shifted = torch.exp(shifted_logits)
        sum_exp_shifted = torch.sum(exp_shifted, dim=-1, keepdim=True)
        probabilities = exp_shifted / sum_exp_shifted
        
        return probabilities
    
    @staticmethod
    def log_softmax_stable(logits):
        """
        Stable log-softmax computation for cross-entropy
        
        Formula: log_softmax(x_i) = x_i - max(x) - log(sum(exp(x_j - max(x))))
        
        This is the LogSumExp trick in action:
        - Avoids computing probabilities explicitly
        - Directly computes log probabilities
        - Essential for stable cross-entropy computation
        """
        max_logits = torch.max(logits, dim=-1, keepdim=True)[0]
        shifted_logits = logits - max_logits
        
        # LogSumExp: log(sum(exp(x_i)))
        log_sum_exp = torch.log(torch.sum(torch.exp(shifted_logits), dim=-1, keepdim=True))
        
        # log_softmax = x_i - max(x) - log_sum_exp
        log_probabilities = shifted_logits - log_sum_exp
        
        return log_probabilities
```

**Part B: Cross-Entropy Loss Implementations**

```python
class CrossEntropyComparison:
    """Compare naive vs stable cross-entropy implementations"""
    
    @staticmethod
    def naive_cross_entropy(logits, targets):
        """
        Naive cross-entropy: first compute softmax, then take log
        
        Issues:
        - If softmax produces 0 probability, log(0) = -inf
        - If softmax produces very small probability, log(small) is very negative
        - Numerical instability cascades from softmax to log computation
        """
        # Step 1: Compute softmax probabilities (potentially unstable)
        probabilities = SoftmaxComparison.naive_softmax(logits)
        
        # Step 2: Take log of probabilities (risk of log(0))
        log_probabilities = torch.log(probabilities + 1e-15)  # Add small epsilon to avoid log(0)
        
        # Step 3: Compute cross-entropy loss
        batch_size = logits.size(0)
        loss = -log_probabilities[range(batch_size), targets].mean()
        
        return loss
    
    @staticmethod
    def stable_cross_entropy(logits, targets):
        """
        Stable cross-entropy using LogSumExp trick
        
        Benefits:
        - Never explicitly computes probabilities
        - Uses log_softmax directly
        - Avoids log(0) issues entirely
        """
        # Use stable log_softmax computation
        log_probabilities = SoftmaxComparison.log_softmax_stable(logits)
        
        # Extract log probabilities for target classes
        batch_size = logits.size(0)
        loss = -log_probabilities[range(batch_size), targets].mean()
        
        return loss
    
    @staticmethod
    def pytorch_cross_entropy(logits, targets):
        """
        PyTorch built-in implementation for comparison
        Uses highly optimized LogSumExp trick
        """
        return F.cross_entropy(logits, targets)
```

**Part C: Comprehensive Testing**

```python
def test_numerical_stability():
    """
    Test both implementations with edge cases that expose numerical issues
    """
    print("=== NUMERICAL STABILITY TESTING ===")
    
    # Test Case 1: Normal range logits
    print("\nTest 1: Normal range logits [-2, 2]")
    normal_logits = torch.tensor([[-1.0, 0.0, 1.0, 2.0]], dtype=torch.float32)
    targets = torch.tensor([2])
    
    test_single_case(normal_logits, targets, "Normal range")
    
    # Test Case 2: Large positive logits (overflow risk)
    print("\nTest 2: Large positive logits (overflow risk)")
    large_logits = torch.tensor([[50.0, 100.0, 150.0, 200.0]], dtype=torch.float32)
    targets = torch.tensor([1])
    
    test_single_case(large_logits, targets, "Large positive")
    
    # Test Case 3: Large negative logits (underflow risk)
    print("\nTest 3: Large negative logits (underflow risk)")
    negative_logits = torch.tensor([[-200.0, -150.0, -100.0, -50.0]], dtype=torch.float32)
    targets = torch.tensor([3])
    
    test_single_case(negative_logits, targets, "Large negative")
    
    # Test Case 4: Mixed extreme values
    print("\nTest 4: Mixed extreme values")
    mixed_logits = torch.tensor([[-100.0, 0.0, 100.0, -200.0]], dtype=torch.float32)
    targets = torch.tensor([1])
    
    test_single_case(mixed_logits, targets, "Mixed extreme")
    
    # Test Case 5: Batch processing with varying scales
    print("\nTest 5: Batch with varying scales")
    batch_logits = torch.tensor([
        [1.0, 2.0, 3.0],      # Normal scale
        [100.0, 101.0, 102.0], # Large scale
        [-100.0, -99.0, -98.0] # Very negative
    ], dtype=torch.float32)
    batch_targets = torch.tensor([0, 1, 2])
    
    test_single_case(batch_logits, batch_targets, "Batch mixed")

def test_single_case(logits, targets, description):
    """
    Test a single case with both implementations
    """
    print(f"\n--- {description} ---")
    print(f"Input logits: {logits}")
    print(f"Targets: {targets}")
    
    # Test softmax implementations
    try:
        naive_probs = SoftmaxComparison.naive_softmax(logits)
        print(f"Naive softmax: {naive_probs}")
        print(f"Naive softmax sum: {naive_probs.sum(dim=-1)}")
        has_nan_naive = torch.isnan(naive_probs).any()
        has_inf_naive = torch.isinf(naive_probs).any()
        print(f"Naive issues - NaN: {has_nan_naive}, Inf: {has_inf_naive}")
    except Exception as e:
        print(f"Naive softmax failed: {e}")
        naive_probs = None
    
    try:
        stable_probs = SoftmaxComparison.stable_softmax(logits)
        print(f"Stable softmax: {stable_probs}")
        print(f"Stable softmax sum: {stable_probs.sum(dim=-1)}")
        has_nan_stable = torch.isnan(stable_probs).any()
        has_inf_stable = torch.isinf(stable_probs).any()
        print(f"Stable issues - NaN: {has_nan_stable}, Inf: {has_inf_stable}")
    except Exception as e:
        print(f"Stable softmax failed: {e}")
    
    # Test cross-entropy implementations
    try:
        naive_loss = CrossEntropyComparison.naive_cross_entropy(logits, targets)
        print(f"Naive cross-entropy loss: {naive_loss}")
    except Exception as e:
        print(f"Naive cross-entropy failed: {e}")
    
    try:
        stable_loss = CrossEntropyComparison.stable_cross_entropy(logits, targets)
        print(f"Stable cross-entropy loss: {stable_loss}")
    except Exception as e:
        print(f"Stable cross-entropy failed: {e}")
    
    try:
        pytorch_loss = CrossEntropyComparison.pytorch_cross_entropy(logits, targets)
        print(f"PyTorch cross-entropy loss: {pytorch_loss}")
    except Exception as e:
        print(f"PyTorch cross-entropy failed: {e}")

def performance_comparison():
    """
    Compare performance of different implementations
    """
    print("\n=== PERFORMANCE COMPARISON ===")
    
    import time
    
    # Generate test data
    batch_size, num_classes = 1000, 100
    logits = torch.randn(batch_size, num_classes)
    targets = torch.randint(0, num_classes, (batch_size,))
    
    num_runs = 1000
    
    # Test naive implementation
    try:
        start_time = time.time()
        for _ in range(num_runs):
            _ = CrossEntropyComparison.naive_cross_entropy(logits, targets)
        naive_time = time.time() - start_time
        print(f"Naive implementation: {naive_time:.4f} seconds")
    except:
        print("Naive implementation failed on normal data")
    
    # Test stable implementation
    start_time = time.time()
    for _ in range(num_runs):
        _ = CrossEntropyComparison.stable_cross_entropy(logits, targets)
    stable_time = time.time() - start_time
    print(f"Stable implementation: {stable_time:.4f} seconds")
    
    # Test PyTorch implementation
    start_time = time.time()
    for _ in range(num_runs):
        _ = CrossEntropyComparison.pytorch_cross_entropy(logits, targets)
    pytorch_time = time.time() - start_time
    print(f"PyTorch implementation: {pytorch_time:.4f} seconds")

if __name__ == "__main__":
    test_numerical_stability()
    performance_comparison()
```

**Part D: Results Analysis**

## Expected Results and Analysis

### Numerical Stability Results

**Test 1 (Normal range):**
- Both implementations work correctly
- Results should be nearly identical
- No numerical issues expected

**Test 2 (Large positive logits):**
- **Naive softmax FAILS:** exp(200) ≈ 10^87 causes overflow → inf values
- **Stable softmax SUCCEEDS:** LogSumExp trick prevents overflow
- Cross-entropy follows the same pattern

**Test 3 (Large negative logits):**
- **Naive softmax ISSUES:** Very small probabilities, potential underflow
- **Stable softmax SUCCEEDS:** Maintains numerical precision
- Demonstrates underflow protection

**Test 4 (Mixed extreme values):**
- **Naive implementation:** Catastrophic failure with inf and 0 values
- **Stable implementation:** Handles gracefully
- Shows real-world scenario where stability matters

### Performance Analysis

**Expected Performance Ranking:**
1. **PyTorch (fastest):** Highly optimized C++ implementation
2. **Stable implementation:** Python + PyTorch tensors
3. **Naive implementation:** Similar performance when it works

### Mathematical Explanation

**Why Naive Fails:**
```python
# With logits = [100, 200, 300]
exp_values = [exp(100), exp(200), exp(300)]
# exp(300) ≈ 10^130 → overflow to infinity
# Result: [0, 0, inf] → probabilities [NaN, NaN, NaN]
```

**Why Stable Succeeds:**
```python
# With logits = [100, 200, 300]
max_val = 300
shifted = [100-300, 200-300, 300-300] = [-200, -100, 0]
exp_shifted = [exp(-200), exp(-100), exp(0)] = [≈0, ≈0, 1]
# Result: probabilities ≈ [0, 0, 1] (numerically stable)
```

### Key Learning Points

1. **LogSumExp Trick is Essential:** Not just an optimization, but necessary for correctness
2. **Real-world Relevance:** Large logits commonly occur during training
3. **Framework Benefits:** Built-in functions handle edge cases automatically
4. **Debugging Skills:** Understanding numerical issues helps identify problems

### Connection to Course Material

This implementation directly demonstrates:
- The numerical stability discussion in Section 4.5.2
- Why frameworks use LogSumExp trick internally
- The mathematical derivation shown in equations (4.5.1) and (4.5.2)
- Practical importance of using built-in cross-entropy functions

## Estimated Time to Answer
25 minutes

## Related Concepts/Topics
- Numerical analysis in computing
- Floating-point arithmetic limitations
- Software engineering for scientific computing
- Algorithm implementation and optimization
- Mathematical stability analysis