# Question 12: Practical Autograd Implementation and Debugging

## Question Details
- **Question Type**: Coding Exercise with Analysis
- **Difficulty Level**: Medium-Hard (Coding)
- **Learning Objective**: Students will implement autograd functionality, debug gradient computation issues, and verify their implementation through testing
- **Estimated Time**: 30 minutes (Parts A and B); allow additional time if attempting Part C

**Scope note:** Part C draws on material beyond this chapter (gradient checkpointing via `torch.utils.checkpoint` and mixed-precision training via `torch.autocast`). Parts A and B are within chapter scope; Part C is intended as optional bonus work.

## Question

**Part A: Code Implementation (15 minutes)**

You need to implement a custom function for computing the gradient of a complex mathematical expression. Complete the following PyTorch code:

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

def custom_function(x):
    """
    Implement: f(x) = (log(x^2) * sin(x)) + x^(-1)
    where x is a tensor of shape (n,)
    """
    # TODO: Implement the function
    # Handle potential numerical issues (x near zero, negative values)
    pass

def analytical_gradient(x):
    """
    Compute the analytical gradient of f(x)
    df/dx = (2*sin(x)/x + log(x^2)*cos(x)) - x^(-2)
    """
    # TODO: Implement the analytical gradient
    pass

def verify_gradient(x_values, tolerance=1e-5):
    """
    Verify autograd gradient against analytical gradient
    """
    # TODO: Compare autograd vs analytical gradients
    pass

# Test your implementation
if __name__ == "__main__":
    # Test with various input values
    x_test = torch.tensor([0.5, 1.0, 2.0, 3.0], requires_grad=True)
    
    # TODO: Test your functions and print results
```

**Part B: Debugging Challenge (10 minutes)**

A student's implementation produces incorrect gradients. Debug this code and explain the issues:

```python
def buggy_implementation(x):
    # Student's attempt
    x_detached = x.detach()  # Issue 1?
    log_term = torch.log(x_detached ** 2)
    sin_term = torch.sin(x)
    inverse_term = 1.0 / x_detached  # Issue 2?
    result = log_term * sin_term + inverse_term
    return result

# This produces zero gradients - why?
x = torch.tensor([1.0, 2.0], requires_grad=True)
y = buggy_implementation(x)
loss = y.sum()
loss.backward()
print(x.grad)  # tensor([ 0.0000, -0.5769]) - Wrong!
```

**Part C: Advanced Analysis (optional bonus)**

Extend your implementation to handle:
1. Batch processing (multiple samples)
2. Gradient checkpointing for memory efficiency
3. Mixed precision computation

## Answer

### **Part A: Code Implementation**

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

def custom_function(x):
    """
    Implement: f(x) = (log(x^2) * sin(x)) + x^(-1)
    """
    # Handle numerical stability
    x_clamped = torch.clamp(torch.abs(x), min=1e-7)  # Avoid log(0) and division by 0
    
    # Compute log(x^2) = 2*log(|x|)
    log_term = 2 * torch.log(x_clamped)
    
    # Compute sin(x) (use original x to preserve sign information)
    sin_term = torch.sin(x)
    
    # Compute x^(-1), using clamped values to avoid division by zero
    inverse_term = 1.0 / x_clamped
    
    # Combine terms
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
    
    # First term: sign(x)*2*sin(x)/|x|
    term1 = sign_x * 2 * torch.sin(x) / x_clamped
    
    # Second term: log(x^2)*cos(x) = 2*log(|x|)*cos(x)
    term2 = 2 * torch.log(x_clamped) * torch.cos(x)
    
    # Third term: sign(x)*(-1/|x|^2)
    term3 = sign_x * (-1.0 / (x_clamped ** 2))
    
    return term1 + term2 + term3

def verify_gradient(x_values, tolerance=1e-5):
    """
    Verify autograd gradient against analytical gradient
    """
    x_values.requires_grad_(True)
    
    # Compute function and autograd gradient
    y = custom_function(x_values)
    loss = y.sum()  # Sum for scalar loss
    loss.backward()
    
    autograd_gradient = x_values.grad.clone()
    
    # Compute analytical gradient
    with torch.no_grad():
        analytical_grad = analytical_gradient(x_values.detach())
    
    # Compare gradients
    max_error = torch.abs(autograd_gradient - analytical_grad).max().item()
    
    print(f"Autograd gradient: {autograd_gradient}")
    print(f"Analytical gradient: {analytical_grad}")
    print(f"Maximum error: {max_error:.2e}")
    print(f"Verification {'PASSED' if max_error < tolerance else 'FAILED'}")
    
    return max_error < tolerance

# Test implementation
if __name__ == "__main__":
    # Test with various input values
    x_test = torch.tensor([0.5, 1.0, 2.0, 3.0], requires_grad=True)
    
    print("Testing custom function:")
    y = custom_function(x_test)
    print(f"Function values: {y}")
    
    print("\nVerifying gradients:")
    verify_gradient(x_test)
    
    # Test edge cases
    print("\nTesting edge cases:")
    x_edge = torch.tensor([0.01, 10.0, -1.0, -0.1], requires_grad=True)
    verify_gradient(x_edge, tolerance=1e-4)  # Looser tolerance for edge cases
```

### **Part B: Debugging Challenge**

**Issues Identified**:

1. **Issue 1**: `x_detached = x.detach()` breaks the computational graph for `log_term` and `inverse_term`
   - `detach()` removes the tensor from gradient computation
   - Operations on `x_detached` don't contribute to gradients for those terms

2. **Issue 2**: Using `x_detached` in `inverse_term` computation
   - This term becomes a constant with respect to the original `x`
   - No gradients flow through this path
   - However, `sin_term = torch.sin(x)` still uses the original `x`, so partial gradients **do** flow through `log_term * sin_term` when `log_term != 0` (e.g., for x=2: gradient ≈ -0.5769); only when `log_term == 0` (e.g., x=1: log(1²)=0) does that term contribute zero gradient

**Corrected Implementation**:
```python
def corrected_implementation(x):
    # Keep all operations on the original tensor to maintain gradient flow
    x_safe = torch.clamp(torch.abs(x), min=1e-7)  # Use original x
    
    log_term = torch.log(x_safe ** 2)
    sin_term = torch.sin(x)  # Original x for sin
    inverse_term = 1.0 / x_safe  # Still connected to gradient graph
    
    result = log_term * sin_term + inverse_term
    return result

# Test the corrected version
x = torch.tensor([1.0, 2.0], requires_grad=True)
y = corrected_implementation(x)
loss = y.sum()
loss.backward()
print(f"Corrected gradients: {x.grad}")  # Now non-zero!
```

**Key Learning Points**:
- **Never detach** intermediate computations unless specifically intended
- Always trace the gradient flow path to ensure connectivity
- Use `torch.clamp()` instead of detaching for numerical stability

### **Part C: Advanced Analysis**

```python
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
            # Use gradient checkpointing to save memory
            return torch.utils.checkpoint.checkpoint(self._core_computation, x)
        else:
            return self._core_computation(x)
    
    def _core_computation(self, x):
        # Handle batch dimensions: x.shape = (batch_size, feature_dim)
        x_safe = torch.clamp(torch.abs(x), min=1e-7)
        
        # Vectorized operations work across batch dimension
        log_term = 2 * torch.log(x_safe)
        sin_term = torch.sin(x)
        inverse_term = 1.0 / x_safe
        
        return log_term * sin_term + inverse_term

# Example usage with batches
batch_size, feature_dim = 32, 10
x_batch = torch.randn(batch_size, feature_dim, requires_grad=True)

# Standard computation
model_standard = AdvancedCustomFunction()
y_standard = model_standard(x_batch)
loss_standard = y_standard.sum()

# With gradient checkpointing (saves memory)
model_checkpoint = AdvancedCustomFunction(use_checkpointing=True)
y_checkpoint = model_checkpoint(x_batch)
loss_checkpoint = y_checkpoint.sum()

# With mixed precision (faster on modern GPUs)
if torch.cuda.is_available():
    x_gpu = x_batch.cuda()
    model_mixed = AdvancedCustomFunction(use_mixed_precision=True).cuda()
    y_mixed = model_mixed(x_gpu)
    loss_mixed = y_mixed.sum()

print("Advanced implementations completed successfully!")
```

## Expected Skills Demonstrated

**Excellent Performance**:
- Correctly implements all functions with proper numerical stability
- Identifies and fixes all bugs with clear explanations
- Successfully implements advanced features
- Shows understanding of gradient flow and computational graphs

**Good Performance**:
- Implements basic functions correctly
- Identifies most bugs with reasonable explanations
- Attempts advanced features with partial success

**Needs Improvement**:
- Basic implementation has errors or numerical issues
- Fails to identify debugging issues
- Limited understanding of gradient flow concepts

## Related Concepts
- Numerical stability in deep learning
- Gradient flow and computational graphs
- Memory optimization techniques
- Mixed precision training
- Gradient checkpointing
- Debugging strategies for autograd

## Reference Material
Based on d2l.ai Chapter: Automatic Differentiation + Advanced PyTorch Techniques
