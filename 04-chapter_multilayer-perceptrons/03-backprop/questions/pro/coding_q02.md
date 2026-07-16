# Coding Question 2: Backpropagation Implementation (Medium)

**Difficulty Level:** Medium  
**Learning Objective:** Students will be able to implement the backward pass for a custom neural network layer by applying the chain rule of calculus and computing gradients with respect to inputs, weights, and biases  
**Format:** Continue Coding  
**Estimated Time:** 12-15 minutes

## Question

You are implementing a custom linear layer from scratch to understand backpropagation. The forward pass is already implemented. **Complete the backward pass implementation** by filling in the missing code sections.

> **Convention:** The test harness uses `loss = y.sum()` (sum reduction, not mean), so `grad_output` arriving at `backward` already contains the full gradient without any `1/batch_size` scaling. Do **not** divide `dW` or `db` by `batch_size` in your implementation.

```python
import torch
import numpy as np

class CustomLinearLayer:
    def __init__(self, input_size, output_size):
        # Initialize weights with Xavier initialization
        self.W = torch.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        self.b = torch.zeros(output_size)
        
        # Gradients (to be computed in backward pass)
        self.dW = None
        self.db = None
        
        # Cache for backward pass
        self.input_cache = None
    
    def forward(self, x):
        """
        Forward pass: y = xW + b
        Args:
            x: Input tensor of shape (batch_size, input_size)
        Returns:
            y: Output tensor of shape (batch_size, output_size)
        """
        self.input_cache = x.clone()  # Cache input for backward pass
        return torch.matmul(x, self.W) + self.b
    
    def backward(self, grad_output):
        """
        Backward pass: Compute gradients using chain rule
        Args:
            grad_output: Gradient of loss w.r.t. output (batch_size, output_size)
        Returns:
            grad_input: Gradient of loss w.r.t. input (batch_size, input_size)
        """
        batch_size = grad_output.shape[0]
        
        # TODO 1: Compute gradient w.r.t. weights (dW)
        # Hint: Use the relationship dL/dW = input^T * grad_output
        # Your code here:
        self.dW = _______________
        
        # TODO 2: Compute gradient w.r.t. bias (db)
        # Hint: Sum grad_output over the batch dimension
        # Your code here:
        self.db = _______________
        
        # TODO 3: Compute gradient w.r.t. input (grad_input)
        # Hint: Use the relationship dL/dx = grad_output * W^T
        # Your code here:
        grad_input = _______________
        
        return grad_input

# Test implementation
def test_custom_layer():
    # Create layer and test data
    layer = CustomLinearLayer(4, 3)
    x = torch.randn(2, 4, requires_grad=True)
    
    # Forward pass
    y = layer.forward(x)
    
    # Simulate loss (sum of all outputs; reduction='sum' so dL/dy = 1 for each element,
    # i.e., no division by batch_size in the gradient formulas)
    loss = y.sum()
    
    # Create gradient for backward pass
    grad_output = torch.ones_like(y)
    
    # Your backward pass
    grad_input = layer.backward(grad_output)
    
    # Verify shapes
    print(f"dW shape: {layer.dW.shape} (should be [4, 3])")
    print(f"db shape: {layer.db.shape} (should be [3])")
    print(f"grad_input shape: {grad_input.shape} (should be [2, 4])")
    
    # TODO 4: Add a numerical gradient check to verify correctness
    # Hint: Compare your analytical gradients with numerical gradients
    # Your code here:
    def numerical_gradient_check():
        # Fill in numerical gradient checking code
        pass

# Run the test
test_custom_layer()
```

## Answer

```python
import torch
import numpy as np

class CustomLinearLayer:
    def __init__(self, input_size, output_size):
        # Initialize weights with Xavier initialization
        self.W = torch.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        self.b = torch.zeros(output_size)
        
        # Gradients (to be computed in backward pass)
        self.dW = None
        self.db = None
        
        # Cache for backward pass
        self.input_cache = None
    
    def forward(self, x):
        """Forward pass: y = xW + b"""
        self.input_cache = x.clone()  # Cache input for backward pass
        return torch.matmul(x, self.W) + self.b
    
    def backward(self, grad_output):
        """Backward pass: Compute gradients using chain rule"""
        batch_size = grad_output.shape[0]
        
        # Solution 1: Compute gradient w.r.t. weights (dW)
        self.dW = torch.matmul(self.input_cache.T, grad_output)
        
        # Solution 2: Compute gradient w.r.t. bias (db)
        self.db = torch.sum(grad_output, dim=0)
        
        # Solution 3: Compute gradient w.r.t. input (grad_input)
        grad_input = torch.matmul(grad_output, self.W.T)
        
        return grad_input

# Complete test implementation
def test_custom_layer():
    layer = CustomLinearLayer(4, 3)
    x = torch.randn(2, 4, requires_grad=True)
    
    # Forward and backward pass
    y = layer.forward(x)
    loss = y.sum()
    grad_output = torch.ones_like(y)
    grad_input = layer.backward(grad_output)
    
    # Verify shapes
    print(f"dW shape: {layer.dW.shape} (should be [4, 3])")
    print(f"db shape: {layer.db.shape} (should be [3])")
    print(f"grad_input shape: {grad_input.shape} (should be [2, 4])")
    
    # Solution 4: Numerical gradient check
    def numerical_gradient_check():
        # Use eps=1e-5 (float32 safe) and no_grad + detached x to avoid
        # autograd interference when in-place modifying layer.W
        eps = 1e-5
        x_det = x.detach()
        
        # Check weight gradients
        with torch.no_grad():
            for i in range(layer.W.shape[0]):
                for j in range(layer.W.shape[1]):
                    # Perturb weight
                    layer.W[i, j] += eps
                    loss_plus = layer.forward(x_det).sum()
                    
                    layer.W[i, j] -= 2 * eps
                    loss_minus = layer.forward(x_det).sum()
                    
                    # Restore original weight
                    layer.W[i, j] += eps
                    
                    # Numerical gradient
                    numerical_grad = (loss_plus - loss_minus) / (2 * eps)
                    analytical_grad = layer.dW[i, j]
                    
                    # Check if close
                    diff = abs(numerical_grad - analytical_grad)
                    print(f"Weight [{i},{j}]: Numerical={numerical_grad:.6f}, "
                          f"Analytical={analytical_grad:.6f}, Diff={diff:.8f}")
    
    numerical_gradient_check()

test_custom_layer()
```

## Explanation

**Solution 1 - Weight Gradients (dW):**
- **Mathematical Derivation:** For y = xW + b, ∂L/∂W = x^T * ∂L/∂y
- **Implementation:** `torch.matmul(self.input_cache.T, grad_output)`
- **Shape Analysis:** (4,2) × (2,3) = (4,3) ✓

**Solution 2 - Bias Gradients (db):**
- **Mathematical Derivation:** For y = xW + b, ∂L/∂b = sum(∂L/∂y) over batch
- **Implementation:** `torch.sum(grad_output, dim=0)`
- **Reason:** Bias is added to each sample in the batch, so gradients accumulate

**Solution 3 - Input Gradients (grad_input):**
- **Mathematical Derivation:** ∂L/∂x = ∂L/∂y * W^T (chain rule)
- **Implementation:** `torch.matmul(grad_output, self.W.T)`
- **Shape Analysis:** (2,3) × (3,4) = (2,4) ✓

**Solution 4 - Numerical Gradient Check:**
- **Purpose:** Verify analytical gradients against numerical approximation
- **Method:** Finite difference: f'(x) ≈ [f(x+ε) - f(x-ε)] / (2ε)
- **Importance:** Essential debugging tool for custom gradient implementations

## Related Concepts

- Chain rule in multivariable calculus
- Matrix multiplication and transpose operations
- Gradient accumulation across batch dimensions
- Numerical gradient checking and debugging
- Backpropagation algorithm foundations