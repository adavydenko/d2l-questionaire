# Question 14: Coding Exercise - Basic Implementation

**Difficulty Level:** Basic to Medium  
**Learning Objective:** Test practical implementation skills and understanding of autograd mechanics  
**Question Type:** Hands-on Programming  
**Estimated Time:** 15-20 minutes  

## Question:
You are implementing a simple automatic differentiation system from scratch to better understand how modern frameworks work internally.

**Part A:** Complete the missing parts in this basic autograd implementation:

```python
import torch
import numpy as np

class SimpleAutograd:
    def __init__(self, data, requires_grad=False):
        self.data = data
        self.grad = None
        self.requires_grad = requires_grad
        self._backward_fn = None
        self._children = []
    
    def __add__(self, other):
        # TODO: Implement addition with gradient tracking
        # Hint: result = self.data + other.data
        # Need to create backward function for addition
        pass
    
    def __mul__(self, other):
        # TODO: Implement multiplication with gradient tracking
        # Hint: d(a*b)/da = b, d(a*b)/db = a
        pass
    
    def backward(self, gradient=None):
        # TODO: Implement backpropagation
        # Hint: Apply chain rule recursively
        pass
    
    def zero_grad(self):
        self.grad = None
```

**Part B:** Use your implementation to compute gradients for the function `y = (x + 2) * (x + 3)` where `x = 1.0`. Show that your result matches PyTorch's computation.

**Part C:** Identify and fix a deliberate bug in this code:

```python
def buggy_gradient_computation():
    x = torch.tensor(2.0, requires_grad=True)
    y = x * x * x  # y = x^3
    y.backward()
    
    # Expected: dy/dx = 3x^2 = 3*4 = 12
    # But this code has a bug
    
    for i in range(3):
        z = x * x * x
        z.backward()
        print(f"Iteration {i}: gradient = {x.grad}")
    
    return x.grad

result = buggy_gradient_computation()
```

**Part D:** Explain what would happen if you tried to run this code, and provide the corrected version:

```python
def mystery_autograd_behavior():
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x * x  # Element-wise: [1, 4, 9]
    
    # NOTE: the line below raises a RuntimeError at runtime.
    # What error occurs and why? Provide two corrected versions.
    y.backward()  # This will raise an error!
    
    return x.grad
```

## Correct Answer:

**Part A - Complete Implementation:**

```python
import torch
import numpy as np

class SimpleAutograd:
    def __init__(self, data, requires_grad=False):
        self.data = data if isinstance(data, (int, float)) else float(data)
        self.grad = None
        self.requires_grad = requires_grad
        self._backward_fn = None
        self._children = []
    
    def __add__(self, other):
        """Addition with gradient tracking"""
        other_val = other.data if isinstance(other, SimpleAutograd) else other
        result = SimpleAutograd(self.data + other_val, 
                              requires_grad=self.requires_grad or 
                              (isinstance(other, SimpleAutograd) and other.requires_grad))
        
        # Store references to operands for backpropagation
        if result.requires_grad:
            result._children = [self]
            if isinstance(other, SimpleAutograd):
                result._children.append(other)
            
            def backward_fn(grad):
                # d(a + b)/da = 1, d(a + b)/db = 1
                if self.requires_grad:
                    if self.grad is None:
                        self.grad = 0.0
                    self.grad += grad
                
                if isinstance(other, SimpleAutograd) and other.requires_grad:
                    if other.grad is None:
                        other.grad = 0.0
                    other.grad += grad
            
            result._backward_fn = backward_fn
        
        return result
    
    def __mul__(self, other):
        """Multiplication with gradient tracking"""
        other_val = other.data if isinstance(other, SimpleAutograd) else other
        result = SimpleAutograd(self.data * other_val,
                              requires_grad=self.requires_grad or 
                              (isinstance(other, SimpleAutograd) and other.requires_grad))
        
        if result.requires_grad:
            result._children = [self]
            if isinstance(other, SimpleAutograd):
                result._children.append(other)
            
            def backward_fn(grad):
                # d(a * b)/da = b, d(a * b)/db = a
                if self.requires_grad:
                    if self.grad is None:
                        self.grad = 0.0
                    self.grad += grad * other_val
                
                if isinstance(other, SimpleAutograd) and other.requires_grad:
                    if other.grad is None:
                        other.grad = 0.0
                    other.grad += grad * self.data
            
            result._backward_fn = backward_fn
        
        return result
    
    def backward(self, gradient=None):
        """Backpropagation implementation"""
        if gradient is None:
            gradient = 1.0
        
        # Apply backward function if it exists
        if self._backward_fn is not None:
            self._backward_fn(gradient)
        
        # Recursively call backward on children, passing the accumulated gradient
        for child in self._children:
            if child.requires_grad and child.grad is not None:
                child.backward(child.grad)
    
    def zero_grad(self):
        """Reset gradient to None"""
        self.grad = None
        for child in self._children:
            child.zero_grad()
    
    def __repr__(self):
        return f"SimpleAutograd(data={self.data}, grad={self.grad}, requires_grad={self.requires_grad})"
```

**Part B - Testing Implementation:**

```python
def test_implementation():
    # Test our implementation
    x = SimpleAutograd(1.0, requires_grad=True)
    y = (x + 2) * (x + 3)  # y = (1+2)*(1+3) = 3*4 = 12
    y.backward()
    
    print(f"Our implementation: y = {y.data}, dy/dx = {x.grad}")
    
    # Compare with PyTorch
    x_torch = torch.tensor(1.0, requires_grad=True)
    y_torch = (x_torch + 2) * (x_torch + 3)
    y_torch.backward()
    
    print(f"PyTorch result: y = {y_torch.item()}, dy/dx = {x_torch.grad.item()}")
    
    # Manual verification:
    # y = (x + 2)(x + 3) = x² + 5x + 6
    # dy/dx = 2x + 5 = 2*1 + 5 = 7
    print(f"Manual calculation: dy/dx = 2*1 + 5 = 7")

# Expected output:
# Our implementation: y = 12.0, dy/dx = 7.0
# PyTorch result: y = 12.0, dy/dx = 7.0
# Manual calculation: dy/dx = 2*1 + 5 = 7

test_implementation()
```

**Part C - Bug Identification and Fix:**

**Bug Analysis:**
The bug is that gradients are **accumulating** across iterations without being reset. PyTorch accumulates gradients by default.

```python
# Buggy version analysis:
def analyze_buggy_code():
    x = torch.tensor(2.0, requires_grad=True)
    y = x * x * x  # y = x^3, dy/dx = 3x^2 = 3*4 = 12
    y.backward()
    
    print(f"First backward: {x.grad}")  # 12.0
    
    for i in range(3):
        z = x * x * x  # Same computation
        z.backward()  # Gradients ACCUMULATE!
        print(f"Iteration {i}: gradient = {x.grad}")
        # Iteration 0: 12 + 12 = 24
        # Iteration 1: 24 + 12 = 36  
        # Iteration 2: 36 + 12 = 48

# Fixed version:
def fixed_gradient_computation():
    x = torch.tensor(2.0, requires_grad=True)
    y = x * x * x
    y.backward()
    print(f"Initial gradient: {x.grad}")  # 12.0
    
    for i in range(3):
        x.grad.zero_()  # Reset gradient before each computation
        z = x * x * x
        z.backward()
        print(f"Iteration {i}: gradient = {x.grad}")  # Always 12.0
    
    return x.grad

result = fixed_gradient_computation()
```

**Part D - Mystery Behavior Explanation:**

```python
def mystery_autograd_behavior():
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x * x  # Element-wise: [1, 4, 9]
    
    # This will FAIL with an error!
    try:
        y.backward()
    except RuntimeError as e:
        print(f"Error: {e}")
        # "grad can be implicitly created only for scalar outputs"
    
    return None

# Explanation and fixes:
def explain_and_fix():
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x * x  # y is a vector [1, 4, 9]
    
    print("Problem: y.backward() fails because y is not a scalar")
    
    # Solution 1: Sum before backward
    y_sum = y.sum()  # Convert to scalar: 1 + 4 + 9 = 14
    y_sum.backward()
    print(f"Solution 1 - Sum first: x.grad = {x.grad}")  # [2, 4, 6]
    
    # Reset for next solution
    x.grad.zero_()
    
    # Solution 2: Provide gradient argument
    gradient_weights = torch.ones_like(y)  # [1, 1, 1]
    y.backward(gradient=gradient_weights)
    print(f"Solution 2 - Gradient argument: x.grad = {x.grad}")  # [2, 4, 6]
    
    # Mathematical explanation:
    # y = [x₁², x₂², x₃²] = [1, 4, 9]
    # dy₁/dx₁ = 2x₁ = 2*1 = 2
    # dy₂/dx₂ = 2x₂ = 2*2 = 4  
    # dy₃/dx₃ = 2x₃ = 2*3 = 6
    # Result: [2, 4, 6]

explain_and_fix()
```

**Complete Working Example:**

```python
# Complete test demonstrating all concepts
def complete_test():
    print("=== Testing Simple Autograd Implementation ===")
    
    # Test 1: Basic operations
    print("\n1. Testing basic operations:")
    x = SimpleAutograd(2.0, requires_grad=True)
    y = x * x + x * 3  # y = x² + 3x = 4 + 6 = 10, dy/dx = 2x + 3 = 7
    y.backward()
    print(f"y = {y.data}, dy/dx = {x.grad}")
    
    # Test 2: Gradient accumulation
    print("\n2. Testing gradient accumulation:")
    x.zero_grad()
    for i in range(3):
        z = x * 2  # dz/dx = 2
        z.backward()
        print(f"After {i+1} backward passes: x.grad = {x.grad}")
    
    # Test 3: Complex expression
    print("\n3. Testing complex expression:")
    x = SimpleAutograd(1.0, requires_grad=True)
    y = (x + 1) * (x + 2) * (x + 3)  # Expand and differentiate
    y.backward()
    
    # Manual verification:
    # y = (x+1)(x+2)(x+3) = (x²+3x+2)(x+3) = x³+6x²+11x+6
    # dy/dx = 3x²+12x+11 = 3*1 + 12*1 + 11 = 26
    print(f"Complex expression: y = {y.data}, dy/dx = {x.grad}")
    print(f"Manual verification: 3*1² + 12*1 + 11 = {3*1*1 + 12*1 + 11}")

complete_test()
```

## Detailed Explanation:

**Key Concepts Demonstrated:**
1. **Computational Graph Construction**: How operations create nodes and edges
2. **Backward Function Storage**: Each operation stores how to compute its gradient
3. **Chain Rule Application**: Gradients propagate through the graph
4. **Gradient Accumulation**: PyTorch accumulates gradients by default
5. **Vector vs Scalar Gradients**: Different handling for different output types

**Common Pitfalls:**
1. Forgetting to reset gradients between iterations
2. Trying to call backward() on vector outputs without gradient argument
3. Not understanding gradient accumulation behavior
4. Circular references in computational graphs

## Related Concepts/Topics:
- Computational graph data structures
- Reverse-mode automatic differentiation
- Memory management in autograd systems
- Gradient accumulation patterns
- Error handling in numerical computation

## Reference:
Based on the chapter's detailed examples of gradient computation across frameworks and the mathematical foundations of automatic differentiation.