# Question 11: Coding - Implementing Numerical vs Analytical Derivatives

**Question Type:** Programming Exercise  
**Difficulty Level:** Medium to Hard  
**Learning Objective:** Implement and compare numerical and analytical differentiation methods  
**Estimated Time:** 30 minutes

## Question:
Implement both numerical and analytical methods to compute gradients, then compare their accuracy and performance.

**Given:** A simple neural network loss function:
```python
import torch
import torch.nn as nn
import numpy as np
import time

def loss_function(w, x, y):
    """
    Simple linear model with L2 loss
    w: weights [w1, w2, bias] (3D vector)
    x: input [x1, x2] (2D vector)
    y: target scalar
    """
    prediction = w[0] * x[0] + w[1] * x[1] + w[2]
    loss = 0.5 * (prediction - y) ** 2
    return loss
```

**Your Tasks:**

### Part A: Implement Numerical Gradient (8 points)
Complete the function to compute gradients using finite differences:

```python
def numerical_gradient(w, x, y, h=1e-5):
    """
    Compute gradient using finite differences
    Returns: gradient vector of same shape as w
    """
    grad = np.zeros_like(w)
    
    # TODO: Implement finite difference gradient computation
    # For each parameter w[i], compute: (f(w + h*e_i) - f(w - h*e_i)) / (2*h)
    # where e_i is the unit vector in direction i (central difference formula)
    
    return grad
```

### Part B: Implement Analytical Gradient (8 points)
Derive and implement the exact gradient:

```python
def analytical_gradient(w, x, y):
    """
    Compute exact gradient using calculus
    Returns: gradient vector of same shape as w
    """
    # TODO: Derive the analytical gradient
    # L = 0.5 * (w[0]*x[0] + w[1]*x[1] + w[2] - y)^2
    # Find dL/dw[0], dL/dw[1], dL/dw[2]
    
    grad = np.zeros_like(w)
    
    return grad
```

### Part C: Performance Comparison (4 points)
Complete the comparison code:

```python
def compare_methods():
    # Test data
    w = np.array([0.5, -0.3, 0.1])
    x = np.array([2.0, -1.0])
    y = 0.8
    
    # Test accuracy
    num_grad = numerical_gradient(w, x, y)
    ana_grad = analytical_gradient(w, x, y)
    
    print(f"Numerical gradient: {num_grad}")
    print(f"Analytical gradient: {ana_grad}")
    print(f"Difference (error): {np.abs(num_grad - ana_grad)}")
    print(f"Max error: {np.max(np.abs(num_grad - ana_grad))}")
    
    # TODO: Add timing comparison
    # Time both methods over many iterations
```

## Correct Implementation:

### Part A Solution:
```python
def numerical_gradient(w, x, y, h=1e-5):
    grad = np.zeros_like(w)
    
    for i in range(len(w)):
        # Create perturbation vectors
        w_plus = w.copy()
        w_plus[i] += h
        w_minus = w.copy()
        w_minus[i] -= h
        
        # Compute central difference (more accurate than forward difference)
        grad[i] = (loss_function(w_plus, x, y) - loss_function(w_minus, x, y)) / (2 * h)
    
    return grad
```

### Part B Solution:
```python
def analytical_gradient(w, x, y):
    # Compute prediction
    prediction = w[0] * x[0] + w[1] * x[1] + w[2]
    
    # Compute error
    error = prediction - y
    
    # Apply chain rule: dL/dw = dL/dpred * dpred/dw
    # dL/dpred = error (from L = 0.5 * error^2)
    # dpred/dw = [x[0], x[1], 1]
    
    grad = np.array([
        error * x[0],  # dL/dw[0]
        error * x[1],  # dL/dw[1]
        error * 1      # dL/dw[2] (bias)
    ])
    
    return grad
```

### Part C Solution:
```python
def compare_methods():
    w = np.array([0.5, -0.3, 0.1])
    x = np.array([2.0, -1.0])
    y = 0.8
    
    # Accuracy comparison
    num_grad = numerical_gradient(w, x, y)
    ana_grad = analytical_gradient(w, x, y)
    
    print(f"Numerical gradient: {num_grad}")
    print(f"Analytical gradient: {ana_grad}")
    print(f"Difference (error): {np.abs(num_grad - ana_grad)}")
    print(f"Max error: {np.max(np.abs(num_grad - ana_grad))}")
    
    # Timing comparison
    n_runs = 10000
    
    # Time numerical method
    start = time.time()
    for _ in range(n_runs):
        _ = numerical_gradient(w, x, y)
    numerical_time = time.time() - start
    
    # Time analytical method
    start = time.time()
    for _ in range(n_runs):
        _ = analytical_gradient(w, x, y)
    analytical_time = time.time() - start
    
    print(f"\nTiming Comparison ({n_runs} runs):")
    print(f"Numerical method: {numerical_time:.4f} seconds")
    print(f"Analytical method: {analytical_time:.4f} seconds")
    print(f"Speedup: {numerical_time/analytical_time:.2f}x")
```

## Expected Output:
```
Numerical gradient: [1.2  -0.6   0.6 ]
Analytical gradient: [1.2  -0.6   0.6 ]
Difference (error): [~1e-12 ~3e-12 ~3e-12]  (platform-dependent floating-point noise)
Max error: ~1e-12 to 1e-11  (platform-dependent; well within machine precision)

Timing Comparison (10000 runs):
Numerical method: 0.0499 seconds  (approximate; varies by hardware)
Analytical method: 0.0076 seconds  (approximate; varies by hardware)
Speedup: ~5-7x  (approximate; varies by hardware)
```

## Discussion Points:

### Accuracy Analysis (2 points)
- **Numerical Error:** Small but non-zero due to finite difference approximation
- **Central Difference:** Using (f(w+h) - f(w-h)) / (2h) gives O(h²) accuracy vs O(h) for forward difference
- **Machine Precision:** Errors on the order of 1e-12 to 1e-11 are due to floating-point rounding; exact values vary by platform
- **Step Size Sensitivity:** Smaller h gives more accurate gradients but may cause numerical instability

### Performance Analysis (2 points)
- **Computational Cost:** Numerical method requires 2n function evaluations vs 1 for analytical (central difference needs both w_plus and w_minus)
- **Scalability:** Performance difference increases with parameter count
- **Memory Usage:** Analytical method is more memory efficient

### Practical Implications (2 points)
- **Deep Learning:** Analytical gradients essential for networks with millions of parameters
- **Debugging:** Numerical gradients useful for verifying analytical implementations
- **Trade-offs:** Accuracy vs computational cost

## Related Concepts:
- Finite difference methods
- Chain rule application
- Computational complexity
- Numerical stability
- Gradient checking techniques

## Reference Material:
This exercise demonstrates the practical importance of analytical differentiation using calculus rules from the chapter, showing why modern deep learning frameworks rely on automatic differentiation rather than numerical methods.