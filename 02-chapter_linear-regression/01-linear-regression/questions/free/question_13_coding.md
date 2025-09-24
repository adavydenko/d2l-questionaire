# Question 13: Coding - Debug Gradient Descent Implementation

**Difficulty Level:** Medium  
**Question Type:** Debug Code  
**Learning Objective:** Test ability to identify and fix errors in gradient descent implementation  
**Estimated Time:** 8 minutes

## Question

The following Python code attempts to implement gradient descent for linear regression, but contains several errors. Identify and fix all the bugs:

```python
import torch
import torch.nn as nn

def gradient_descent_linear_regression(X, y, learning_rate=0.01, epochs=1000):
    # Initialize parameters
    n_features = X.shape[1]
    w = torch.zeros(n_features, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    
    for epoch in range(epochs):
        # Forward pass
        y_pred = X @ w + b
        
        # Compute loss (MSE)
        loss = torch.mean((y_pred - y)**2)
        
        # Backward pass
        loss.backward()
        
        # Update parameters
        w = w - learning_rate * w.grad
        b = b - learning_rate * b.grad
        
        # Print loss every 100 epochs
        if epoch % 100 == 0:
            print(f'Epoch {epoch}, Loss: {loss.item()}')
    
    return w, b

# Test data
X = torch.randn(100, 3)
y = torch.randn(100)
w_final, b_final = gradient_descent_linear_regression(X, y)
```

**Tasks:**
1. Identify all bugs in the code
2. Provide the corrected version
3. Explain what each bug would cause
4. Add one improvement to make the implementation more robust

## Correct Answer

## 1. Identified Bugs

**Bug 1:** Missing gradient reset  
**Bug 2:** In-place parameter updates break computational graph  
**Bug 3:** No context manager for gradient updates

## 2. Corrected Code

```python
import torch
import torch.nn as nn

def gradient_descent_linear_regression(X, y, learning_rate=0.01, epochs=1000):
    # Initialize parameters
    n_features = X.shape[1]
    w = torch.zeros(n_features, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    
    for epoch in range(epochs):
        # Forward pass
        y_pred = X @ w + b
        
        # Compute loss (MSE)
        loss = torch.mean((y_pred - y)**2)
        
        # Backward pass
        loss.backward()
        
        # Update parameters (with no_grad context)
        with torch.no_grad():
            w -= learning_rate * w.grad  # Use -= instead of assignment
            b -= learning_rate * b.grad
            
            # Zero gradients for next iteration
            w.grad.zero_()
            b.grad.zero_()
        
        # Print loss every 100 epochs
        if epoch % 100 == 0:
            print(f'Epoch {epoch}, Loss: {loss.item():.6f}')
    
    return w.detach(), b.detach()  # Return detached tensors

# Test data
X = torch.randn(100, 3)
y = torch.randn(100)
w_final, b_final = gradient_descent_linear_regression(X, y)
print(f"Final weights: {w_final}")
print(f"Final bias: {b_final}")
```

## 3. Bug Explanations

**Bug 1: Missing gradient reset**
- **Problem:** Gradients accumulate across iterations
- **Effect:** Exploding gradients, poor convergence
- **Fix:** `w.grad.zero_()` and `b.grad.zero_()` after each update

**Bug 2: In-place parameter updates**
- **Problem:** `w = w - learning_rate * w.grad` creates new tensor, breaks grad tracking
- **Effect:** Only first iteration computes gradients correctly
- **Fix:** Use in-place operations: `w -= learning_rate * w.grad`

**Bug 3: No gradient context management**
- **Problem:** Parameter updates are tracked in computational graph
- **Effect:** Unnecessary memory usage, potential graph corruption
- **Fix:** Use `torch.no_grad()` context manager for updates

## 4. Additional Improvement - Robust Implementation

```python
import torch
import torch.nn as nn

def robust_gradient_descent_linear_regression(X, y, learning_rate=0.01, epochs=1000, tolerance=1e-6):
    # Data validation
    assert X.shape[0] == y.shape[0], "X and y must have same number of samples"
    assert len(y.shape) == 1 or y.shape[1] == 1, "y must be 1-dimensional"
    
    # Ensure proper tensor types
    X = X.float()
    y = y.float().squeeze()
    
    # Initialize parameters
    n_features = X.shape[1]
    w = torch.zeros(n_features, requires_grad=True, dtype=torch.float32)
    b = torch.zeros(1, requires_grad=True, dtype=torch.float32)
    
    prev_loss = float('inf')
    
    for epoch in range(epochs):
        # Forward pass
        y_pred = X @ w + b
        
        # Compute loss (MSE)
        loss = torch.mean((y_pred - y)**2)
        
        # Check for convergence
        if abs(prev_loss - loss.item()) < tolerance:
            print(f"Converged at epoch {epoch}")
            break
            
        # Backward pass
        loss.backward()
        
        # Update parameters
        with torch.no_grad():
            w -= learning_rate * w.grad
            b -= learning_rate * b.grad
            
            # Zero gradients
            w.grad.zero_()
            b.grad.zero_()
        
        # Print loss every 100 epochs
        if epoch % 100 == 0:
            print(f'Epoch {epoch}, Loss: {loss.item():.6f}')
            
        prev_loss = loss.item()
    
    return w.detach(), b.detach()
```

**Improvements added:**
- Input validation
- Data type consistency
- Convergence checking with tolerance
- Early stopping
- Better formatted output

## Related Concepts
- PyTorch computational graphs
- Gradient accumulation
- In-place operations
- Tensor lifecycle management

## Reference
D2L Chapter: Linear Regression - Implementation details and PyTorch gradients