# Question 14: Code Implementation Challenge

**Question Type:** Coding Exercise  
**Difficulty Level:** Medium  
**Learning Objective:** Implement and debug linear regression using PyTorch high-level APIs

## Question Text

The following PyTorch implementation of linear regression contains several bugs and suboptimal practices. **Identify all issues** and **provide the corrected code**:

```python
import torch
from torch import nn
from d2l import torch as d2l

class LinearRegression(d2l.Module):
    def __init__(self, lr):
        super().__init__()
        self.net = nn.Linear(2, 1)  # Fixed input size
        # lr is not saved for later use
        
    def forward(self, X):
        return self.net(X)
        
    def loss(self, y_hat, y):
        fn = nn.MSELoss(reduction='sum')  # Wrong reduction
        return fn(y_hat, y)
        
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=0.001)  # Wrong optimizer

# Training setup
model = LinearRegression(lr=0.03)  # lr not saved
data = d2l.SyntheticRegressionData(w=torch.tensor([2, -3.4]), b=4.2)
trainer = d2l.Trainer(max_epochs=3)
trainer.fit(model, data)

# Parameter evaluation - missing implementation
# print(f'error in estimating w: {data.w - w.reshape(data.w.shape)}')
# print(f'error in estimating b: {data.b - b}')
```

**Your task:**
1. Identify all bugs and issues in the code
2. Provide the corrected implementation
3. Explain why each change was necessary

## Correct Answer

**1. Issues Identified:**

**Issue A:** Fixed input size is suboptimal for reusability (functional for this 2-feature data, but inflexible)
**Issue B:** Missing hyperparameter saving
**Issue C:** Wrong MSE reduction method
**Issue D:** Using Adam instead of SGD (doesn't match material)
**Issue E:** Inconsistent learning rate usage
**Issue F:** Missing parameter evaluation method
**Issue G:** Incomplete parameter comparison code

**2. Corrected Implementation:**

```python
import torch
from torch import nn
from d2l import torch as d2l

class LinearRegression(d2l.Module):
    def __init__(self, lr):
        super().__init__()
        self.save_hyperparameters()  # Fix B: Save hyperparameters
        # Fix A: Use LazyLinear for flexible input size (infers in_features on first forward pass)
        self.net = nn.LazyLinear(1)
        
    def forward(self, X):
        return self.net(X)
        
    def loss(self, y_hat, y):
        # Fix C: Use 'mean' reduction (default) instead of 'sum'
        fn = nn.MSELoss()  # Default reduction='mean'
        return fn(y_hat, y)
        
    def configure_optimizers(self):
        # Fix D & E: Use SGD with saved learning rate
        return torch.optim.SGD(self.parameters(), lr=self.lr)
        
    # Fix F: Add parameter evaluation method
    def get_w_b(self):
        return (self.net.weight.data, self.net.bias.data)

# Training setup
model = LinearRegression(lr=0.03)
data = d2l.SyntheticRegressionData(w=torch.tensor([2, -3.4]), b=4.2)
trainer = d2l.Trainer(max_epochs=3)
trainer.fit(model, data)

# Fix G: Complete parameter evaluation
w, b = model.get_w_b()
print(f'error in estimating w: {data.w - w.reshape(data.w.shape)}')
print(f'error in estimating b: {data.b - b}')
```

**3. Explanation of Changes:**

**Fix A - LazyLinear vs Linear:**
```python
# Suboptimal (functional for 2-feature data, but inflexible):
self.net = nn.Linear(2, 1)  # Hardcoded input size
# Improved:
self.net = nn.LazyLinear(1)  # Infers input size on first forward pass
```
**Why:** `nn.Linear(2, 1)` works correctly for this specific dataset, but hardcoding the input dimension makes the class less reusable. `LazyLinear` infers the input size automatically and initializes its parameters on the first forward pass, so no manual weight/bias initialization is needed in `__init__`.

**Fix B - Hyperparameter Saving:**
```python
# Added:
self.save_hyperparameters()
```
**Why:** Enables access to `self.lr` in other methods and supports model serialization.

**Fix C - MSE Reduction:**
```python
# Problematic:
fn = nn.MSELoss(reduction='sum')  # Sums all errors
# Corrected:
fn = nn.MSELoss()  # Default reduction='mean'
```
**Why:** Mean reduction normalizes by batch size, making loss comparable across different batch sizes.

**Fix D & E - Optimizer Choice:**
```python
# Problematic:
return torch.optim.Adam(self.parameters(), lr=0.001)
# Corrected:
return torch.optim.SGD(self.parameters(), lr=self.lr)
```
**Why:** 
- Material uses SGD, not Adam
- Should use the learning rate passed to constructor
- SGD is more appropriate for linear regression (convex optimization)

**Fix F - Parameter Access Method:**
```python
# Added complete method:
def get_w_b(self):
    return (self.net.weight.data, self.net.bias.data)
```
**Why:** Provides clean interface for parameter inspection, following the material's pattern.

**Fix G - Complete Evaluation:**
```python
# Added missing code:
w, b = model.get_w_b()
print(f'error in estimating w: {data.w - w.reshape(data.w.shape)}')
print(f'error in estimating b: {data.b - b}')
```
**Why:** Enables quantitative assessment of parameter learning accuracy.

**Additional Best Practices Applied:**
- **Consistent naming:** Following d2l module conventions
- **Proper inheritance:** Extending d2l.Module correctly
- **Error handling:** Using methods that prevent common shape mismatches
- **Documentation compatibility:** Code matches the provided material exactly

## Detailed Explanation

**Common Beginner Mistakes Addressed:**

**1. Hardcoding Dimensions:**
- **Problem:** Fixed input sizes reduce reusability across datasets
- **Solution:** `LazyLinear` infers input size on first forward pass; no manual initialization needed in `__init__`
- **Best Practice:** Design for flexibility from the start

**2. Inconsistent Hyperparameters:**
- **Problem:** Passing lr but not using it consistently
- **Solution:** save_hyperparameters() and systematic usage
- **Best Practice:** Centralized hyperparameter management

**3. Wrong Loss Configuration:**
- **Problem:** 'sum' reduction makes loss dependent on batch size
- **Solution:** Use 'mean' for batch-size invariant loss
- **Best Practice:** Understand reduction implications

**4. Algorithm Mismatch:**
- **Problem:** Using sophisticated optimizers for simple problems
- **Solution:** Match algorithm to problem complexity
- **Best Practice:** Start simple, add complexity only when needed

**Testing the Corrected Code:**
```python
# Should produce output similar to:
# error in estimating w: tensor([ 0.0094, -0.0030])
# error in estimating b: tensor([0.0137])
```

## Estimated Time to Answer
12-15 minutes

## Related Concepts/Topics
- PyTorch API patterns
- Parameter initialization strategies
- Loss function configuration
- Optimizer selection
- Code debugging methodology
- Best practices in ML implementation
