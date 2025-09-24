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
        # Missing parameter initialization
        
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

**Issue A:** Fixed input size prevents flexible usage
**Issue B:** Missing parameter initialization
**Issue C:** Missing hyperparameter saving
**Issue D:** Wrong MSE reduction method
**Issue E:** Using Adam instead of SGD (doesn't match material)
**Issue F:** Inconsistent learning rate usage
**Issue G:** Missing parameter evaluation method
**Issue H:** Incomplete parameter comparison code

**2. Corrected Implementation:**

```python
import torch
from torch import nn
from d2l import torch as d2l

class LinearRegression(d2l.Module):
    def __init__(self, lr):
        super().__init__()
        self.save_hyperparameters()  # Fix C: Save hyperparameters
        # Fix A: Use LazyLinear for flexible input size
        self.net = nn.LazyLinear(1)
        # Fix B: Add proper parameter initialization
        self.net.weight.data.normal_(0, 0.01)
        self.net.bias.data.fill_(0)
        
    def forward(self, X):
        return self.net(X)
        
    def loss(self, y_hat, y):
        # Fix D: Use 'mean' reduction (default) instead of 'sum'
        fn = nn.MSELoss()  # Default reduction='mean'
        return fn(y_hat, y)
        
    def configure_optimizers(self):
        # Fix E & F: Use SGD with saved learning rate
        return torch.optim.SGD(self.parameters(), lr=self.lr)
        
    # Fix G: Add parameter evaluation method
    def get_w_b(self):
        return (self.net.weight.data, self.net.bias.data)

# Training setup
model = LinearRegression(lr=0.03)
data = d2l.SyntheticRegressionData(w=torch.tensor([2, -3.4]), b=4.2)
trainer = d2l.Trainer(max_epochs=3)
trainer.fit(model, data)

# Fix H: Complete parameter evaluation
w, b = model.get_w_b()
print(f'error in estimating w: {data.w - w.reshape(data.w.shape)}')
print(f'error in estimating b: {data.b - b}')
```

**3. Explanation of Changes:**

**Fix A - LazyLinear vs Linear:**
```python
# Problematic:
self.net = nn.Linear(2, 1)  # Hardcoded input size
# Corrected:
self.net = nn.LazyLinear(1)  # Infers input size automatically
```
**Why:** LazyLinear allows the model to work with datasets of different feature counts without modification.

**Fix B - Parameter Initialization:**
```python
# Added:
self.net.weight.data.normal_(0, 0.01)
self.net.bias.data.fill_(0)
```
**Why:** Proper initialization prevents poor convergence. The material specifically uses these initialization values.

**Fix C - Hyperparameter Saving:**
```python
# Added:
self.save_hyperparameters()
```
**Why:** Enables access to `self.lr` in other methods and supports model serialization.

**Fix D - MSE Reduction:**
```python
# Problematic:
fn = nn.MSELoss(reduction='sum')  # Sums all errors
# Corrected:
fn = nn.MSELoss()  # Default reduction='mean'
```
**Why:** Mean reduction normalizes by batch size, making loss comparable across different batch sizes.

**Fix E & F - Optimizer Choice:**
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

**Fix G - Parameter Access Method:**
```python
# Added complete method:
def get_w_b(self):
    return (self.net.weight.data, self.net.bias.data)
```
**Why:** Provides clean interface for parameter inspection, following the material's pattern.

**Fix H - Complete Evaluation:**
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
- **Problem:** Fixed input sizes break reusability
- **Solution:** LazyLinear or proper dimension passing
- **Best Practice:** Design for flexibility from the start

**2. Ignoring Initialization:**
- **Problem:** Random default initialization can cause training issues
- **Solution:** Explicit, theory-based initialization
- **Best Practice:** Always initialize parameters intentionally

**3. Inconsistent Hyperparameters:**
- **Problem:** Passing lr but not using it consistently
- **Solution:** save_hyperparameters() and systematic usage
- **Best Practice:** Centralized hyperparameter management

**4. Wrong Loss Configuration:**
- **Problem:** 'sum' reduction makes loss dependent on batch size
- **Solution:** Use 'mean' for batch-size invariant loss
- **Best Practice:** Understand reduction implications

**5. Algorithm Mismatch:**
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
