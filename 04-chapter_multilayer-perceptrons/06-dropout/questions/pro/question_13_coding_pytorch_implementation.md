# Question 13: Implementation and Debugging - PyTorch Dropout

## Question Details
- **Question Number**: 13
- **Question Type**: Coding Exercise with Analysis
- **Difficulty Level**: Medium-Hard
- **Category**: Coding Questions/Exercises (10%)
- **Estimated Time**: 15-20 minutes

## Learning Objective
Test ability to implement dropout correctly in PyTorch, debug common issues, and understand the relationship between manual implementation and built-in functions.

## Question

### Part A: Implementation (8 minutes)
Implement a custom dropout function from scratch that matches PyTorch's `nn.Dropout` behavior. Your function should:

1. Handle both training and evaluation modes
2. Maintain the expected value of activations
3. Work with any tensor shape
4. Be compatible with automatic differentiation

```python
import torch
import torch.nn as nn

def custom_dropout(x, p=0.5, training=True):
    """
    Custom dropout implementation
    
    Args:
        x: Input tensor of any shape
        p: Dropout probability (0 <= p < 1)
        training: Whether in training mode
    
    Returns:
        Output tensor with same shape as input
    """
    # YOUR IMPLEMENTATION HERE
    pass

# Test your implementation
class TestNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 5)
        self.fc2 = nn.Linear(5, 1)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = custom_dropout(x, p=0.3, training=self.training)
        x = self.fc2(x)
        return x
```

### Part B: Debugging Challenge (7 minutes)
A student's dropout implementation has bugs. Identify and fix the issues:

```python
def buggy_dropout(x, p=0.5, training=True):
    if not training:
        return x
    
    # Bug 1: Incorrect mask generation
    mask = torch.rand_like(x) < p
    
    # Bug 2: Missing rescaling
    output = x * mask
    
    # Bug 3: Wrong condition
    if p == 0:
        return torch.zeros_like(x)
    
    return output
```

**Identify each bug and explain why it's wrong. Provide the corrected version.**

### Part C: Advanced Analysis (5 minutes)
Analyze the following code and answer the questions:

```python
model = nn.Sequential(
    nn.Linear(100, 50),
    nn.Dropout(0.5),
    nn.ReLU(),
    nn.Linear(50, 10)
)

# Scenario 1
model.train()
with torch.no_grad():
    output1 = model(torch.randn(32, 100))

# Scenario 2
model.eval()
output2 = model(torch.randn(32, 100))

# Scenario 3
model.train()
output3 = model(torch.randn(32, 100))
output4 = model(torch.randn(32, 100))
```

**Questions:**
1. In which scenarios will dropout be active?
2. Will `output3` and `output4` be identical for the same input?
3. What's the expected relationship between the magnitudes of outputs in different scenarios?

## Expected Answer

### Part A: Custom Dropout Implementation

```python
import torch
import torch.nn as nn

def custom_dropout(x, p=0.5, training=True):
    """
    Custom dropout implementation matching PyTorch behavior
    """
    # Input validation
    if not 0 <= p < 1:
        raise ValueError(f"Dropout probability must be between 0 and 1, got {p}")
    
    # If not training or p=0, return input unchanged
    if not training or p == 0:
        return x
    
    # If p is very close to 1, return zeros (edge case)
    if p >= 1:
        return torch.zeros_like(x)
    
    # Generate random mask: keep neuron if random value > p
    mask = torch.rand_like(x) > p
    
    # Apply mask and rescale to maintain expected value
    # E[output] = E[input] requires dividing by (1-p)
    output = x * mask.float() / (1 - p)
    
    return output

# Alternative implementation using Bernoulli distribution (more explicit)
def custom_dropout_bernoulli(x, p=0.5, training=True):
    if not training or p == 0:
        return x
    
    if p >= 1:
        return torch.zeros_like(x)
    
    # Using Bernoulli distribution (more mathematically explicit)
    keep_prob = 1 - p
    mask = torch.bernoulli(torch.full_like(x, keep_prob))
    
    return x * mask / keep_prob
```

**Key Implementation Points:**
1. **Mode checking**: Only apply dropout during training
2. **Probability validation**: Ensure p is in valid range [0, 1)
3. **Mask generation**: Use `torch.rand_like(x) > p` to create binary mask
4. **Rescaling**: Divide by `(1-p)` to maintain expected value
5. **Gradient compatibility**: All operations are differentiable

### Part B: Bug Identification and Fixes

**Bug 1: Incorrect mask generation**
```python
# BUGGY
mask = torch.rand_like(x) < p

# FIXED
mask = torch.rand_like(x) > p
```
**Problem**: `torch.rand_like(x) < p` creates a mask where `True` (keep neuron) occurs with probability `p`, the opposite of what is intended. Neurons should be *dropped* with probability `p` and *kept* with probability `1-p`.
**Fix**: Use `> p` so that `True` (keep) occurs with probability `1-p`.

**Bug 2: Missing rescaling**
```python
# BUGGY
output = x * mask

# FIXED
output = x * mask.float() / (1 - p)
```
**Problem**: Without rescaling, the expected output value becomes `(1-p) * E[x]` instead of `E[x]`
**Fix**: Divide by `(1-p)` to compensate for dropped neurons

**Bug 3: Wrong condition logic**
```python
# BUGGY
if p == 0:
    return torch.zeros_like(x)

# FIXED
if p == 0:
    return x  # No dropout, return input unchanged
```
**Problem**: When `p=0` (no dropout), it returns zeros instead of the original input
**Fix**: Return input unchanged when dropout probability is 0

**Complete Corrected Version:**
```python
def fixed_dropout(x, p=0.5, training=True):
    if not training:
        return x
    
    if p == 0:
        return x  # Fix: return input when no dropout
    
    if p >= 1:
        return torch.zeros_like(x)
    
    mask = torch.rand_like(x) > p  # Fix: use > p (keep with prob 1-p)
    output = x * mask.float() / (1 - p)  # Fix: add rescaling
    
    return output
```

### Part C: Advanced Analysis

**Answer 1: Dropout Activity**
- **Scenario 1**: Dropout is **ACTIVE** 
  - `model.train()` sets training mode
  - `torch.no_grad()` only disables gradient computation, not dropout
- **Scenario 2**: Dropout is **INACTIVE**
  - `model.eval()` disables dropout
- **Scenario 3**: Dropout is **ACTIVE**
  - `model.train()` enables dropout for both forward passes

**Answer 2: Output Consistency**
**No, `output3` and `output4` will NOT be identical** even for the same input because:
- Dropout introduces stochasticity during training
- Each forward pass generates a different random mask
- Different neurons are dropped in each forward pass

**Answer 3: Output Magnitude Relationships**
Because PyTorch's `nn.Dropout` uses inverted (rescaled) dropout, the expected magnitude is preserved across all scenarios:
- **Expected**: `|E[output1]| ≈ |E[output2]| ≈ |E[output3]| ≈ |E[output4]|`
- **Scenario 2** (eval): deterministic output, no stochastic variation
- **Scenarios 1 & 3** (train): outputs vary randomly around the same expected value due to the random masks; individual samples will differ from each other and from Scenario 2

**Detailed explanation:**
```python
# Expected relationships:
# |E[output1]| ≈ |E[output2]| ≈ |E[output3]| ≈ |E[output4]|  (rescaling preserves expectation)
# But individual samples in training scenarios vary stochastically:
# output1, output3, output4 differ across runs; output2 is deterministic
```

**Practical Verification:**
```python
# Test the relationships
print(f"Scenario 1 (train+no_grad): {output1.mean():.4f}")
print(f"Scenario 2 (eval): {output2.mean():.4f}")
print(f"Scenario 3a (train): {output3.mean():.4f}")
print(f"Scenario 3b (train): {output4.mean():.4f}")

# Expected: means should be similar, but individual values differ
```

## Related Concepts
- PyTorch autograd system
- Training vs. evaluation modes
- Stochastic forward passes
- Expected value preservation
- Gradient flow in neural networks

## Reference from Material
Implements the mathematical formulation: "h′ = { 0 with probability p; h / (1-p) otherwise }" and ensures "E[h′] = h" using PyTorch operations.