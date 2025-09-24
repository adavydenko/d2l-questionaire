# Question 9: Application - Debugging Numerical Issues

## Question Details
- **Question Number**: 9
- **Type**: Troubleshooting Scenario
- **Difficulty Level**: Medium
- **Learning Objective**: Apply numerical stability knowledge to debug real-world implementation problems
- **Estimated Time**: 8 minutes
- **Related Concepts**: Debugging, numerical stability, gradient computation, NaN values

## Question Text
A developer implements softmax regression from scratch and encounters the following issues during training:

**Issue 1**: Loss becomes NaN (Not a Number) after a few iterations
**Issue 2**: Gradients explode to very large values
**Issue 3**: Training accuracy remains at random chance level (10% for 10-class problem)

Based on the material's discussion of numerical stability, diagnose the most likely cause and provide a step-by-step debugging approach with specific checks.

## Expected Answer Elements
Students should provide:
1. **Root cause identification**
2. **Step-by-step debugging process**
3. **Specific numerical checks**
4. **Reference to material concepts**
5. **Implementation fixes**

## Model Answer

### Root Cause Diagnosis

The symptoms strongly suggest **numerical overflow in softmax computation**:
- NaN loss indicates invalid mathematical operations (log(0) or ∞/∞)
- Exploding gradients result from overflow propagating through backpropagation
- Poor accuracy suggests the model can't learn due to unstable gradients

### Step-by-Step Debugging Approach

#### Step 1: Check Logit Magnitudes
```python
# Add monitoring in forward pass
print(f"Logit range: [{logits.min():.2f}, {logits.max():.2f}]")
print(f"Logit mean: {logits.mean():.2f}, std: {logits.std():.2f}")
```
**Expected Finding**: Very large positive logits (>88 for FP32)
**Material Reference**: Single precision stable exponent interval [-90, 90]

#### Step 2: Monitor Exponential Values
```python
# Check exp(logits) before normalization
exp_logits = torch.exp(logits)
print(f"Exp values: min={exp_logits.min()}, max={exp_logits.max()}")
print(f"Any inf values: {torch.isinf(exp_logits).any()}")
```
**Expected Finding**: Infinity values due to overflow

#### Step 3: Verify Softmax Implementation
```python
# Check if using naive implementation
# PROBLEMATIC:
softmax = torch.exp(logits) / torch.sum(torch.exp(logits), dim=1, keepdim=True)

# CORRECT:
max_logits = torch.max(logits, dim=1, keepdim=True)[0]
stable_logits = logits - max_logits
softmax = torch.exp(stable_logits) / torch.sum(torch.exp(stable_logits), dim=1, keepdim=True)
```

#### Step 4: Check Loss Computation
```python
# Monitor loss components
print(f"Softmax range: [{softmax.min()}, {softmax.max()}]")
print(f"Any zero probabilities: {(softmax == 0).any()}")
print(f"Log softmax min: {torch.log(softmax).min()}")
```
**Expected Finding**: Zero probabilities leading to log(0) = -∞

### Implementation Fixes

#### Fix 1: Use LogSumExp Trick
```python
def stable_softmax(logits):
    max_logits = torch.max(logits, dim=1, keepdim=True)[0]
    stable_logits = logits - max_logits
    return torch.exp(stable_logits) / torch.sum(torch.exp(stable_logits), dim=1, keepdim=True)
```

#### Fix 2: Use Built-in Functions
```python
# Instead of manual implementation
loss = F.cross_entropy(logits, targets)  # Handles stability internally
```

#### Fix 3: Add Gradient Clipping
```python
# Prevent gradient explosion
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### Prevention Strategies
1. **Always use framework-provided functions** for numerical operations
2. **Monitor key statistics** during training (logit ranges, gradient norms)
3. **Implement proper weight initialization** to prevent extreme initial values
4. **Use appropriate learning rates** to avoid rapid parameter growth

### Material Connection
This debugging approach directly applies concepts from:
- "Numerical Stability of Softmax and Cross-Entropy" section
- Mathematical formulations showing stable vs unstable implementations
- The LogSumExp trick explanation with ō = maxₖ(oₖ)

### Reference to Material:
The debugging strategy is grounded in the material's discussion of overflow/underflow issues and the specific mathematical solutions provided in the numerically stable softmax formulation.