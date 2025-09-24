# Question 5: Application - Practical Implementation

**Difficulty Level:** Medium  
**Learning Objective:** Test ability to apply autograd concepts to compute specific derivatives  
**Question Type:** Scenario-based Problem Solving  
**Estimated Time:** 5-7 minutes  

## Question:
You need to compute the gradient of the function y = 2x^T x with respect to x, where x = [0, 1, 2, 3]. 

Given the PyTorch setup:
```python
import torch
x = torch.arange(4.0)
x.requires_grad_(True)
```

**Part A:** Write the code to compute y and its gradient.
**Part B:** What should be the expected gradient value?
**Part C:** Explain why you need to call `x.grad.zero_()` before recomputing gradients.

## Correct Answer:

**Part A - Code:**
```python
# Compute y
y = 2 * torch.dot(x, x)

# Compute gradient
y.backward()

# Access gradient
print(x.grad)
```

**Part B - Expected gradient:**
The gradient should be `[0., 4., 8., 12.]` or equivalently `4 * x = 4 * [0, 1, 2, 3]`

**Part C - Gradient reset explanation:**
PyTorch accumulates gradients in the `.grad` attribute by default. If you don't call `x.grad.zero_()`, new gradients will be added to existing ones, leading to incorrect results in subsequent computations.

## Detailed Explanation:

**Mathematical derivation:**
- Function: y = 2x^T x = 2(x₀² + x₁² + x₂² + x₃²)
- Partial derivatives: ∂y/∂xᵢ = 4xᵢ
- Therefore: ∇y = 4x = [0, 4, 8, 12]

**PyTorch behavior:**
- `torch.dot(x, x)` computes x^T x
- `y.backward()` triggers backpropagation
- Gradients accumulate, so manual reset is needed

**Verification:**
You can verify with: `x.grad == 4 * x` returns `tensor([True, True, True, True])`

## Related Concepts/Topics:
- Vector dot products
- Gradient computation
- PyTorch gradient accumulation
- Backpropagation mechanics
- Partial derivatives

## Reference:
Based on the chapter's detailed PyTorch example with function y = 2x^T x and expected gradient 4x, including gradient reset requirements.