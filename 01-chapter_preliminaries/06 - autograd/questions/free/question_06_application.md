# Question 6: Application - Non-scalar Variables

**Difficulty Level:** Medium  
**Learning Objective:** Test understanding of handling non-scalar variables in backpropagation  
**Question Type:** Short Answer with Code Analysis  
**Estimated Time:** 6-8 minutes  

## Question:
Consider the following PyTorch code:

```python
import torch
x = torch.arange(4.0, requires_grad=True)
y = x * x  # Element-wise multiplication, y is now a vector
```

**Part A:** Explain why `y.backward()` would fail in this case.

**Part B:** Provide two different approaches to successfully compute gradients, and explain what each computes mathematically.

**Part C:** Compare how MXNet and JAX handle this same scenario differently.

## Correct Answer:

**Part A - Why y.backward() fails:**
`y.backward()` fails because `y` is a vector (non-scalar), not a scalar. PyTorch's `backward()` method requires a scalar output by default, as gradients are typically computed for scalar loss functions.

**Part B - Two approaches:**

**Approach 1: Using gradient argument**
```python
y.backward(gradient=torch.ones(len(y)))
```
This computes v^T ∂y/∂x where v = [1,1,1,1], effectively computing ∇_x Σᵢ yᵢ

**Approach 2: Sum before backward**
```python
y.sum().backward()
```
This directly computes ∇_x Σᵢ yᵢ = ∇_x Σᵢ xᵢ²

**Mathematical result:** Both give gradient [0, 2, 4, 6] = 2x

**Part C - Framework differences:**

**MXNet:** Automatically reduces tensors to scalars by summing before computing gradients:
```python
with autograd.record():
    y = x * x
y.backward()  # Works directly, returns ∂_x Σᵢ yᵢ
```

**JAX:** The `grad` function only works with scalar outputs:
```python
y = lambda x: x * x
grad(lambda x: y(x).sum())(x)  # Must explicitly sum
```

## Detailed Explanation:
This question highlights a fundamental difference in how frameworks handle vector-valued functions:

- **PyTorch**: Explicit control - user must specify how to reduce vector to scalar
- **MXNet**: Automatic reduction by summation
- **JAX**: Functional approach - grad only works with scalar functions

The mathematical concept being tested is the Jacobian-vector product and how different frameworks implement the common case of summing all output components before differentiation.

## Related Concepts/Topics:
- Vector-valued functions
- Jacobian matrices
- Framework API differences
- Gradient reduction strategies
- Element-wise operations

## Reference:
Based on the chapter's section "backward_for_non_scalar_variables" showing different framework approaches to handling vector outputs in gradient computation.