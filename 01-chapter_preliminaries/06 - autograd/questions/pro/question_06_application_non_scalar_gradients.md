# Question 6: Non-Scalar Gradient Handling

## Question Details
- **Question Type**: Problem Solving / Scenario
- **Difficulty Level**: Medium (Application)
- **Learning Objective**: Students will analyze and solve problems related to non-scalar gradient computation in different frameworks
- **Estimated Time**: 10 minutes

## Question

You are working with a vector-valued function that produces output $\mathbf{y} = [y_1, y_2, y_3]$ from input $\mathbf{x} = [x_1, x_2]$. You need to compute gradients in three different frameworks.

**Scenario**: $\mathbf{y} = [2x_1^2, x_1x_2, 3x_2^2]$ and you want $\frac{\partial}{\partial \mathbf{x}}\sum_{i=1}^{3} y_i$

Answer **all** parts below for this vector-valued function:

1. How would you handle this computation in **PyTorch**?
2. How would this differ in **JAX**?
3. What is the theoretical Jacobian $\frac{\partial \mathbf{y}}{\partial \mathbf{x}}$ for this function?
4. Explain why most frameworks default to computing the gradient of the sum rather than the full Jacobian.

## Answer

**1. PyTorch Approach**:
```python
# Method 1: Sum first, then backward
y_sum = y.sum()
y_sum.backward()
grad = x.grad  # This works directly

# Method 2: Use gradient argument
y.backward(gradient=torch.ones(3))  # Equivalent to sum
```

**2. JAX Approach**:
```python
# JAX grad is defined for scalar outputs only
def f(x):
    return jnp.array([2*x[0]**2, x[0]*x[1], 3*x[1]**2])

# Must explicitly sum for vector output
grad_f = grad(lambda x: f(x).sum())
result = grad_f(x)
```

**3. Theoretical Jacobian**:
$\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \begin{bmatrix}
\frac{\partial y_1}{\partial x_1} & \frac{\partial y_1}{\partial x_2} \\
\frac{\partial y_2}{\partial x_1} & \frac{\partial y_2}{\partial x_2} \\
\frac{\partial y_3}{\partial x_1} & \frac{\partial y_3}{\partial x_2}
\end{bmatrix} = \begin{bmatrix}
4x_1 & 0 \\
x_2 & x_1 \\
0 & 6x_2
\end{bmatrix}$

**Gradient of sum**: $\frac{\partial}{\partial \mathbf{x}}\sum y_i = [4x_1 + x_2, x_1 + 6x_2]^T$

**4. Why sum instead of full Jacobian**:
- **Memory Efficiency**: Full Jacobian requires $O(mn)$ memory for $m$ outputs and $n$ inputs
- **Common Use Case**: In deep learning, we typically need scalar loss gradients for optimization
- **Computational Cost**: Computing full Jacobian is much more expensive
- **Practical Relevance**: Most applications need the gradient of a scalar objective function
- **Framework Design**: Optimized for the most common gradient computation patterns

## Related Concepts
- Jacobian matrices and their computational complexity
- Vector calculus in machine learning
- Framework-specific gradient APIs
- Memory optimization in automatic differentiation
- Scalar vs. vector-valued loss functions

## Reference Material
Based on d2l.ai Chapter: Automatic Differentiation
