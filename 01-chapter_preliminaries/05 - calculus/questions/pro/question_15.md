# Question 15: Coding - Numerical Derivative Implementation and Analysis

**Question Number:** 15  
**Question Type:** Coding  
**Difficulty Level:** Medium-Hard  
**Learning Objective:** Students will implement numerical derivative calculations and understand the relationship between theoretical limits and practical computation

## Question Text

Based on the numerical derivative approach shown in the d2l.ai calculus material, you need to implement and analyze a numerical differentiation system.

**Given Code Framework:**
```python
import numpy as np
import matplotlib.pyplot as plt

def f(x):
    """The function from d2l.ai material: f(x) = 3x^2 - 4x"""
    return 3 * x**2 - 4 * x

def numerical_derivative(func, x, h):
    """
    Calculate numerical derivative using the difference quotient:
    f'(x) ≈ [f(x+h) - f(x)] / h
    """
    # TODO: Implement this function
    pass

def analytical_derivative(x):
    """
    Calculate the analytical derivative of f(x) = 3x^2 - 4x
    """
    # TODO: Implement this function  
    pass

def gradient_descent_step(x_current, learning_rate, func):
    """
    Perform one step of gradient descent to minimize func
    x_new = x_old - learning_rate * f'(x_old)
    """
    # TODO: Implement using numerical_derivative
    pass
```

**Your Tasks:**

**Part A - Implementation (40 points):**
1. Complete the `numerical_derivative()` function
2. Complete the `analytical_derivative()` function  
3. Complete the `gradient_descent_step()` function

**Part B - Analysis Code (35 points):**
Write code to analyze the numerical derivative accuracy:
```python
# Test convergence as h approaches 0
h_values = [10**(-i) for i in range(1, 16)]
x_test = 1.0
analytical_result = analytical_derivative(x_test)

errors = []
for h in h_values:
    numerical_result = numerical_derivative(f, x_test, h)
    error = abs(numerical_result - analytical_result)
    errors.append(error)
    print(f'h={h:.1e}, numerical={numerical_result:.8f}, '
          f'analytical={analytical_result:.8f}, error={error:.2e}')

# Find optimal h value and explain the pattern
```

**Part C - Gradient Descent Application (25 points):**
Implement a complete gradient descent optimization:
```python
# Find minimum of f(x) = 3x^2 - 4x starting from x = 0
x = 0.0
learning_rate = 0.1
history = [x]

for i in range(20):
    x = gradient_descent_step(x, learning_rate, f)
    history.append(x)
    print(f'Step {i+1}: x = {x:.6f}, f(x) = {f(x):.6f}')

print(f'\\nFinal result: x = {x:.6f}')
print(f'Analytical minimum: x = {2/3:.6f}')
print(f'Error: {abs(x - 2/3):.8f}')
```

## Correct Answer

```python
import numpy as np
import matplotlib.pyplot as plt

def f(x):
    """The function from d2l.ai material: f(x) = 3x^2 - 4x"""
    return 3 * x**2 - 4 * x

def numerical_derivative(func, x, h):
    """
    Calculate numerical derivative using the difference quotient:
    f'(x) ≈ [f(x+h) - f(x)] / h
    """
    return (func(x + h) - func(x)) / h

def analytical_derivative(x):
    """
    Calculate the analytical derivative of f(x) = 3x^2 - 4x
    f'(x) = 6x - 4
    """
    return 6 * x - 4

def gradient_descent_step(x_current, learning_rate, func):
    """
    Perform one step of gradient descent to minimize func
    x_new = x_old - learning_rate * f'(x_old)
    """
    # Use small h for numerical derivative
    h = 1e-8
    gradient = numerical_derivative(func, x_current, h)
    return x_current - learning_rate * gradient

# Part B - Analysis Code
h_values = [10**(-i) for i in range(1, 16)]
x_test = 1.0
analytical_result = analytical_derivative(x_test)

print("Numerical Derivative Convergence Analysis:")
print(f"Testing at x = {x_test}, analytical f'(x) = {analytical_result}")
print("-" * 80)

errors = []
for h in h_values:
    numerical_result = numerical_derivative(f, x_test, h)
    error = abs(numerical_result - analytical_result)
    errors.append(error)
    print(f'h={h:.1e}, numerical={numerical_result:.8f}, '
          f'analytical={analytical_result:.8f}, error={error:.2e}')

# Find optimal h value
min_error_idx = np.argmin(errors)
optimal_h = h_values[min_error_idx]
min_error = errors[min_error_idx]
print(f"\\nOptimal h: {optimal_h:.1e} with error: {min_error:.2e}")

# Part C - Gradient Descent Application
print("\\n" + "="*60)
print("GRADIENT DESCENT OPTIMIZATION")
print("="*60)

x = 0.0
learning_rate = 0.1
history = [x]

print(f'Initial: x = {x:.6f}, f(x) = {f(x):.6f}')

for i in range(20):
    x = gradient_descent_step(x, learning_rate, f)
    history.append(x)
    print(f'Step {i+1}: x = {x:.6f}, f(x) = {f(x):.6f}')

print(f'\\nFinal result: x = {x:.6f}')
print(f'Analytical minimum: x = {2/3:.6f}')
print(f'Error: {abs(x - 2/3):.8f}')

# Expected Output Pattern Analysis:
print("\\n" + "="*60)
print("PATTERN ANALYSIS")
print("="*60)
print("1. For very large h: High truncation error (poor approximation)")
print("2. For very small h: High round-off error (numerical precision limits)")
print("3. Optimal h balances both errors (typically around 1e-8 to 1e-5)")
print("4. Gradient descent converges to x ≈ 0.666667 (analytical: 2/3)")
```

## Detailed Explanation

**Part A - Implementation Details:**

**1. `numerical_derivative()` Function:**
```python
def numerical_derivative(func, x, h):
    return (func(x + h) - func(x)) / h
```
This implements the forward difference formula from the d2l.ai definition:
$$f'(x) \approx \frac{f(x+h) - f(x)}{h}$$

**2. `analytical_derivative()` Function:**  
```python
def analytical_derivative(x):
    return 6 * x - 4
```
For $f(x) = 3x^2 - 4x$, using the power rule: $f'(x) = 6x - 4$

**3. `gradient_descent_step()` Function:**
```python
def gradient_descent_step(x_current, learning_rate, func):
    h = 1e-8  # Small step for numerical accuracy
    gradient = numerical_derivative(func, x_current, h)
    return x_current - learning_rate * gradient
```
Implements: $x_{new} = x_{old} - \alpha \nabla f(x_{old})$

**Part B - Numerical Analysis:**

**Expected Pattern in Convergence:**
- **Large h (h > 1e-2):** High truncation error - the linear approximation $f(x+h) \approx f(x) + hf'(x)$ breaks down
- **Medium h (1e-8 to 1e-5):** Optimal range where truncation and round-off errors balance
- **Very small h (h < 1e-12):** Round-off errors dominate due to finite machine precision

**Key Insight:** This demonstrates the fundamental trade-off in numerical differentiation between approximation accuracy (truncation error) and computational precision (round-off error).

**Part C - Optimization Application:**

**Mathematical Foundation:**
For $f(x) = 3x^2 - 4x$, the minimum occurs where $f'(x) = 0$:
$6x - 4 = 0 \Rightarrow x = \frac{2}{3} \approx 0.666667$

**Gradient Descent Dynamics:**
- **Starting point:** $x_0 = 0$, $f'(0) = -4$ (negative gradient → move right)
- **Each iteration:** $x_{n+1} = x_n - 0.1 \cdot f'(x_n)$
- **Convergence:** Exponential approach to $x = \frac{2}{3}$

**Deep Learning Connections:**

1. **Numerical Gradients:** Real deep learning frameworks use this principle for gradient checking and debugging automatic differentiation
2. **Learning Rate Impact:** The choice of 0.1 affects convergence speed - too large causes oscillation, too small slows convergence  
3. **Practical Implementation:** Modern frameworks like PyTorch use automatic differentiation, but understanding numerical methods helps debug gradient computation issues

**Common Student Errors and Learning Points:**

1. **Forgetting the division by h:** Results in difference instead of difference quotient
2. **Using h too large:** Demonstrates importance of limit concept in derivative definition
3. **Using h too small:** Shows practical computational constraints
4. **Wrong gradient descent direction:** Should subtract (not add) the gradient for minimization

**Advanced Extensions (for exceptional students):**
- Implement centered difference: $\frac{f(x+h) - f(x-h)}{2h}$ for better accuracy
- Add momentum to gradient descent: $v_{t+1} = \beta v_t + \alpha \nabla f(x_t)$
- Compare with PyTorch autograd results

## Estimated Time to Answer
20-25 minutes

## Related Concepts/Topics
- Numerical analysis
- Finite difference methods  
- Optimization algorithms
- Automatic differentiation
- PyTorch implementation
- Gradient checking techniques
- Machine precision and floating-point arithmetic