# Application Question 3: Chain Rule Implementation

**Difficulty Level:** Medium  
**Learning Objective:** Compute gradients using the chain rule for complex computational graphs  
**Format:** Multiple Choice with Calculation  
**Estimated Time:** 4 minutes

## Question

Given the computational graph for a function f(x, y) = (x + y)² * sin(x), compute the partial derivatives ∂f/∂x and ∂f/∂y using the chain rule.

**Scenario:** You need to implement automatic differentiation for this function. Break down the computation into intermediate variables and apply the chain rule systematically.

**Multiple Choice Options:**
A) ∂f/∂x = 2(x + y) * sin(x), ∂f/∂y = (x + y)² * cos(x)
B) ∂f/∂x = 2(x + y) * sin(x) + (x + y)² * cos(x), ∂f/∂y = 2(x + y) * sin(x)  
C) ∂f/∂x = (x + y)² * cos(x), ∂f/∂y = 2(x + y) * sin(x)
D) ∂f/∂x = 2(x + y) * cos(x), ∂f/∂y = (x + y)² * sin(x)

## Answer

**Correct Answer:** B

## Explanation

Break down f(x, y) = (x + y)² * sin(x) into intermediate variables:
- u = x + y
- v = u² = (x + y)²
- w = sin(x)
- f = v * w

Applying chain rule:
```
∂f/∂x = ∂f/∂v * ∂v/∂x + ∂f/∂w * ∂w/∂x
       = sin(x) * 2(x + y) * 1 + (x + y)² * cos(x)
       = 2(x + y) * sin(x) + (x + y)² * cos(x)

∂f/∂y = ∂f/∂v * ∂v/∂y
       = sin(x) * 2(x + y) * 1
       = 2(x + y) * sin(x)
```

## Related Concepts

- Chain rule
- Computational graphs
- Automatic differentiation
- Partial derivatives