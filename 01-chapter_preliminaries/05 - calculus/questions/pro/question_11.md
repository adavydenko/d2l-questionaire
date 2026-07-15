# Question 11: Application - Gradient Descent Implementation

**Question Number:** 11  
**Question Type:** Application  
**Difficulty Level:** Medium  
**Learning Objective:** Students will understand how gradients are used in practical gradient descent optimization

## Question Text

You are implementing gradient descent to minimize the function $f(x, y) = x^2 + 2xy + 3y^2 + 4x - 6y + 5$.

**Given:**
- Initial point: $(x_0, y_0) = (0, 0)$
- Learning rate: $\alpha = 0.1$
- You need to perform **2 iterations** of gradient descent

**Tasks:**
a) Calculate the gradient $\nabla f(x, y)$
b) Perform the first iteration: find $(x_1, y_1)$
c) Perform the second iteration: find $(x_2, y_2)$
d) Explain whether the algorithm is moving toward the minimum and why

## Correct Answer

a) $\nabla f(x, y) = [2x + 2y + 4, 2x + 6y - 6]^T$

b) $(x_1, y_1) = (-0.4, 0.6)$

c) $(x_2, y_2) = (-0.8, 1.0)$

d) Yes, moving toward minimum at $(-4.5, 2.5)$ with function value decreasing

## Detailed Explanation

**Part (a): Gradient Calculation**

For $f(x, y) = x^2 + 2xy + 3y^2 + 4x - 6y + 5$

**Partial derivative with respect to x:**
$$\frac{\partial f}{\partial x} = \frac{\partial}{\partial x}(x^2 + 2xy + 3y^2 + 4x - 6y + 5)$$
$$= 2x + 2y + 4$$

**Partial derivative with respect to y:**
$$\frac{\partial f}{\partial y} = \frac{\partial}{\partial y}(x^2 + 2xy + 3y^2 + 4x - 6y + 5)$$
$$= 2x + 6y - 6$$

**Gradient vector:**
$$\nabla f(x, y) = \begin{bmatrix} 2x + 2y + 4 \\ 2x + 6y - 6 \end{bmatrix}$$

**Part (b): First Iteration**

**Step 1:** Evaluate gradient at $(x_0, y_0) = (0, 0)$
$$\nabla f(0, 0) = \begin{bmatrix} 2(0) + 2(0) + 4 \\ 2(0) + 6(0) - 6 \end{bmatrix} = \begin{bmatrix} 4 \\ -6 \end{bmatrix}$$

**Step 2:** Apply gradient descent update
$$\begin{bmatrix} x_1 \\ y_1 \end{bmatrix} = \begin{bmatrix} x_0 \\ y_0 \end{bmatrix} - \alpha \nabla f(x_0, y_0)$$
$$= \begin{bmatrix} 0 \\ 0 \end{bmatrix} - 0.1 \begin{bmatrix} 4 \\ -6 \end{bmatrix}$$
$$= \begin{bmatrix} 0 - 0.4 \\ 0 - (-0.6) \end{bmatrix} = \begin{bmatrix} -0.4 \\ 0.6 \end{bmatrix}$$

**Therefore:** $(x_1, y_1) = (-0.4, 0.6)$

**Part (c): Second Iteration**

**Step 1:** Evaluate gradient at $(x_1, y_1) = (-0.4, 0.6)$
$$\nabla f(-0.4, 0.6) = \begin{bmatrix} 2(-0.4) + 2(0.6) + 4 \\ 2(-0.4) + 6(0.6) - 6 \end{bmatrix}$$
$$= \begin{bmatrix} -0.8 + 1.2 + 4 \\ -0.8 + 3.6 - 6 \end{bmatrix} = \begin{bmatrix} 4.4 \\ -3.2 \end{bmatrix}$$

**Step 2:** Apply gradient descent update
$$\begin{bmatrix} x_2 \\ y_2 \end{bmatrix} = \begin{bmatrix} -0.4 \\ 0.6 \end{bmatrix} - 0.1 \begin{bmatrix} 4.4 \\ -3.2 \end{bmatrix}$$
$$= \begin{bmatrix} -0.4 - 0.44 \\ 0.6 - (-0.32) \end{bmatrix} = \begin{bmatrix} -0.84 \\ 0.92 \end{bmatrix}$$

**Therefore:** $(x_2, y_2) = (-0.84, 0.92) \approx (-0.8, 1.0)$

**Part (d): Convergence Analysis**

**Finding the True Minimum:**
Set $\nabla f(x, y) = 0$:
$$2x + 2y + 4 = 0 \Rightarrow x + y = -2$$
$$2x + 6y - 6 = 0 \Rightarrow x + 3y = 3$$

Subtracting the first equation from the second: $4y = 10 \Rightarrow y = 2.5$
Then: $x = -2 - 2.5 = -4.5$

Verification: $x + 3y = -4.5 + 7.5 = 3$ ✓

**Function Value Analysis:**
- $f(0, 0) = 0 + 0 + 0 + 0 - 0 + 5 = 5$
- $f(-0.4, 0.6) = 0.16 + 2(-0.4)(0.6) + 3(0.36) + 4(-0.4) - 6(0.6) + 5$
  $= 0.16 - 0.48 + 1.08 - 1.6 - 3.6 + 5 = 0.56$
- $f(-0.8, 1.0) = 0.64 + 2(-0.8)(1.0) + 3(1.0) + 4(-0.8) - 6(1.0) + 5$
  $= 0.64 - 1.6 + 3 - 3.2 - 6 + 5 = -2.16$

**Yes, the algorithm is moving toward the minimum** because:
1. The function value is decreasing: $5 > 0.56 > -2.16$
2. We're moving in the negative gradient direction (steepest descent)
3. Each iteration reduces the objective function value
4. The true minimum is at $(-4.5, 2.5)$, and we're progressing in that general direction

## Estimated Time to Answer
10-12 minutes

## Related Concepts/Topics
- Gradient descent algorithm
- Learning rate selection
- Convergence analysis
- Quadratic function optimization
- Iterative optimization methods
- Function value monitoring