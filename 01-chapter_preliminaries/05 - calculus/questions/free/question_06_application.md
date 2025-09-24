# Question 6: Application - Gradient Calculation

**Question Type:** Problem Solving  
**Difficulty Level:** Medium  
**Learning Objective:** Apply gradient computation to multivariate functions  
**Estimated Time:** 10 minutes

## Question:
Given the function $f(x_1, x_2) = 3x_1^2 + 5e^{x_2}$ from the chapter exercises:

**Part A:** Find the gradient $\nabla f(x_1, x_2)$.

**Part B:** Evaluate the gradient at the point $(x_1, x_2) = (1, 0)$.

**Part C:** Explain the geometric interpretation of this gradient in the context of optimization.

## Correct Answers:

**Part A:** $\nabla f(x_1, x_2) = \begin{bmatrix} 6x_1 \\ 5e^{x_2} \end{bmatrix}$

**Part B:** $\nabla f(1, 0) = \begin{bmatrix} 6 \\ 5 \end{bmatrix}$

**Part C:** The gradient points in the direction of steepest increase of the function.

## Detailed Explanation:

**Part A Solution:**
Compute each partial derivative:
- $\frac{\partial f}{\partial x_1} = \frac{\partial}{\partial x_1}[3x_1^2 + 5e^{x_2}] = 6x_1$ (treating $x_2$ as constant)
- $\frac{\partial f}{\partial x_2} = \frac{\partial}{\partial x_2}[3x_1^2 + 5e^{x_2}] = 5e^{x_2}$ (treating $x_1$ as constant)

Therefore: $\nabla f(x_1, x_2) = \begin{bmatrix} 6x_1 \\ 5e^{x_2} \end{bmatrix}$

**Part B Solution:**
Substitute the values:
- $\frac{\partial f}{\partial x_1}\bigg|_{(1,0)} = 6(1) = 6$
- $\frac{\partial f}{\partial x_2}\bigg|_{(1,0)} = 5e^0 = 5(1) = 5$

Therefore: $\nabla f(1, 0) = \begin{bmatrix} 6 \\ 5 \end{bmatrix}$

**Part C Solution:**
Geometric interpretation:
- The gradient vector points in the direction of steepest increase of the function
- Its magnitude $\|\nabla f\| = \sqrt{6^2 + 5^2} = \sqrt{61} \approx 7.81$ indicates how steep the increase is
- For optimization (minimization), we move in the direction $-\nabla f$ (opposite to gradient)
- In machine learning, this corresponds to gradient descent: parameters are updated as $\theta \leftarrow \theta - \alpha \nabla L(\theta)$

## Related Concepts:
- Multivariate calculus
- Gradient descent optimization
- Direction of steepest ascent/descent
- Parameter updates in neural networks
- Loss function minimization

## Reference Material:
This demonstrates the practical computation of gradients that are essential for training machine learning models through gradient-based optimization.