# Question 7: Application - Partial Derivatives in Multivariate Functions

**Question Number:** 7  
**Question Type:** Application  
**Difficulty Level:** Medium  
**Learning Objective:** Students will compute partial derivatives for multivariate functions relevant to machine learning

## Question Text

Consider a simple neural network loss function:
$$L(w_1, w_2, b) = \frac{1}{2}(w_1x_1 + w_2x_2 + b - y)^2$$

where $x_1 = 2$, $x_2 = 3$, and $y = 5$ are fixed values.

Calculate the partial derivatives:
a) $\frac{\partial L}{\partial w_1}$
b) $\frac{\partial L}{\partial w_2}$ 
c) $\frac{\partial L}{\partial b}$

Express your answers in terms of $w_1$, $w_2$, and $b$.

## Correct Answer
a) $\frac{\partial L}{\partial w_1} = 2(w_1 \cdot 2 + w_2 \cdot 3 + b - 5) = 4w_1 + 6w_2 + 2b - 10$

b) $\frac{\partial L}{\partial w_2} = 3(w_1 \cdot 2 + w_2 \cdot 3 + b - 5) = 6w_1 + 9w_2 + 3b - 15$

c) $\frac{\partial L}{\partial b} = (w_1 \cdot 2 + w_2 \cdot 3 + b - 5) = 2w_1 + 3w_2 + b - 5$

## Detailed Explanation

**Setup:** Let's define $u = w_1x_1 + w_2x_2 + b - y = 2w_1 + 3w_2 + b - 5$

So $L = \frac{1}{2}u^2$

**Using the Chain Rule:**
For each partial derivative, we'll use: $\frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial u} \cdot \frac{\partial u}{\partial w_i}$

where $\frac{\partial L}{\partial u} = \frac{\partial}{\partial u}(\frac{1}{2}u^2) = u$

**Part (a): $\frac{\partial L}{\partial w_1}$**
- Treat $w_2$ and $b$ as constants
- $\frac{\partial u}{\partial w_1} = \frac{\partial}{\partial w_1}(2w_1 + 3w_2 + b - 5) = 2$
- $\frac{\partial L}{\partial w_1} = u \cdot 2 = 2(2w_1 + 3w_2 + b - 5) = 4w_1 + 6w_2 + 2b - 10$

**Part (b): $\frac{\partial L}{\partial w_2}$**
- Treat $w_1$ and $b$ as constants
- $\frac{\partial u}{\partial w_2} = \frac{\partial}{\partial w_2}(2w_1 + 3w_2 + b - 5) = 3$
- $\frac{\partial L}{\partial w_2} = u \cdot 3 = 3(2w_1 + 3w_2 + b - 5) = 6w_1 + 9w_2 + 3b - 15$

**Part (c): $\frac{\partial L}{\partial b}$**
- Treat $w_1$ and $w_2$ as constants
- $\frac{\partial u}{\partial b} = \frac{\partial}{\partial b}(2w_1 + 3w_2 + b - 5) = 1$
- $\frac{\partial L}{\partial b} = u \cdot 1 = (2w_1 + 3w_2 + b - 5)$

**Verification Pattern:** Notice that each partial derivative has the coefficient of the corresponding input:
- $\frac{\partial L}{\partial w_1}$ includes factor of $x_1 = 2$
- $\frac{\partial L}{\partial w_2}$ includes factor of $x_2 = 3$  
- $\frac{\partial L}{\partial b}$ includes factor of 1 (bias term)

**Deep Learning Significance:**
This demonstrates the fundamental gradient computation in neural networks:
- Each weight's gradient depends on the corresponding input feature
- The gradient magnitude indicates how much the loss changes with small parameter changes
- These gradients would be used in gradient descent: $w_{new} = w_{old} - \alpha \nabla_w L$
- The pattern generalizes to deeper networks through backpropagation

## Estimated Time to Answer
5-6 minutes

## Related Concepts/Topics
- Mean squared error loss
- Linear regression gradients
- Neural network parameter updates
- Chain rule application
- Gradient descent optimization
- Backpropagation fundamentals