# Question 3: Foundational - Partial Derivatives Concept

**Question Number:** 3  
**Question Type:** Foundational  
**Difficulty Level:** Easy  
**Learning Objective:** Students will understand the fundamental concept of partial derivatives for multivariate functions

## Question Text

Fill in the blank: For a multivariate function $y = f(x_1, x_2, \dots, x_n)$, the partial derivative $\frac{\partial y}{\partial x_i}$ is calculated by treating all variables _______ as constants and differentiating only with respect to $x_i$.

**Options:**
A) except $x_i$  
B) including $x_i$  
C) before $x_i$  
D) after $x_i$

## Correct Answer
**A) except $x_i$**

## Detailed Explanation

**Correct Answer (A):** When computing a partial derivative $\frac{\partial y}{\partial x_i}$, we treat all variables except $x_i$ as constants. This is the fundamental definition from the d2l.ai material: "the partial derivative with respect to $x_i$ is calculated by treating all other variables as constants."

**Mathematical Formulation:** The formal definition is:
$$\frac{\partial y}{\partial {x}\_{i}}=\underset{h\to 0}{\lim}\frac{f\left({x}\_{1},\dots ,{x}\_{i-1},{x}\_{i}+h,{x}\_{i+1},\dots ,{x}\_{n}\right)-f\left({x}\_{1},\dots ,{x}\_{i},\dots ,{x}\_{n}\right)}{h}$$

Notice that only $x_i$ changes by h in the numerator, while all other variables remain fixed.

**Why Other Options Are Incorrect:**
- **Option B:** If we treated $x_i$ as constant too, we couldn't differentiate with respect to it
- **Options C & D:** The position of variables in the function doesn't determine which are held constant

**Deep Learning Context:** Partial derivatives are essential in deep learning because:
- Neural networks are multivariate functions with many parameters
- We need gradients with respect to each parameter individually  
- Each partial derivative tells us how the loss changes when we adjust one specific weight or bias
- This enables parameter-specific updates in gradient descent

**Example:** For a simple loss function $L(w_1, w_2, b) = (w_1x_1 + w_2x_2 + b - y)^2$:
- $\frac{\partial L}{\partial w_1}$: treat $w_2$ and $b$ as constants
- $\frac{\partial L}{\partial w_2}$: treat $w_1$ and $b$ as constants  
- $\frac{\partial L}{\partial b}$: treat $w_1$ and $w_2$ as constants

## Estimated Time to Answer
1-2 minutes

## Related Concepts/Topics
- Multivariate calculus
- Gradients in machine learning
- Parameter optimization
- Backpropagation
- Chain rule for multivariate functions
- Neural network weight updates