# Question 3: Foundational - Mathematical Foundation

**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of basic mathematical concepts underlying autograd  
**Question Type:** True/False with Explanation  
**Estimated Time:** 3 minutes  

## Question:
Evaluate each statement independently and answer **True or False** for each one, giving a one-sentence justification:

**Statement 1:** The chain rule is fundamental for backpropagation in automatic differentiation.

**Statement 2:** When computing the gradient of a scalar-valued function with respect to a vector input of length n, the result is a scalar.

## Correct Answer:
**Statement 1: True**
**Statement 2: False**

## Detailed Explanation:
**Statement 1 — True:** The chain rule IS fundamental for backpropagation in automatic differentiation. This is the mathematical foundation that allows autograd systems to compute derivatives by propagating gradients backward through the computational graph.

**Statement 2 — False:** When computing gradients of scalar functions with respect to vector inputs, the result is NOT a scalar — it is a **vector-valued gradient with the same shape as the input vector**.

For example, if we have a scalar function f and vector input ${\mathbf{x}} \in \mathbb{R}^n$, then $\nabla_{\mathbf{x}} f$ is a vector of the same dimension as ${\mathbf{x}}$, where each element is the partial derivative of f with respect to the corresponding element of ${\mathbf{x}}$.

**Mathematical concept:** For a scalar function $f: \mathbb{R}^n \to \mathbb{R}$ and vector input $\mathbf{x} \in \mathbb{R}^n$, the gradient $\nabla_{\mathbf{x}} f \in \mathbb{R}^n$ (same shape as the input, not a scalar).

## Related Concepts/Topics:
- Chain rule
- Vector calculus
- Partial derivatives
- Jacobian matrices
- Gradient vectors
- Backpropagation mathematics

## Reference:
Based on the chapter's mathematical concepts section explaining "gradient_of_scalar_wrt_vector: Vector-valued with the same shape as the input vector" and "chain_rule: Fundamental for backpropagation."