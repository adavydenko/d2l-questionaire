# Question 2: Foundational - Automatic Differentiation Concepts

**Difficulty Level:** Easy  
**Learning Objective:** Test conceptual understanding of automatic differentiation and the chain rule  
**Question Type:** Fill-in-the-blank  
**Estimated Time:** 2 minutes  

## Question:
Complete the following statements about automatic differentiation:

1. Automatic differentiation computes exact derivatives by repeatedly applying the _______ rule to elementary operations.
2. In a computational graph, each intermediate variable stores both its _______ value and a gradient accumulated from downstream nodes.
3. The two main modes of automatic differentiation are _______ mode (used by backpropagation in deep learning) and forward mode.

## Correct Answer:
1. Automatic differentiation computes exact derivatives by repeatedly applying the **chain** rule to elementary operations.
2. In a computational graph, each intermediate variable stores both its **forward (primal)** value and a gradient accumulated from downstream nodes.
3. The two main modes of automatic differentiation are **reverse** mode (used by backpropagation in deep learning) and forward mode.

## Detailed Explanation:
- **Chain rule**: Automatic differentiation decomposes a composite function into a sequence of elementary operations (add, multiply, exp, etc.) and applies the chain rule at each step, accumulating exact gradients without symbolic manipulation or finite differences.
- **Forward (primal) value**: When building a computational graph, each node stores its numeric output from the forward pass. During the backward pass the stored values are used to compute local Jacobians, and the incoming gradient is multiplied by the local Jacobian and passed upstream.
- **Reverse mode**: Reverse-mode AD (backpropagation) propagates gradients from the output back toward the inputs. For a scalar loss and many inputs — the typical situation in deep learning — reverse mode computes all partial derivatives in a single backward pass, making it far more efficient than forward mode in that setting.

## Related Concepts/Topics:
- Chain rule and composite function differentiation
- Computational graphs and dynamic vs. static graph construction
- Forward-mode vs. reverse-mode automatic differentiation
- Gradient accumulation and `grad_fn` in PyTorch

## Reference:
d2l.ai, Chapter 2 (Preliminaries) — Automatic Differentiation.