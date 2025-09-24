# Question 3: ReLU Function Properties

**Question Type:** True/False with Explanation  
**Difficulty Level:** Easy  
**Learning Objective:** Test basic understanding of ReLU activation function properties

## Question

**True or False:** The ReLU (Rectified Linear Unit) function is differentiable everywhere, and its derivative is always either 0 or 1.

Provide a brief explanation for your answer.

## Correct Answer
**False**

## Explanation

**The statement is False for the following reasons:**

1. **Not differentiable everywhere:** ReLU is not differentiable at x = 0. The function has a sharp corner at this point where the left-hand derivative (0) and right-hand derivative (1) don't match.

2. **Derivative values are correct:** The second part of the statement is true - when ReLU is differentiable, its derivative is indeed either 0 (for x < 0) or 1 (for x > 0).

**Mathematical details:**
- ReLU(x) = max(0, x)
- For x < 0: derivative = 0
- For x > 0: derivative = 1  
- At x = 0: not differentiable (we conventionally use left-hand derivative = 0)

**Practical implications:**
In practice, this non-differentiability at x = 0 doesn't cause problems because:
- The probability of a neuron having exactly 0 input is effectively zero
- We can use subgradients or default to one of the one-sided derivatives

## Related Concepts/Topics
- Activation functions
- Calculus and derivatives
- Piecewise functions
- Gradient computation
- Backpropagation

## Estimated Time to Answer
4-5 minutes

## Reference
Section 5.1.2.1: "Note that the ReLU function is not differentiable when the input takes value precisely equal to 0. In these cases, we default to the left-hand-side derivative and say that the derivative is 0 when the input is 0."