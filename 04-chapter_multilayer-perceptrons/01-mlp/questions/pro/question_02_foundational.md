# Question 2: ReLU Function Definition

## Question Details
- **Question Number:** 2
- **Question Type:** Fill-in-the-blank
- **Difficulty Level:** Easy (Foundational)
- **Learning Objective:** Recall the mathematical definition of ReLU activation function
- **Estimated Time:** 2 minutes

## Question Text
Complete the mathematical definition of the ReLU (Rectified Linear Unit) activation function:

ReLU(x) = ____________

## Correct Answer
**max(x, 0)** or **max(0, x)**

## Detailed Explanation

The ReLU function is defined as:
**ReLU(x) = max(x, 0)**

This means:
- For positive inputs (x > 0): ReLU(x) = x
- For negative inputs (x ≤ 0): ReLU(x) = 0

The function "rectifies" the input by setting all negative values to zero while preserving positive values unchanged.

**Properties:**
- **Range:** [0, ∞)
- **Piecewise linear:** Linear for positive inputs, constant (zero) for negative inputs
- **Computationally efficient:** Simple max operation
- **Derivative:** 1 for x > 0, 0 for x ≤ 0

## Related Concepts
- Activation functions
- Non-linear transformations
- Gradient computation
- Vanishing gradient problem

## References
Section 5.1.2.1: ReLU Function