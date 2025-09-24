# Question 2: Sigmoid Activation and Gradients

## Question Details
- **Question Type:** Multiple Choice
- **Difficulty Level:** Easy (Foundational)
- **Learning Objective:** Test understanding of sigmoid activation function's gradient behavior
- **Estimated Time:** 4-6 minutes
- **Related Concepts:** Activation functions, gradient computation, vanishing gradients

## Question Text

The sigmoid activation function σ(x) = 1/(1 + e^(-x)) contributes to the vanishing gradient problem because:

**A)** Its gradient is always negative, causing gradients to decrease monotonically

**B)** Its gradient approaches zero when the input x is very large (positive or negative), creating a "saturation" effect

**C)** Its gradient is undefined at x = 0, causing numerical instabilities

**D)** Its gradient oscillates between -1 and 1, creating unstable training dynamics

## Correct Answer
**B)** Its gradient approaches zero when the input x is very large (positive or negative), creating a "saturation" effect

## Detailed Explanation

### Correct Answer (B)
The sigmoid function's derivative is σ'(x) = σ(x)(1 - σ(x)). This derivative approaches zero when x is very large (either positive or negative) because:
- When x >> 0: σ(x) ≈ 1, so σ'(x) ≈ 1(1-1) = 0
- When x << 0: σ(x) ≈ 0, so σ'(x) ≈ 0(1-0) = 0

This saturation effect means that unless inputs are in the "Goldilocks zone" (close to zero), the gradients become very small, contributing to the vanishing gradient problem when these small gradients are multiplied across many layers.

### Why Other Options Are Incorrect
- **Option A:** The sigmoid's gradient is always non-negative (between 0 and 0.25), never negative
- **Option C:** The sigmoid's gradient is well-defined everywhere, including at x = 0 where σ'(0) = 0.25
- **Option D:** The sigmoid's gradient doesn't oscillate; it's a smooth, bell-shaped curve

### Mathematical Details
- Maximum gradient value: σ'(0) = 0.25 (at x = 0)
- Gradient formula: σ'(x) = σ(x)(1 - σ(x))
- Range: σ'(x) ∈ [0, 0.25] for all x

### Practical Implications
This is why ReLU activation functions (with gradient 1 for positive inputs) became popular - they don't suffer from this saturation problem and help maintain gradient flow through deep networks.