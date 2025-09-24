# Question 2: Foundational - True/False

**Difficulty Level:** Easy
**Question Type:** True/False with Explanation
**Learning Objective:** Test understanding of sigmoid activation function properties
**Estimated Time:** 2 minutes

## Question

**True or False:** The sigmoid activation function σ(x) = 1/(1 + exp(-x)) has gradients that approach zero when the input values are very large (positive or negative), contributing to the vanishing gradient problem.

## Correct Answer
**True**

## Explanation

**Correct:** The statement is true. The sigmoid function has the property that its derivative approaches zero when the input x is very large (either positive or negative):

- When x → +∞: σ(x) → 1 and σ'(x) → 0
- When x → -∞: σ(x) → 0 and σ'(x) → 0
- Maximum gradient occurs at x = 0 where σ'(0) = 0.25

This behavior is problematic in deep networks because:
1. If neuron activations become saturated (very large or small), their gradients become nearly zero
2. During backpropagation, these small gradients are multiplied together
3. The product of many small numbers approaches zero exponentially
4. Early layers receive virtually no gradient signal, preventing effective learning

This is why ReLU activations became popular - they don't suffer from gradient saturation in the positive region.

**Related Concepts:**
- Activation function derivatives
- Gradient saturation
- ReLU advantages
- Backpropagation mechanics

**Reference:** Section 5.4.1.1 demonstrates this with a plot showing how sigmoid gradients vanish for large positive and negative inputs.