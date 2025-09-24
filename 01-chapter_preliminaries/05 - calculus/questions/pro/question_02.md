# Question 2: Foundational - Common Derivative Rules

**Question Number:** 2  
**Question Type:** Foundational  
**Difficulty Level:** Easy  
**Learning Objective:** Students will identify and recall basic derivative rules essential for deep learning calculations

## Question Text

True or False: According to the fundamental derivative rules, the following statements are all correct:

1. $\frac{d}{dx}C = 0$ for any constant C
2. $\frac{d}{dx}{x}^{n} = n{x}^{n-1}$ for n ≠ 0  
3. $\frac{d}{dx}{e}^{x} = {e}^{x}$
4. $\frac{d}{dx}\ln x = {x}^{-1}$

**Answer:** True / False

## Correct Answer
**True**

## Detailed Explanation

**Correct Answer (True):** All four statements represent fundamental derivative rules exactly as specified in the d2l.ai material:

1. **Constant Rule:** $\frac{d}{dx}C = 0$ - The derivative of any constant is zero because constants don't change with respect to x.

2. **Power Rule:** $\frac{d}{dx}{x}^{n} = n{x}^{n-1}$ for n ≠ 0 - This is one of the most frequently used rules in calculus and deep learning.

3. **Exponential Rule:** $\frac{d}{dx}{e}^{x} = {e}^{x}$ - The exponential function is its own derivative, making it particularly important in activation functions like sigmoid and softmax.

4. **Natural Logarithm Rule:** $\frac{d}{dx}\ln x = {x}^{-1} = \frac{1}{x}$ - Logarithmic functions appear frequently in loss functions (e.g., cross-entropy loss).

**Deep Learning Applications:** These rules form the foundation for computing gradients in neural networks. For example:
- Constant rule: Bias terms in neural networks
- Power rule: Quadratic loss functions, regularization terms
- Exponential rule: Activation functions, normalization layers  
- Logarithm rule: Cross-entropy loss, log-likelihood functions

**Why This Matters:** Automatic differentiation systems use these fundamental rules to compute complex gradients through the chain rule, enabling backpropagation in deep neural networks.

## Estimated Time to Answer
1-2 minutes

## Related Concepts/Topics
- Fundamental calculus rules
- Automatic differentiation
- Activation functions (sigmoid, softmax)
- Loss functions (cross-entropy, mean squared error)
- Regularization terms
- Neural network parameter updates