# Question 2: Softmax Numerical Stability

**Type:** True/False  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of numerical stability in softmax computation

## Question:
True or False: Computing softmax directly as exp(zᵢ) / Σⱼ exp(zⱼ) is always numerically safe, regardless of how large or small the input values zᵢ are.

## Correct Answer:
False

## Detailed Explanation:
**False:** Direct computation of softmax can suffer from numerical overflow or underflow when input values are very large or very small:

1. **Overflow risk:** If any zᵢ is very large (e.g., 1000), exp(zᵢ) exceeds the floating-point maximum, producing `inf`.
2. **Underflow risk:** If all zᵢ are very negative, exp(zᵢ) rounds to 0 for all classes, making the denominator 0 and producing `nan`.

The standard fix is to subtract the maximum logit before exponentiating:
σ(z)ᵢ = exp(zᵢ - max(z)) / Σⱼ exp(zⱼ - max(z))

This is mathematically equivalent (the constant cancels) but keeps intermediate values in a safe numerical range. Modern deep-learning frameworks apply this stabilization automatically when computing softmax.

## Related Concepts:
- Floating-point overflow and underflow
- Numerically stable softmax
- Log-sum-exp trick
- Implementation vs. mathematical definition

**Estimated Time:** 1.5 minutes

**Reference:** Numerical stability of softmax from d2l.ai Chapter 4.1