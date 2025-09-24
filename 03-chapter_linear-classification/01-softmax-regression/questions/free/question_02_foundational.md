# Question 2: Mathematical Properties of Softmax

**Type:** True/False  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of softmax mathematical properties

## Question:
True or False: The softmax function ensures that all output values are between 0 and 1, and they sum to exactly 1.

## Correct Answer:
True

## Detailed Explanation:
**True:** The softmax function has two key mathematical properties:
1. **Range constraint:** Each output value σ(z)ᵢ is in the range (0, 1) due to the exponential function always being positive
2. **Probability constraint:** The sum of all outputs equals 1: Σᵢ σ(z)ᵢ = 1

Mathematically, for input vector z, softmax is defined as:
σ(z)ᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)

These properties make softmax output a valid probability distribution, which is essential for multiclass classification tasks.

## Related Concepts:
- Probability distributions
- Mathematical properties of exponential function
- Normalization
- Valid probability constraints

**Estimated Time:** 1.5 minutes

**Reference:** Mathematical definition of softmax from d2l.ai Chapter 4.1