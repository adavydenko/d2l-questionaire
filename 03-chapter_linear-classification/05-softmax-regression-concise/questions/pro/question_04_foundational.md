# Question 4: Foundational - LogSumExp Trick

## Question Details
- **Question Number**: 4
- **Type**: Multiple Choice
- **Difficulty Level**: Easy
- **Learning Objective**: Understand the purpose and mechanism of the LogSumExp trick
- **Estimated Time**: 3 minutes
- **Related Concepts**: Numerical stability, LogSumExp trick, softmax computation

## Question Text
The LogSumExp trick for numerical stability in softmax computation involves:

A) Adding the maximum logit to all logits before computing exponentials
B) Subtracting the maximum logit from all logits before computing exponentials  
C) Multiplying all logits by the maximum logit before computing exponentials
D) Dividing all logits by the maximum logit before computing exponentials

## Correct Answer
**B) Subtracting the maximum logit from all logits before computing exponentials**

## Detailed Explanation

### Why B is Correct:
The LogSumExp trick subtracts ō = maxₖ(oₖ) from all logits before applying the exponential function. This ensures:
1. **Prevents overflow**: Since oⱼ - ō ≤ 0 for all j, exp(oⱼ - ō) ≤ 1, preventing overflow
2. **Maintains mathematical equivalence**: The subtraction cancels out in the final softmax computation
3. **Stable denominator**: For a q-class problem, the denominator stays in range [1, q]

### Mathematical Justification:
Original: ŷⱼ = exp(oⱼ) / Σₖ(exp(oₖ))
Stable version: ŷⱼ = exp(oⱼ - ō) / Σₖ(exp(oₖ - ō))

These are mathematically equivalent because:
exp(oⱼ - ō) / Σₖ(exp(oₖ - ō)) = [exp(oⱼ)/exp(ō)] / [Σₖ(exp(oₖ))/exp(ō)] = exp(oⱼ) / Σₖ(exp(oₖ))

### Why Other Options are Incorrect:
- **A)** Adding would make overflow worse, not better
- **C)** Multiplication would change the relative relationships between logits
- **D)** Division would also alter the logit relationships and might introduce other numerical issues

### Reference to Material:
This concept is explained in the "Numerical Stability of Softmax and Cross-Entropy" section, with the mathematical formulation showing how ō = maxₖ(oₖ) is subtracted to ensure stability.