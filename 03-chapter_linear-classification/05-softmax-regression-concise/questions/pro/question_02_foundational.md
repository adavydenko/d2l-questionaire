# Question 2: Foundational - Numerical Stability

## Question Details
- **Question Number**: 2
- **Type**: True/False with Explanation
- **Difficulty Level**: Easy
- **Learning Objective**: Understand basic numerical stability concepts in softmax computation
- **Estimated Time**: 3 minutes
- **Related Concepts**: Numerical stability, overflow, underflow, floating-point precision

## Question Text
**True or False**: Computing the softmax function directly using exp(oⱼ) can lead to numerical overflow when the logits oⱼ are very large positive numbers.

Provide a brief explanation for your answer.

## Correct Answer
**True**

## Detailed Explanation

### Why This is True:
When logits oⱼ are very large positive numbers, computing exp(oⱼ) can exceed the maximum representable value in floating-point arithmetic, leading to overflow. For example:
- In single precision (FP32), the range is approximately 10⁻³⁸ to 10³⁸
- If oⱼ > 88, then exp(oⱼ) will overflow in single precision
- This results in NaN (Not a Number) or infinity values that break the computation

### Real-World Impact:
- During training, gradients become undefined
- Model predictions become meaningless
- Training process fails or becomes unstable

### The Solution:
The tutorial explains that this is why the LogSumExp trick is used - by subtracting the maximum logit from all logits before applying exponential, we keep the exponentials in a stable range.

### Reference to Material:
This directly relates to the "Numerical Stability of Softmax and Cross-Entropy" section, which explains how limited floating-point precision can cause problems in naive softmax implementations.