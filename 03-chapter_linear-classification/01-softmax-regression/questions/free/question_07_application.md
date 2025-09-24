# Question 7: Numerical Stability in Softmax

**Type:** Problem-solving Scenario  
**Difficulty Level:** Medium  
**Learning Objective:** Test understanding of numerical stability issues and solutions in softmax implementation

## Question:
You are implementing softmax regression from scratch and encounter numerical instability when computing softmax for large input values. Your current implementation produces overflow errors for inputs like [1000, 1001, 1002]. 

**Part A:** Explain why this overflow occurs mathematically.  
**Part B:** Describe the standard solution to fix this problem.  
**Part C:** Show how your solution would handle the input [1000, 1001, 1002].

## Correct Answer:

**Part A - Why overflow occurs:**
The softmax function requires computing exp(zᵢ) for each input. For large values like 1000, exp(1000) is an astronomically large number that exceeds the floating-point representation limits, causing overflow.

**Part B - Standard solution:**
Use the **log-sum-exp trick** by subtracting the maximum value from all inputs before computing softmax:
- Find max(z) = max(z₁, z₂, ..., zₙ)
- Compute softmax as: σ(zᵢ) = exp(zᵢ - max(z)) / Σⱼ exp(zⱼ - max(z))

**Part C - Applied solution:**
For input [1000, 1001, 1002]:
1. max(z) = 1002
2. Adjusted inputs: [1000-1002, 1001-1002, 1002-1002] = [-2, -1, 0]
3. Compute softmax on [-2, -1, 0] = [exp(-2), exp(-1), exp(0)] / sum
4. Result ≈ [0.090, 0.245, 0.665]

## Detailed Explanation:
**Mathematical Foundation:**
The log-sum-exp trick exploits the mathematical property:
softmax(z) = softmax(z - c) for any constant c

**Why it works:**
- Subtracting the maximum ensures at least one element is 0
- All other elements become negative
- exp(negative_number) is manageable and exp(0) = 1
- The probability distribution remains unchanged

**Implementation Considerations:**
- Always subtract max before computing exponentials
- This is crucial for numerical stability in practice
- Most deep learning frameworks implement this automatically

## Related Concepts:
- Numerical stability
- Floating-point arithmetic
- Log-sum-exp trick
- Implementation best practices

**Estimated Time:** 6 minutes

**Reference:** Numerical stability considerations in softmax implementation from d2l.ai Chapter 4.4