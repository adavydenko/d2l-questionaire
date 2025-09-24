# Question 3

**Type:** Fill-in-the-blank  
**Difficulty Level:** Easy  
**Learning Objective:** Understand the mathematical range that causes numerical instability in softmax computation

## Question Text

According to the material, numerical instability in softmax computation occurs when the largest term in the logits vector **o** lies outside the interval **[______, ______]** for single precision floating point numbers.

## Correct Answer
[-90, 90]

## Detailed Explanation

**Correct Answer:** [-90, 90]

The chapter explains that single precision floating point numbers approximately cover the range of 10^(-38) to 10^(38). When computing softmax, if logits fall outside the interval [-90, 90], the exponential function exp(o_k) can become:
- **Too large (overflow):** If o_k > 90, then exp(o_k) > exp(90) ≈ 10^39, exceeding the maximum representable value
- **Too small (underflow):** If o_k < -90, then exp(o_k) < exp(-90) ≈ 10^(-39), falling below the minimum representable value

**Reference to Material:** "As such, if the largest term in **o** lies outside the interval [-90, 90], the result will not be stable."

## Estimated Time to Answer
1 minute

## Related Concepts/Topics
- Floating point arithmetic
- Numerical precision and stability
- Exponential function properties
- Computer number representation