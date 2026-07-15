# Question 6: Application - Number Format Selection

## Question Details
- **Question Number**: 6
- **Type**: Scenario-based Multiple Choice
- **Difficulty Level**: Medium
- **Learning Objective**: Apply knowledge of numerical precision to practical deployment scenarios
- **Estimated Time**: 5 minutes
- **Related Concepts**: Floating-point formats, model deployment, numerical precision, memory constraints

## Question Text
You are deploying a softmax regression model for real-time inference on a mobile device with limited memory and computational resources. The model needs to maintain reasonable accuracy while minimizing resource usage. The deployment pipeline does not include a quantization step, so INT8 is not an option. FP64 uses 64 bits per value; FP32 uses 32 bits; FP16 and BFLOAT16 each use 16 bits (BFLOAT16 retains the 8-bit exponent of FP32, while FP16 uses a 5-bit exponent and is known to be numerically unstable). Which number format would be most appropriate for this deployment scenario?

A) Use FP64 (double precision) for maximum accuracy
B) Use FP32 (single precision) as the safe standard choice
C) Use BFLOAT16 for compressed representation with acceptable accuracy
D) Use FP16 for maximum compression despite stability concerns

## Correct Answer
**C) Use BFLOAT16 for compressed representation with acceptable accuracy**

## Detailed Explanation

### Why C is the Best Choice:
BFLOAT16 offers the optimal balance for mobile deployment:
- **Reduced memory usage**: 16 bits vs 32 bits (50% reduction)
- **Reasonable numerical stability**: Better than FP16, acceptable for most applications
- **Hardware support**: Increasingly supported by mobile processors
- **Good for compressed representations**: Halves storage vs. FP32 while preserving dynamic range

### Analysis of Other Options:

**A) FP64 - Overkill and Resource-Intensive**
- Double the memory usage of FP32
- Extremely rare in inference practice
- Unnecessary precision for mobile applications
- Significantly slower on mobile hardware

**B) FP32 - Safe but Not Optimal for Mobile**
- Standard choice for general applications
- However, mobile deployment specifically requires resource optimization
- Misses opportunity for memory/computational savings

**D) FP16 - Too Unstable**
- FP16's 5-bit exponent gives a much smaller dynamic range than FP32 or BFLOAT16, making it numerically unstable for softmax computations
- Risk of overflow/underflow outweighs memory savings
- Can lead to degraded model performance

### Practical Considerations:
- Mobile inference prioritizes efficiency over perfect accuracy
- BFLOAT16 maintains the dynamic range of FP32 while halving memory usage
- Most modern mobile devices have optimized support for 16-bit operations

### Key Principle:
BFLOAT16 is preferred over FP16 for deep learning inference because it reuses FP32's 8-bit exponent, preserving the same dynamic range while halving memory; the trade-off is fewer mantissa bits (7 vs. 10 for FP16), which is acceptable for inference accuracy.