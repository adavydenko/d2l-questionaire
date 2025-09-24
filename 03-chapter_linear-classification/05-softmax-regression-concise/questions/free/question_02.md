# Question 2

**Type:** True/False  
**Difficulty Level:** Easy  
**Learning Objective:** Recognize the numerical stability advantages of using built-in cross-entropy loss functions

## Question Text

True or False: Using built-in cross-entropy loss functions (like `F.cross_entropy` in PyTorch) is primarily about convenience and doesn't provide any computational advantages over manually implementing softmax followed by cross-entropy loss.

## Correct Answer
False

## Detailed Explanation

**The statement is False.** Built-in cross-entropy loss functions provide significant computational advantages beyond convenience:

1. **Numerical Stability:** Built-in functions implement the LogSumExp trick to avoid numerical overflow and underflow that can occur when manually computing softmax probabilities

2. **Avoiding NaN Values:** By computing log-softmax directly from logits rather than first computing softmax probabilities, these functions prevent scenarios where log(0) could occur

3. **Optimized Implementation:** Framework implementations often include hardware-specific optimizations

**Reference to Material:** The chapter explicitly states: "By combining softmax and cross-entropy, we can escape the numerical stability issues altogether" and mentions that built-in functions "do smart things like the LogSumExp trick."

## Estimated Time to Answer
2 minutes

## Related Concepts/Topics
- Numerical stability in deep learning
- LogSumExp trick
- Software engineering best practices
- Framework optimization