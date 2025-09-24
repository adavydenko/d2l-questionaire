# Question 2: Central Limit Theorem Application

**Type:** Fill-in-the-blank  
**Difficulty:** Easy  
**Learning Objective:** Understand the convergence rate of test error estimation  
**Estimated Time:** 3 minutes

## Question
According to the central limit theorem, the test error ε_D(f) converges to the true error ε(f) at a rate of ______. This means that to estimate test error twice as precisely, we need ______ times as many test samples.

## Correct Answer
O(1/√n); four

## Explanation
The central limit theorem guarantees that the sample average converges to the true mean at a rate of O(1/√n), where n is the sample size. The standard deviation decreases as σ/√n.

To achieve twice the precision (half the standard deviation), we need:
- Current standard deviation: σ/√n
- Desired standard deviation: σ/(2√n) = σ/√(4n)
- Therefore, we need 4 times as many samples

This is a fundamental limitation in statistics - precision improvements require quadratically more data.

## Related Concepts
- Sample complexity
- Statistical precision
- Confidence intervals
- Law of large numbers