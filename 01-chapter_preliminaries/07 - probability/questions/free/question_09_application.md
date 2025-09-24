# Question 9: Central Limit Theorem and Sample Size

**Difficulty Level:** Medium  
**Question Type:** Applied Analysis  
**Learning Objective:** Apply Central Limit Theorem to determine adequate sample sizes for estimation  
**Estimated Time:** 8 minutes  

## Question

You're evaluating a neural network's accuracy on a test set. From previous experiments, you know the true accuracy is 0.85, but you want to estimate it from a random sample of test cases.

Given that accuracy estimation error decreases at a rate of 1/√n (Central Limit Theorem), answer the following:

1. If you use 100 test cases and your estimate is 0.82, what's the estimation error?
2. How many test cases would you need to reduce the estimation error to half of what you got with 100 cases?
3. If you want your accuracy estimate to be within ±0.02 of the true value with high confidence, approximately how many test cases do you need? (Use the rule of thumb that ~95% of estimates fall within 2 standard deviations)

## Correct Answer

### 1. Estimation Error = 0.03
**Calculation:** |True accuracy - Estimated accuracy| = |0.85 - 0.82| = 0.03

### 2. Need 400 test cases
**Reasoning:** To halve the error, we need to quadruple the sample size.
- Error ∝ 1/√n
- To reduce error by factor of 2: 1/√n_new = (1/2) × (1/√n_old)
- This gives: √n_new = 2√n_old
- Therefore: n_new = 4n_old = 4 × 100 = 400

### 3. Need approximately 2,500 test cases

## Solution for Part 3

**Given:** Want error ≤ 0.02 with ~95% confidence

**Step 1:** For binary classification, the standard error is approximately:
σ = √[p(1-p)/n] where p ≈ 0.85

**Step 2:** For 95% confidence, we need:
2σ ≤ 0.02
σ ≤ 0.01

**Step 3:** Solve for n:
√[0.85 × 0.15 / n] ≤ 0.01
√[0.1275 / n] ≤ 0.01
0.1275 / n ≤ 0.0001
n ≥ 0.1275 / 0.0001 = 1,275

**Step 4:** Conservative estimate considering Central Limit Theorem approximation:
n ≈ 2,500 test cases

## Detailed Explanation

### Central Limit Theorem Key Points:
1. **Error Rate:** Standard error decreases as 1/√n
2. **Quadratic Scaling:** To halve the error, need 4× the sample size
3. **Confidence Intervals:** Based on normal approximation for large n

### Practical Implications:
- Increasing sample size has diminishing returns
- Large sample sizes needed for precise estimates
- Trade-off between computational cost and estimation precision

## Related Concepts
- Central Limit Theorem
- Standard error calculation
- Confidence intervals
- Sample size determination
- Bias-variance tradeoff
- Bootstrap methods for confidence estimation

## Real-world Applications
- Model evaluation and testing
- A/B testing sample size determination  
- Clinical trial design
- Survey sampling
- Quality control testing
- Performance monitoring systems