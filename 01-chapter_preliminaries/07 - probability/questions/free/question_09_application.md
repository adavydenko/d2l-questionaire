# Question 9: Central Limit Theorem and Sample Size

**Difficulty Level:** Medium  
**Question Type:** Applied Analysis  
**Learning Objective:** Apply Central Limit Theorem to determine adequate sample sizes for estimation  
**Estimated Time:** 8 minutes  

## Question

You're evaluating a neural network's accuracy on a test set. A preliminary study established a reference accuracy of 0.85, which you use as a planning estimate for sample size calculations. You now want to estimate the model's true accuracy from a new random sample of test cases.

Given that accuracy estimation error decreases at a rate of 1/√n (Central Limit Theorem), answer the following:

1. Using the preliminary study as the reference, if you use 100 test cases and your new estimate is 0.82, what is the absolute estimation error relative to the reference value?
2. How many test cases would you need to reduce that estimation error to half of what you observed with 100 cases?
3. If you want your accuracy estimate to be within ±0.02 of the true value with high confidence, approximately how many test cases do you need? Use 0.85 as the planning estimate for accuracy and the rule of thumb that ~95% of estimates fall within 2 standard deviations.

## Correct Answer

### 1. Estimation Error = 0.03
**Calculation:** |True accuracy - Estimated accuracy| = |0.85 - 0.82| = 0.03

### 2. Need 400 test cases
**Reasoning:** To halve the error, we need to quadruple the sample size.
- Error ∝ 1/√n
- To reduce error by factor of 2: 1/√n_new = (1/2) × (1/√n_old)
- This gives: √n_new = 2√n_old
- Therefore: n_new = 4n_old = 4 × 100 = 400

### 3. Need at least 1,275 test cases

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

**Therefore n ≥ 1,275 test cases.** This is the direct mathematical answer. In practice, rounding up to the next convenient number (e.g., 1,300 or 1,500) is common, but the minimum required by the calculation is 1,275.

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