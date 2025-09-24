# Question 6: Confidence Interval Calculation

**Type:** Problem Solving  
**Difficulty:** Medium  
**Learning Objective:** Apply statistical theory to calculate test set requirements  
**Estimated Time:** 7 minutes

## Question
A research team wants to evaluate their new classification model with the following requirements:
- Estimate the error rate to within ±0.005 (half a percent)
- 99% confidence level (α = 0.01)
- Assume worst-case scenario for variance

Using the asymptotic analysis from the central limit theorem:
1. Calculate the minimum test set size needed
2. Explain why this might be impractical for some machine learning applications
3. Suggest an alternative approach when such large test sets aren't available

## Correct Answer

**1. Minimum test set size calculation:**

For 99% confidence: z₀.₀₀₅ ≈ 2.576 (99% confidence interval)
Worst-case standard deviation for Bernoulli: σ = √(0.25) = 0.5
Desired margin of error: E = 0.005

Using: E = z × (σ/√n)
0.005 = 2.576 × (0.5/√n)
0.005 = 1.288/√n
√n = 1.288/0.005 = 257.6
n = (257.6)² ≈ 66,358 samples

**2. Why this is impractical:**
- Many specialized domains have limited labeled data
- Medical imaging, rare diseases, specialized industrial applications
- Cost of expert annotation can be prohibitive
- Some benchmark datasets are smaller than this requirement
- Leaves less data available for training

**3. Alternative approaches:**
- Cross-validation: Use multiple train/test splits to get better error estimates
- Bootstrap sampling: Resample from available data to estimate confidence intervals
- Accept wider confidence intervals with smaller test sets
- Use domain-specific knowledge about expected error rates
- Hierarchical testing: Start with looser bounds, tighten if needed

## Related Concepts
- Sample size determination
- Cross-validation
- Bootstrap methods
- Practical statistical considerations