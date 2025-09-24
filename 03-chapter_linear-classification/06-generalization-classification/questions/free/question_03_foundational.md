# Question 3: Test Set Size Requirements

**Type:** Multiple Choice  
**Difficulty:** Easy  
**Learning Objective:** Calculate appropriate test set sizes for given precision requirements  
**Estimated Time:** 3 minutes

## Question
According to the material, approximately how many test samples are needed to ensure that the test error estimate is within ±0.01 of the true error with 95% confidence?

A) 2,500 samples
B) 5,000 samples  
C) 10,000 samples
D) 15,000 samples

## Correct Answer
C) 10,000 samples (asymptotic analysis) or D) 15,000 samples (finite sample bounds)

## Explanation
**For 95% confidence (2 standard deviations) within ±0.01:**

**Asymptotic analysis:** Using the fact that the maximum standard deviation for a Bernoulli random variable is √(0.25/n), we need:
- 2 × √(0.25/n) ≤ 0.01
- √(0.25/n) ≤ 0.005
- 0.25/n ≤ 0.000025
- n ≥ 10,000

**Finite sample bounds:** Using Hoeffding's inequality for the same confidence level requires approximately 15,000 samples, which is more conservative but provides stronger guarantees.

Both answers demonstrate the practical scale needed for reliable error estimation in machine learning.

## Related Concepts
- Hoeffding's inequality
- Confidence intervals
- Bernoulli variance
- Sample complexity theory