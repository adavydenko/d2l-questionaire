# Question 3: Test Set Size Requirements

**Type:** Multiple Choice  
**Difficulty:** Easy  
**Learning Objective:** Calculate appropriate test set sizes for given precision requirements  
**Estimated Time:** 3 minutes

## Question
A classifier's test error is modeled as a Bernoulli random variable. Approximately how many test samples are needed so that the test error estimate is within ±0.01 of the true error with 95% confidence (use a 2-sigma rule and the worst-case Bernoulli variance)?

A) 2,500 samples
B) 5,000 samples  
C) 10,000 samples
D) 15,000 samples

## Correct Answer
C) 10,000 samples

## Explanation
**For 95% confidence (2 standard deviations) within ±0.01:**

The standard deviation of the sample error estimate is √(p(1−p)/n). The worst-case Bernoulli variance is p(1−p) = 0.25 (at p = 0.5), so the maximum standard deviation is √(0.25/n). Applying the 2-sigma rule:

- 2 × √(0.25/n) ≤ 0.01
- √(0.25/n) ≤ 0.005
- 0.25/n ≤ 0.000025
- n ≥ 10,000

**Why the other options are wrong:**
- A (2,500) and B (5,000) are too small; they yield standard deviations of 0.01 and ~0.007 respectively, so the 2-sigma interval exceeds ±0.01.
- D (15,000) is larger than necessary under this analysis; it arises from more conservative finite-sample (Hoeffding) bounds, which is a different framework not implied by the question.

## Related Concepts
- Hoeffding's inequality
- Confidence intervals
- Bernoulli variance
- Sample complexity theory