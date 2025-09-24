# Question 9: Sample Size Estimation

## Question Details
- **Question Number:** 9
- **Question Type:** Problem-solving (Practical Application)
- **Difficulty Level:** Medium
- **Category:** Application (40%)
- **Estimated Time:** 7 minutes

## Learning Objective
Test ability to apply statistical principles to determine appropriate test set sizes for desired estimation accuracy.

## Question Text
A machine learning team is planning their experimental setup and needs to determine the appropriate test set size. Based on the chapter's discussion of sample size requirements, answer the following:

**Part A (3 points)**: According to the text, approximately how many test examples are needed so that the standard deviation of the empirical error estimate corresponds to an interval of ±0.01? 

**Part B (4 points)**: The team wants 95% confidence that their empirical error ϵD(f) is within ±0.005 of the true population error ϵ(f). Using the Central Limit Theorem approximation (where 95% confidence ≈ 2 standard deviations), calculate the minimum test set size needed.

**Part C (2 points)**: A colleague suggests they could achieve the same precision by training 4 different models on smaller test sets of 2,500 examples each and averaging their error estimates. Explain whether this approach would work and why.

## Correct Answer

### Part A:
According to the text, approximately **2,500 samples** are needed for the standard deviation to correspond to an interval of ±0.01.

### Part B:
For 95% confidence with ±0.005 precision:
- Desired standard deviation: σ_estimate = 0.005/2 = 0.0025
- Using σ_estimate = σ/√n, where σ ≤ 0.5 (maximum for Bernoulli)
- 0.0025 = 0.5/√n
- √n = 0.5/0.0025 = 200
- n = 200² = **40,000 examples**

### Part C:
**This approach would NOT work effectively.** Averaging error estimates from different models doesn't improve the estimation precision for individual model performance. Each model would still have estimation uncertainty of approximately ±0.01 (based on 2,500 examples each), and this uncertainty doesn't decrease by averaging across different models. The team needs larger test sets for each individual model to achieve better precision.

## Detailed Explanation

### Mathematical Foundation:
The standard deviation of empirical error follows: σ_ϵD(f) ≈ σ/√n

Where:
- σ = √[ϵ(f)(1-ϵ(f))] ≤ 0.5 (maximum when ϵ(f) = 0.5)
- n = sample size

### Key Insights:
1. **Quadratic Scaling**: To halve the estimation error, you need 4 times more data
2. **Universal Bounds**: Using σ = 0.5 gives conservative estimates that work for any error rate
3. **Individual vs Ensemble Evaluation**: Model averaging doesn't reduce individual model estimation uncertainty

### Sample Size Guidelines from Text:
- ±0.01 precision: ≈ 2,500 samples
- 95% confidence in ±0.01: ≈ 10,000 samples
- ±0.005 precision (95% confidence): ≈ 40,000 samples

### Practical Implications:
High-precision model evaluation requires substantial test sets, which explains why many ML papers use large held-out test sets or multiple evaluation datasets.

## Related Concepts
- Central Limit Theorem
- Confidence intervals
- Experimental design
- Statistical power analysis
- Test set size planning

## Reference to Course Material
Chapter section on "Sample Size for Test Error Estimation" examples and statistical foundations.
