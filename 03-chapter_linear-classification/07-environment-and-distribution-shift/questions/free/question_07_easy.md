# Question 7: Weighted Empirical Risk Minimization

**Type:** Fill-in-the-blank  
**Difficulty:** Easy  
**Learning Objective:** Recall the formula for weighted empirical risk minimization  
**Estimated Time:** 2 minutes

## Question

In covariate shift correction, we use weighted empirical risk minimization where each training example (x_i, y_i) is weighted by β_i = _______ / _______.

## Answer

**Correct Answer:** p(x_i) / q(x_i)

## Explanation

The importance weight β_i for covariate shift correction is:

β_i = p(x_i) / q(x_i)

Where:
- p(x_i) is the probability of example x_i under the target distribution
- q(x_i) is the probability of example x_i under the source distribution

This reweighting corrects for the mismatch between source and target distributions by:
- Upweighting examples that are more likely in the target than source
- Downweighting examples that are less likely in the target than source

The weighted empirical risk becomes:
minimize_f (1/n) * Σ β_i * l(f(x_i), y_i)

## Related Concepts
- Importance Sampling
- Propensity Scoring
- Density Ratio Estimation
- Logistic Regression for Weighting