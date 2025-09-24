# Question 6: Expected Value and Variance Calculation

**Difficulty Level:** Medium  
**Question Type:** Computational Problem  
**Learning Objective:** Calculate expected value and variance for discrete distributions  
**Estimated Time:** 6 minutes  

## Question

A machine learning model's prediction error follows this discrete distribution:

| Error (e) | -2 | -1 | 0 | 1 | 2 | 3 |
|-----------|----|----|---|---|---|---|
| P(E = e)  | 0.1| 0.2|0.4|0.2|0.08|0.02|

Calculate:
1. The expected prediction error E[E]
2. The variance of the prediction error Var[E]
3. The standard deviation σ_E

**Show all calculations.**

## Correct Answer

1. **E[E] = 0.06**
2. **Var[E] = 1.2964** 
3. **σ_E ≈ 1.139**

## Solution

### Step 1: Calculate Expected Value
E[E] = Σ e × P(E = e)

E[E] = (-2)(0.1) + (-1)(0.2) + (0)(0.4) + (1)(0.2) + (2)(0.08) + (3)(0.02)
E[E] = -0.2 - 0.2 + 0 + 0.2 + 0.16 + 0.06
E[E] = 0.06

### Step 2: Calculate E[E²]
E[E²] = Σ e² × P(E = e)

E[E²] = (-2)²(0.1) + (-1)²(0.2) + (0)²(0.4) + (1)²(0.2) + (2)²(0.08) + (3)²(0.02)
E[E²] = 4(0.1) + 1(0.2) + 0(0.4) + 1(0.2) + 4(0.08) + 9(0.02)
E[E²] = 0.4 + 0.2 + 0 + 0.2 + 0.32 + 0.18
E[E²] = 1.3

### Step 3: Calculate Variance
Var[E] = E[E²] - (E[E])²
Var[E] = 1.3 - (0.06)²
Var[E] = 1.3 - 0.0036
Var[E] = 1.2964

### Step 4: Calculate Standard Deviation
σ_E = √Var[E] = √1.2964 ≈ 1.139

## Interpretation

- The model has a slight positive bias (E[E] = 0.06), meaning it tends to slightly underpredict on average
- The relatively large variance (1.2964) indicates substantial variability in prediction errors
- Most errors fall within ±2.278 of the mean (using ±2σ rule)

## Related Concepts
- Expected value calculation
- Variance and standard deviation
- Discrete probability distributions
- Model performance metrics
- Bias-variance tradeoff

## Practical Implications
Understanding the distribution of model errors helps in:
- Setting confidence intervals for predictions
- Detecting model bias
- Choosing appropriate loss functions
- Model selection and tuning