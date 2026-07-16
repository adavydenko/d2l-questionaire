# Question 19: Polynomial Curve Fitting Scenario (Application)

**Question Type:** Scenario-based Problem  
**Difficulty Level:** Medium  
**Learning Objective:** Apply understanding of polynomial fitting and overfitting to practical scenarios  
**Estimated Time:** 5 minutes

## Question:
You have a dataset with 20 data points (x, y) and are trying to fit different polynomial models:
- Model A: 1st degree polynomial (linear)
- Model B: 3rd degree polynomial  
- Model C: 19th degree polynomial

Training errors: Model A = 0.85, Model B = 0.42, Model C = 0.001
Validation errors: Model A = 0.88, Model B = 0.45, Model C = 2.34

**Part 1:** Which model is most likely overfitting? Explain your reasoning.

**Part 2:** Which model would you recommend for deployment and why?

**Part 3:** What does the near-zero training error of Model C tell us about its complexity relative to the dataset size?

## Correct Answer:

**Part 1:** Model C (19th degree polynomial) is most likely overfitting.
**Reasoning:** 
- Extremely low training error (0.001) but very high validation error (2.34)
- Large generalization gap of ~2.34
- With 20 data points and 19th degree polynomial, the model has nearly enough parameters to memorize each data point

**Part 2:** Model B (3rd degree polynomial) would be recommended.
**Reasoning:**
- Balanced performance with reasonable training (0.42) and validation (0.45) errors
- Small generalization gap (0.03) indicates good generalization
- Model A might be underfitting (high error on both sets)
- Model C is clearly overfitting

**Part 3:** The near-zero training error indicates that Model C has sufficient complexity to nearly memorize the entire training set. As noted in the chapter, "whenever each data example has a distinct value of x, a polynomial function with degree equal to the number of data examples can fit the training set perfectly."

## Related Concepts:
- Bias-variance tradeoff
- Model selection
- Validation curves
- Parameter counting