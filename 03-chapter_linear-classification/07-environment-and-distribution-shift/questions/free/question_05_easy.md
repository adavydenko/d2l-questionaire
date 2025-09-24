# Question 5: Label Shift Characteristics

**Type:** True/False  
**Difficulty:** Easy  
**Learning Objective:** Understand label shift assumptions  
**Estimated Time:** 2 minutes

## Question

True or False: In label shift, we assume that the class-conditional distribution P(x|y) remains fixed across domains.

## Answer

**Correct Answer:** True

## Explanation

Label shift makes the following assumptions:
- The label marginal P(y) **can change** between source and target domains
- The class-conditional distribution P(x|y) **remains fixed**
- This is reasonable when we believe y causes x

Example: Medical diagnosis where diseases (y) cause symptoms (x). The prevalence of diseases might change over time (P(y) changes), but the symptoms caused by each disease remain the same (P(x|y) stays fixed).

This is the "converse" of covariate shift:
- **Covariate shift:** P(x) changes, P(y|x) fixed
- **Label shift:** P(y) changes, P(x|y) fixed

## Related Concepts
- Confusion Matrix
- Prior Probability
- Medical Diagnostics
- Causal Relationships