# Question 5: Test Set Reuse Problem

**Type:** Short Answer  
**Difficulty:** Medium  
**Learning Objective:** Analyze the problems with multiple model evaluation on the same test set  
**Estimated Time:** 5 minutes

## Question
You have developed 20 different machine learning models and want to evaluate them all on the same test set that was designed to give 95% confidence intervals. Explain two major problems that arise from this approach and why the original confidence guarantees no longer hold.

## Correct Answer

**Problem 1: Multiple Hypothesis Testing (False Discovery)**
- Original test set was sized for evaluating ONE model with 95% confidence (5% error probability)
- With 20 models, the probability that AT LEAST ONE receives a misleading score increases dramatically
- Even if each individual test has 5% error probability, the probability of no errors across 20 tests is (0.95)^20 ≈ 36%
- This means ~64% chance that at least one model gets a misleadingly good result
- You might select a model based on a false positive

**Problem 2: Adaptive Overfitting**
- The second model f₂ was developed AFTER seeing the test performance of f₁
- This violates the assumption that models are chosen independent of test set
- Information has "leaked" from test set to model development process
- Test set can never be a "true" test set again in the strictest sense
- Subsequent evaluations are biased because model selection was influenced by test results

**Why confidence guarantees fail:**
Both problems break the independence assumptions underlying the original statistical analysis, making the test set no longer provide unbiased estimates of population error.

## Related Concepts
- Multiple comparisons problem
- Bonferroni correction
- Data snooping
- Cross-validation strategies