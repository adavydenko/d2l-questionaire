# Question 12: Model Selection Best Practices

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy-Medium  
**Learning Objective:** Test understanding of proper model selection methodology
**Estimated Time:** 3-4 minutes

## Question:
You are comparing several machine learning models for a classification task. You have trained and evaluated multiple models on your test set and found that Model A has the highest accuracy. Now you want to tune the hyperparameters of Model A to improve its performance further.

What is the major problem with this approach, and what should you do instead?

A) This approach is perfectly fine; you should proceed with hyperparameter tuning on the test set
B) The problem is that you've contaminated the test set by using it for model selection; you should use a separate validation set for model selection and hyperparameter tuning
C) The problem is that you should tune all models' hyperparameters first, then select the best one
D) The problem is that you need more training data before doing any model selection

## Correct Answer:
B) The problem is that you've contaminated the test set by using it for model selection; you should use a separate validation set for model selection and hyperparameter tuning

## Detailed Explanation:

**Correct Answer (B):** This identifies the fundamental issue of **test set contamination**. Once you use the test set to make modeling decisions (like selecting Model A), it's no longer an unbiased estimate of generalization performance.

**Why this is problematic:**
- The test set should only be used for final, unbiased evaluation
- Using test performance for model selection leads to overfitting to the test set
- Any further tuning based on test results will be biased
- You lose the ability to get reliable generalization estimates

**Proper Methodology:**
1. **Split data:** Training set, validation set, test set
2. **Model selection:** Use validation set to compare different models
3. **Hyperparameter tuning:** Use validation set (or cross-validation on training set)
4. **Final evaluation:** Use test set only once for final performance estimate
5. **Alternative:** Use nested cross-validation if data is limited

**Incorrect Answers:**
- **A)** Violates fundamental principle of unbiased evaluation
- **C)** Doesn't address the test set contamination issue
- **D)** More data won't solve the methodological problem

**Key Principle:** "The test set is sacred" - it should never influence modeling decisions.

## Related Concepts:
- Test set contamination
- Data leakage
- Proper train/validation/test splits
- Cross-validation methodology
- Unbiased performance estimation

## Real-World Importance:
This is a common mistake in practice that leads to overly optimistic performance estimates and models that fail in production.