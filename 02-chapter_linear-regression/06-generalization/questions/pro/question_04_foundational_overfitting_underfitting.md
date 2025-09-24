# Question 4: Foundational - Overfitting vs Underfitting

## Question Details
- **Question Number:** 4
- **Type:** Multiple Choice
- **Difficulty Level:** Easy
- **Estimated Time:** 4 minutes

## Learning Objective
Test understanding of the fundamental concepts of overfitting and underfitting, including their characteristics and causes.

## Question Text
Which of the following best describes **overfitting** and **underfitting**?

A) Overfitting: High training error, low validation error; Underfitting: Low training error, high validation error
B) Overfitting: Low training error, high validation error; Underfitting: High training error, high validation error
C) Overfitting: High training error, high validation error; Underfitting: Low training error, low validation error
D) Both overfitting and underfitting result in high training error

## Correct Answer
B) Overfitting: Low training error, high validation error; Underfitting: High training error, high validation error

## Detailed Explanation
**Correct Answer (B):**

**Overfitting characteristics:**
- **Low training error:** Model fits training data very well (possibly perfectly)
- **High validation/generalization error:** Poor performance on new data
- **Large generalization gap:** Significant difference between training and validation performance
- **Cause:** Model is too complex relative to the amount of training data
- **Analogy:** Like "Extraordinary Ellie" memorizing past exam answers instead of understanding concepts

**Underfitting characteristics:**
- **High training error:** Model cannot fit even the training data well
- **High validation error:** Poor performance on both training and new data
- **Small generalization gap:** Training and validation errors are similar (both high)
- **Cause:** Model is too simple to capture underlying patterns in the data

**Incorrect Options:**
- **A)** Reverses the training error characteristics
- **C)** Misrepresents underfitting as having low errors
- **D)** Incorrect - overfitting typically has low training error

## Related Concepts
- Model complexity vs. dataset size trade-off
- Bias-variance trade-off
- Regularization techniques
- Generalization gap

## Reference to Source Material
From d2l.ai Chapter: "Overfitting: fits too closely to training data, capturing noise. Underfitting: model too simple to capture underlying patterns."