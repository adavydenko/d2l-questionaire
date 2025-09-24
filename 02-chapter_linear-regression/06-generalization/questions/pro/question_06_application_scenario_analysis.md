# Question 6: Application - Identifying Overfitting/Underfitting Scenarios

## Question Details
- **Question Number:** 6
- **Type:** Scenario Analysis (Multiple Choice)
- **Difficulty Level:** Medium
- **Estimated Time:** 6 minutes

## Learning Objective
Test ability to identify overfitting and underfitting from training and validation performance metrics in realistic scenarios.

## Question Text
You are training three different models for image classification. After training, you observe the following results:

**Model A:**
- Training Accuracy: 98%
- Validation Accuracy: 65%

**Model B:**
- Training Accuracy: 45%
- Validation Accuracy: 43%

**Model C:**
- Training Accuracy: 78%
- Validation Accuracy: 76%

Which of the following statements is correct?

A) Model A is underfitting, Model B is overfitting, Model C is well-balanced
B) Model A is overfitting, Model B is underfitting, Model C is well-balanced  
C) All three models are overfitting
D) Model A is well-balanced, Model B is underfitting, Model C is overfitting

## Correct Answer
B) Model A is overfitting, Model B is underfitting, Model C is well-balanced

## Detailed Explanation
**Correct Answer (B):**

**Model A - Overfitting:**
- **Evidence:** Very high training accuracy (98%) but much lower validation accuracy (65%)
- **Generalization gap:** 33 percentage points - this large gap is a classic overfitting indicator
- **Interpretation:** Model has memorized training examples but fails to generalize
- **Recommended action:** Reduce model complexity, add regularization, or increase training data

**Model B - Underfitting:**
- **Evidence:** Low training accuracy (45%) with similar validation accuracy (43%)
- **Generalization gap:** Only 2 percentage points - very small gap
- **Interpretation:** Model is too simple to capture even basic patterns in the data
- **Recommended action:** Increase model complexity, add features, or remove excessive regularization

**Model C - Well-balanced:**
- **Evidence:** Good training accuracy (78%) with similar validation accuracy (76%)
- **Generalization gap:** Only 2 percentage points
- **Interpretation:** Model has learned meaningful patterns that generalize well
- **Status:** This represents the desired balance between bias and variance

**Why other options are incorrect:**
- **A)** Reverses the overfitting/underfitting assignments
- **C)** Fails to recognize underfitting and good generalization patterns
- **D)** Misclassifies all three models

## Related Concepts
- Generalization gap analysis
- Bias-variance trade-off
- Model complexity tuning
- Regularization strategies

## Reference to Source Material
From d2l.ai Chapter: Overfitting shows "significantly lower training error compared to validation error" while underfitting shows high errors for both.