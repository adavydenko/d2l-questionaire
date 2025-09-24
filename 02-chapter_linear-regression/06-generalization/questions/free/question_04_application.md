# Question 4: Model Complexity and Overfitting Scenario

**Question Type:** Scenario-based Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to identify overfitting and underfitting in practical scenarios
**Estimated Time:** 4-5 minutes

## Question:
You are fitting polynomial models of different degrees to a dataset with 100 training examples. You observe the following results:

| Polynomial Degree | Training Error | Validation Error |
|-------------------|----------------|------------------|
| 1                 | 0.85           | 0.87             |
| 3                 | 0.45           | 0.48             |
| 10                | 0.12           | 0.78             |
| 50                | 0.02           | 1.25             |
| 99                | 0.00           | 2.15             |

Based on this data, which statement is most accurate?

A) The degree-1 model is optimal because it has the lowest training error
B) The degree-10 model shows clear signs of underfitting
C) The degree-3 model likely provides the best balance between bias and variance
D) The degree-99 model is best because it perfectly fits the training data

## Correct Answer:
C) The degree-3 model likely provides the best balance between bias and variance

## Detailed Explanation:
**Correct Answer (C):** The degree-3 model shows:
- Reasonably low training error (0.45)
- Similar validation error (0.48) with small generalization gap
- Good balance between model complexity and generalization

**Analysis of other options:**
- **A) Incorrect:** Degree-1 has high training error (0.85), indicating underfitting
- **B) Incorrect:** Degree-10 shows overfitting (large gap: 0.78 - 0.12 = 0.66), not underfitting
- **D) Incorrect:** Degree-99 severely overfits (gap: 2.15 - 0.00 = 2.15), memorizing training data

**Key Insights:**
- **Underfitting:** High training and validation errors (degree-1)
- **Good fit:** Low training error with small generalization gap (degree-3)
- **Overfitting:** Very low training error but high validation error (degrees 10, 50, 99)

## Related Concepts:
- Bias-variance tradeoff
- Generalization gap
- Model selection
- Polynomial regression complexity