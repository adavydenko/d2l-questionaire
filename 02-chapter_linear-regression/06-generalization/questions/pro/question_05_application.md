# Question 5: Application

## Question Type: Scenario-based Multiple Choice
## Difficulty Level: Medium
## Learning Objective: Apply knowledge of overfitting detection and model complexity
## Estimated Time: 4-5 minutes

---

## Question:

You are training a polynomial regression model to predict house prices. You experiment with different polynomial degrees and observe the following results:

| Polynomial Degree | Training Error | Validation Error |
|-------------------|----------------|------------------|
| 1                 | 25,000         | 26,000           |
| 3                 | 18,000         | 19,500           |
| 8                 | 12,000         | 22,000           |
| 15                | 3,000          | 35,000           |

Based on this data, which statement best characterizes the fitting behaviour **across all four models** (accounting for both underfitting and overfitting where present)?

A) Degree 15 is the best model because it has the lowest training error
B) Degree 3 appears to offer the best balance between bias and variance
C) Degree 1 is underfitting, and degrees 8 and 15 are overfitting
D) All models above are overfitting because validation error is higher than training error

---

## Correct Answer:
**C) Degree 1 is underfitting, and degrees 8 and 15 are overfitting**

---

## Detailed Explanation:

**Correct Answer (C):** This analysis correctly identifies the patterns:

**Degree 1 (Underfitting):**
- Both training and validation errors are high (25,000 and 26,000)
- Small generalization gap (1,000)
- Model is too simple to capture underlying patterns
- Classic underfitting scenario

**Degree 3 (Good Balance):**
- Reasonable training and validation errors (18,000 and 19,500)
- Small generalization gap (1,500)
- Appears to capture patterns without overfitting

**Degrees 8 & 15 (Overfitting):**
- Training error decreases significantly
- Validation error increases or remains high
- Large generalization gaps (10,000 and 32,000 respectively)
- Models memorizing training data rather than learning generalizable patterns

**Analysis of Other Options:**

- **A)** Lowest training error doesn't indicate best model - degree 15 has severe overfitting
- **B)** True, but it describes only degree 3 and says nothing about the fitting behaviour of the other three models; the question asks for a statement that accounts for all four models
- **D)** Validation error being slightly higher than training error is normal and expected; it doesn't automatically indicate overfitting

---

## Key Learning Points:

1. **Generalization Gap:** Focus on the difference between training and validation error, not just their absolute values
2. **Model Selection:** Choose models that minimize validation error, not training error
3. **Complexity Trade-off:** Very simple models underfit, very complex models overfit

---

## Related Concepts:
- Polynomial regression
- Model complexity
- Learning curves
- Regularization

---

## Real-world Application:
This type of analysis is common in feature engineering and model selection phases of ML projects, helping teams choose appropriate model complexity for their specific dataset size and problem complexity.
