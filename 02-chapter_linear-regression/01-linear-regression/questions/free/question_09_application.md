# Question 9: Application - Loss Function Analysis

**Difficulty Level:** Medium  
**Question Type:** Problem Solving  
**Learning Objective:** Test understanding of mean squared error calculation and interpretation  
**Estimated Time:** 5 minutes

## Question

Given a linear regression model that made the following predictions on a validation set:

| Example | True Value (y) | Prediction (ŷ) |
|---------|---------------|----------------|
| 1       | 5.0           | 4.5            |
| 2       | 2.1           | 2.8            |
| 3       | 8.3           | 7.9            |
| 4       | 1.7           | 2.2            |

1. Calculate the Mean Squared Error (MSE) for these predictions
2. Calculate the Root Mean Squared Error (RMSE)
3. Interpret what these values tell us about model performance

## Correct Answer

**1. Mean Squared Error (MSE) Calculation:**

MSE = (1/n) × Σ(yᵢ - ŷᵢ)²

Individual squared errors:
- Example 1: (5.0 - 4.5)² = 0.25
- Example 2: (2.1 - 2.8)² = 0.49
- Example 3: (8.3 - 7.9)² = 0.16
- Example 4: (1.7 - 2.2)² = 0.25

MSE = (0.25 + 0.49 + 0.16 + 0.25) / 4 = 1.15 / 4 = **0.2875**

**2. Root Mean Squared Error (RMSE):**
RMSE = √MSE = √0.2875 ≈ **0.536**

**3. Interpretation:**
- The MSE of 0.2875 indicates the average squared deviation between predictions and true values
- The RMSE of ~0.536 is in the same units as the original target variable, making it more interpretable
- Given the range of true values (1.7 to 8.3), an RMSE of 0.536 suggests reasonably good performance
- The model's typical prediction error is about 0.5 units from the true value
- All predictions are relatively close to their true values, with no extreme outliers

## Related Concepts
- Loss function evaluation
- Model performance metrics
- Error interpretation

## Reference
D2L Chapter: Linear Regression - Loss function and evaluation