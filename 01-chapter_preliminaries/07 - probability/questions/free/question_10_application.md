# Question 10: Covariance Matrix Interpretation

**Difficulty Level:** Medium  
**Question Type:** Analysis and Interpretation  
**Learning Objective:** Interpret covariance matrices and understand feature relationships  
**Estimated Time:** 7 minutes  

## Question

A machine learning dataset has three features: x₁, x₂, and x₃. The covariance matrix is:

```
Σ = [4.0  1.5  -0.8]
    [1.5  2.0   0.3]
    [-0.8 0.3   1.0]
```

**Analyze and answer:**

1. What is the variance of each feature?
2. Which pair of features has the strongest linear relationship? Is it positive or negative?
3. If we define a new feature y = x₁ + x₂, what is Var[y]?
4. What does the covariance between x₁ and x₃ tell us about their relationship?
5. How would you standardize this data, and what would happen to the covariances?

## Correct Answer

### 1. Variances (diagonal elements):
- **Var[x₁] = 4.0**
- **Var[x₂] = 2.0**  
- **Var[x₃] = 1.0**

### 2. Strongest relationship: x₁ and x₂
- **Covariance = 1.5 (positive relationship)**
- This is the largest absolute value among off-diagonal elements

### 3. Var[y] = Var[x₁ + x₂] = 9.0
**Calculation:**
Var[x₁ + x₂] = Var[x₁] + Var[x₂] + 2Cov[x₁,x₂]
Var[y] = 4.0 + 2.0 + 2(1.5) = 6.0 + 3.0 = 9.0

### 4. x₁ and x₃ relationship:
- **Cov[x₁,x₃] = -0.8 (negative relationship)**
- When x₁ increases, x₃ tends to decrease
- Moderate strength (compared to other relationships)

### 5. Standardization effects:
**Process:** Divide each feature by its standard deviation
- x₁_std = x₁/√4.0 = x₁/2.0
- x₂_std = x₂/√2.0 ≈ x₂/1.414  
- x₃_std = x₃/√1.0 = x₃/1.0

**Result:** Covariances become correlations:
- Corr[x₁,x₂] = 1.5/(√4.0 × √2.0) = 1.5/2.828 ≈ 0.53
- Corr[x₁,x₃] = -0.8/(√4.0 × √1.0) = -0.8/2.0 = -0.40
- Corr[x₂,x₃] = 0.3/(√2.0 × √1.0) = 0.3/1.414 ≈ 0.21

## Detailed Analysis

### Understanding the Covariance Matrix:
- **Diagonal elements:** Individual feature variances
- **Off-diagonal elements:** Pairwise covariances
- **Symmetry:** Cov[xᵢ,xⱼ] = Cov[xⱼ,xᵢ]
- **Sign interpretation:** Positive = tend to move together, Negative = tend to move oppositely

### Linear Combination Variance:
For any linear combination y = Σ aᵢxᵢ:
**Var[y] = aᵀΣa**

For y = x₁ + x₂: a = [1, 1, 0]
Var[y] = [1,1,0] × Σ × [1,1,0]ᵀ = 4.0 + 2.0 + 2(1.5) = 9.0

### Standardization Impact:
- Converts covariance matrix to correlation matrix
- Diagonal becomes all 1's
- Off-diagonal elements become correlations (-1 to +1)
- Preserves relationship patterns but normalizes scale

## Related Concepts
- Covariance vs. correlation
- Principal Component Analysis (PCA)
- Feature scaling and normalization
- Multicollinearity detection
- Dimensionality reduction
- Portfolio theory in finance

## Practical Applications
- Feature selection and engineering
- Understanding data structure before modeling
- Detecting redundant features
- Preprocessing for algorithms sensitive to scale
- Risk assessment in financial modeling