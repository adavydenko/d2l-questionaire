# Question 14: Feature Preprocessing and Scaling

**Question Type**: Application Problem  
**Difficulty Level**: Medium  
**Learning Objective**: Apply appropriate preprocessing techniques for linear regression features  
**Estimated Time**: 6 minutes  
**Related Concepts**: Feature Scaling, Preprocessing, Normalization, Standardization

## Question:

You're building a linear regression model to predict house prices using these raw features:

**Raw Dataset Sample:**

| House | Area (sq ft) | Age (years) | Bedrooms | Price ($) |
|-------|-------------|-------------|----------|----------|
| 1     | 2500        | 5           | 3        | 350000   |
| 2     | 1200        | 25          | 2        | 180000   |
| 3     | 4000        | 2           | 5        | 650000   |

**Dataset Statistics:**
- Area: mean = 2566, std = 956
- Age: mean = 12, std = 8.2  
- Bedrooms: mean = 3.1, std = 1.0

**Questions:**
1. Why might feature scaling be important for this dataset?
2. Apply standardization (z-score normalization) to the first house's features
3. What problems could arise if you don't scale features?
4. When might you choose min-max scaling instead of standardization?

## Correct Answer:

**1. Why Feature Scaling is Important:**

**Scale Differences:**
- Area: Scale of thousands (1200-4000)
- Age: Scale of tens (2-25)
- Bedrooms: Scale of units (2-5)

**Without scaling:**
- Area dominates the model due to large numeric values
- Weight updates become imbalanced during gradient descent
- Learning rate selection becomes difficult
- Model may converge slowly or poorly

**2. Standardization for House 1:**

Formula: z = (x - mean) / std

**Area standardization:**
z_area = (2500 - 2566) / 956 = -66 / 956 = **-0.069**

**Age standardization:**
z_age = (5 - 12) / 8.2 = -7 / 8.2 = **-0.854**

**Bedrooms standardization:**
z_bedrooms = (3 - 3.1) / 1.0 = -0.1 / 1.0 = **-0.100**

**Standardized features for House 1:** [-0.069, -0.854, -0.100]

**3. Problems Without Feature Scaling:**

**a) Gradient Descent Issues:**
- Large gradients for high-scale features (area)
- Small gradients for low-scale features (bedrooms)
- Zigzag convergence pattern
- Requires very small learning rates

**b) Weight Interpretation:**
- Area weight might be 0.1 (small number, big impact)
- Bedroom weight might be 50000 (large number, small impact)
- Misleading coefficient magnitudes

**c) Numerical Stability:**
- Risk of overflow/underflow in computations
- Poor matrix condition numbers
- Inaccurate analytical solutions

**4. Min-Max Scaling vs Standardization:**

**Use Min-Max Scaling (0-1) when:**
- You know the absolute bounds of features
- You want all features in the same bounded range
- The data distribution is approximately uniform
- You need interpretable scaled values (0 = minimum, 1 = maximum)

**Formula:** x_scaled = (x - min) / (max - min)

**Use Standardization (z-score) when:**
- Features have different units and scales (like this example)
- Data follows approximately normal distribution
- You want to preserve the shape of the distribution
- You don't know the theoretical bounds
- You need to handle outliers better

## Explanation:

**Best Practices:**

1. **Always scale when features have different units/ranges**
2. **Fit scaling parameters on training data only**
3. **Apply same transformation to validation/test data**
4. **Consider the interpretability trade-off**
5. **Document preprocessing steps for reproducibility**

**Common Mistakes:**
- Scaling target variable unnecessarily
- Fitting scaler on entire dataset (data leakage)
- Forgetting to inverse transform predictions
- Mixing scaling methods inconsistently

**Implementation Note:**
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Don't fit again!
```
