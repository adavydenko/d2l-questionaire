# Question 11: Loss Function Computation

**Question Type**: Calculation Problem  
**Difficulty Level**: Medium  
**Learning Objective**: Compute squared error loss for given predictions and actual values  
**Estimated Time**: 6 minutes  
**Related Concepts**: Loss Function, Error Analysis, Model Evaluation

## Question:

A linear regression model makes predictions for 4 houses. Calculate the total loss using the squared error loss function.

**Data:**

| House | Predicted Price (ŷ) | Actual Price (y) |
|-------|---------------------|------------------|
| 1     | $180,000           | $175,000         |
| 2     | $250,000           | $260,000         |
| 3     | $320,000           | $315,000         |
| 4     | $150,000           | $140,000         |

**Calculate:**
1. Individual loss for each house using l^(i) = 1/2 * (ŷ^(i) - y^(i))²
2. Total loss L = (1/n) * Σ l^(i)

## Correct Answer:

**Step 1: Calculate individual losses**

**House 1:**
l^(1) = 1/2 * (180,000 - 175,000)² = 1/2 * (5,000)² = 1/2 * 25,000,000 = **12,500,000**

**House 2:**
l^(2) = 1/2 * (250,000 - 260,000)² = 1/2 * (-10,000)² = 1/2 * 100,000,000 = **50,000,000**

**House 3:**
l^(3) = 1/2 * (320,000 - 315,000)² = 1/2 * (5,000)² = 1/2 * 25,000,000 = **12,500,000**

**House 4:**
l^(4) = 1/2 * (150,000 - 140,000)² = 1/2 * (10,000)² = 1/2 * 100,000,000 = **50,000,000**

**Step 2: Calculate total loss**
Sum of individual losses = 12,500,000 + 50,000,000 + 12,500,000 + 50,000,000 = 125,000,000

Total loss L = (1/n) * Σ l^(i) = (1/4) * 125,000,000 = **31,250,000**

## Explanation:

**Key Observations**:

1. **Error Analysis**:
   - House 1: Under-predicted by $5,000
   - House 2: Under-predicted by $10,000 (largest error)
   - House 3: Over-predicted by $5,000
   - House 4: Over-predicted by $10,000 (largest error)

2. **Loss Function Properties**:
   - **Non-negative**: All losses are positive regardless of prediction direction
   - **Quadratic penalty**: $10,000 error contributes 4x more to loss than $5,000 error
   - **Equal treatment**: Over-prediction and under-prediction of same magnitude have equal loss

3. **Practical Insights**:
   - Houses 2 and 4 contribute most to total loss (largest errors)
   - Model seems to have systematic issues with extreme values
   - Average error magnitude: √(2 * 31,250,000) ≈ $7,906 RMSE

**Why Squared Loss?**
- Differentiable everywhere (enables gradient-based optimization)
- Penalizes large errors more heavily than small ones
- Mathematically convenient for optimization

**Model Improvement Suggestions**:
- Investigate why the model struggles with houses 2 and 4
- Consider additional features or non-linear terms
- Check for outliers in the training data
