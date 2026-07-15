# Question 9: Real-World Application Design

**Question Type:** Scenario Analysis  
**Difficulty Level:** Medium  
**Learning Objective:** Apply linear regression concepts to practical business scenarios

## Question Text

You work at a real estate company and need to implement a house price prediction model using the linear regression approach from the material. The dataset contains:

- Features: house_size (sq ft), num_bedrooms, age_years, distance_to_city (miles)
- Target: price (thousands of dollars)
- Dataset size: 50,000 samples

**Design considerations:**
1. How would you modify the `LinearRegression` class for this 4-feature problem? Follow the d2l concise implementation style (i.e., use `nn.LazyLinear` rather than `nn.Linear` with explicit input dimensions).
2. What preprocessing steps might be necessary?
3. How would you evaluate model performance beyond parameter comparison?
4. What limitations might this approach have for real estate prediction?

## Correct Answer

**1. Model Modification:**
```python
class RealEstateRegression(d2l.Module):
    def __init__(self, lr=0.01):  # Lower LR for real data
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.LazyLinear(1)  # Still outputs 1 value (price)
        # Input will be 4 features, automatically inferred
        self.net.weight.data.normal_(0, 0.01)
        self.net.bias.data.fill_(0)
```

**2. Preprocessing Steps:**
- **Feature scaling:** Normalize/standardize features (size, age, distance have different scales)
- **Handle missing values:** Imputation or removal
- **Outlier detection:** Remove extreme price/size values
- **Feature engineering:** Consider feature interactions (size × bedrooms)

**3. Performance Evaluation:**
- **Mean Absolute Error (MAE):** Average absolute prediction error
- **Root Mean Squared Error (RMSE):** Penalizes large errors more
- **R-squared:** Explained variance ratio
- **Cross-validation:** Test on unseen data splits
- **Residual analysis:** Check for systematic patterns in errors

**4. Model Limitations:**
- **Linearity assumption:** Real estate prices may have non-linear relationships
- **Feature interactions:** Location × size interactions not captured
- **Missing factors:** Neighborhood quality, market conditions, seasonal effects
- **Outliers sensitivity:** Luxury properties may skew the model
- **Market dynamics:** Static model doesn't adapt to changing markets

## Detailed Explanation

**Model Architecture Considerations:**
- LazyLinear automatically handles 4 input features
- Single output for price prediction
- May need to adjust learning rate (real data often needs smaller LR)

**Preprocessing Importance:**
- **Scaling critical:** House size (1000-5000) vs age (0-100) vs distance (0-50)
- **StandardScaler or MinMaxScaler** commonly used
- **Feature correlation analysis** to detect multicollinearity

**Business Metrics:**
- **MAE:** "On average, predictions are off by $X thousand"
- **RMSE:** Emphasizes large errors (important for expensive homes)
- **Percentage error:** Relative to actual prices for interpretability

**Real-World Challenges:**
- **Data quality:** Inconsistent measurements, missing features
- **Market segmentation:** Different models for different price ranges
- **Temporal factors:** Need to account for market trends
- **Regulatory compliance:** Fair housing considerations

## Estimated Time to Answer
8-10 minutes

## Related Concepts/Topics
- Applied machine learning pipeline
- Data preprocessing and feature engineering
- Model evaluation metrics
- Business requirements analysis
- Domain-specific modeling challenges
