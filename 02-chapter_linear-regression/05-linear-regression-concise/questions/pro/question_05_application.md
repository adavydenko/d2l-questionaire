# Question 5: Application (Medium)

## Question Type
**Practical Implementation Problem**

## Difficulty Level
**Medium**

## Learning Objective
Students will be able to adapt the linear regression implementation for different data scenarios and troubleshoot common issues.

## Estimated Time
**10-12 minutes**

## Question Text
You need to implement a multi-output linear regression model to predict both temperature (°C) and humidity (%) from weather sensor data. Your input features are: wind_speed, atmospheric_pressure, and cloud_cover.

**Given the single-output implementation:**
```python
class LinearRegression(nn.Module):
    def __init__(self, lr):
        super().__init__()
        self.net = nn.LazyLinear(1)
        
    def forward(self, X):
        return self.net(X)
        
    def loss(self, y_hat, y):
        fn = nn.MSELoss()
        return fn(y_hat, y)
```

**Part A (4 points):** Modify the model to handle multi-output regression. Show the specific changes needed.

**Part B (3 points):** During training, you notice that temperature predictions (range: -10°C to 40°C) are much more accurate than humidity predictions (range: 0% to 100%). Explain why this might happen and suggest a solution.

**Part C (3 points):** Your training data has 1000 samples, but your colleague's similar model with 50,000 samples achieves much better performance. Besides the obvious "get more data" solution, suggest two preprocessing or training strategies that could help bridge this performance gap.

## Expected Answer

### Part A (4 points)

**Modified implementation for multi-output regression:**

```python
class MultiOutputLinearRegression(nn.Module):
    def __init__(self, lr):
        super().__init__()
        # Change output dimension from 1 to 2 (temperature and humidity)
        self.net = nn.LazyLinear(2)  # Key change: 1 → 2
        
    def forward(self, X):
        return self.net(X)  # No change needed
        
    def loss(self, y_hat, y):
        fn = nn.MSELoss()
        return fn(y_hat, y)  # No change needed - MSE handles multi-output
```

**Key changes explained:**
1. **Output dimension:** Changed from `nn.LazyLinear(1)` to `nn.LazyLinear(2)` to predict both temperature and humidity
2. **Input handling:** `LazyLinear` automatically handles 3 input features (wind_speed, atmospheric_pressure, cloud_cover)
3. **Loss function:** MSE loss automatically computes mean across all outputs
4. **Model parameters:** Now has weight matrix of shape [3, 2] plus bias vector of shape [2]

### Part B (3 points)

**Why temperature predictions are more accurate:**

**Scale Difference Issue:**
- Temperature range: 50°C span (-10 to 40)
- Humidity range: 100% span (0 to 100)
- MSE averages losses across both outputs equally, but absolute error magnitude determines each output's contribution to the numerical loss value
- A 5% relative error yields ±2.5°C for temperature (contributing 6.25 per sample to MSE) versus ±5% for humidity (contributing 25 per sample to MSE)
- Humidity errors numerically dominate the loss, so the model receives stronger gradient signals to reduce humidity error; temperature receives weaker gradient signals and is easier for the optimizer to fit given its smaller absolute error scale
- Despite the stronger optimization pressure on humidity, its wider and noisier range makes it inherently harder to predict accurately, so humidity predictions remain less accurate in relative terms — while temperature, with a smaller span, achieves lower absolute errors more easily

**Suggested Solution - Feature/Target Scaling:**

```python
# Normalize both outputs to similar scales
from sklearn.preprocessing import MinMaxScaler

# Scale targets to [0, 1] range
temp_scaler = MinMaxScaler(feature_range=(0, 1))
hum_scaler = MinMaxScaler(feature_range=(0, 1))

# Apply scaling during training
y_temp_scaled = temp_scaler.fit_transform(y_temperature.reshape(-1, 1))
y_hum_scaled = hum_scaler.fit_transform(y_humidity.reshape(-1, 1))

# Combine scaled targets
y_scaled = np.column_stack([y_temp_scaled.flatten(), y_hum_scaled.flatten()])
```

**Alternative solution:** Weighted loss function or separate loss terms for each output.

### Part C (3 points)

**Two strategies to bridge performance gap:**

**1. Data Augmentation & Feature Engineering:**
- **Synthetic data generation:** Add Gaussian noise to existing samples to create variations
- **Feature expansion:** Create polynomial features, interaction terms (e.g., wind_speed × pressure)
- **Temporal features:** If data has time component, add derived features like hour of day, season
- **Domain knowledge:** Add calculated features like heat index, dew point

**2. Regularization & Model Optimization:**
- **Regularization:** Apply L1/L2 regularization to prevent overfitting on small dataset
  ```python
  optimizer = torch.optim.SGD(model.parameters(), lr=0.01, weight_decay=1e-4)
  ```
- **Cross-validation:** Use k-fold cross-validation to better utilize limited data
- **Learning rate scheduling:** Use adaptive learning rates for better convergence
- **Early stopping:** Monitor validation loss to prevent overfitting

**Additional strategies (bonus):**
- Transfer learning if similar pre-trained models exist
- Ensemble methods combining multiple models
- Bayesian optimization for hyperparameter tuning

## Grading Rubric

**Part A (4 points):**
- 2 points: Correct output dimension change
- 1 point: Proper explanation of changes
- 1 point: Understanding of LazyLinear behavior

**Part B (3 points):**
- 2 points: Correct identification of scale issue
- 1 point: Valid solution (scaling/normalization)

**Part C (3 points):**
- 1.5 points each for two distinct, valid strategies
- Bonus points for additional creative solutions

## Related Concepts
- Multi-output regression
- Feature scaling and normalization
- Data augmentation techniques
- Regularization methods
- Cross-validation strategies
- Transfer learning

## Reference to Material
Based on the PyTorch implementation structure and exercises about varying data amounts and model improvements.
