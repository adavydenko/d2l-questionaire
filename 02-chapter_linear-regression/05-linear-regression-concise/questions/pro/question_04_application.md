# Question 4: Application (Medium)

## Question Type
**Scenario-Based Problem Solving**

## Difficulty Level
**Medium**

## Learning Objective
Students will be able to analyze the impact of hyperparameter choices on model training and make appropriate adjustments for different scenarios.

## Estimated Time
**8-10 minutes**

## Question Text
You are training a linear regression model to predict house prices using PyTorch's high-level APIs. Your current implementation achieves the following training errors over 5 epochs:

```
Epoch 1: Loss = 12,500.0
Epoch 2: Loss = 11,800.0  
Epoch 3: Loss = 11,200.0
Epoch 4: Loss = 10,800.0
Epoch 5: Loss = 10,500.0
```

Your model configuration is:
```python
model = LinearRegression(lr=0.001)  # Learning rate = 0.001
trainer = Trainer(max_epochs=5)
```

**Part A (4 points):** The loss is decreasing slowly. What hyperparameter adjustment would you make and why?

**Part B (3 points):** If you had only 1/10th of your current training data, how might you need to adjust your approach? Explain two specific considerations.

**Part C (3 points):** Instead of MSE loss, your colleague suggests using Huber's robust loss function. In what scenarios would this be beneficial, and what trade-offs would you expect?

## Expected Answer

### Part A (4 points)

**Hyperparameter Adjustment:**
Increase the learning rate (e.g., from 0.001 to 0.01 or 0.03).

**Reasoning:**
- The loss is decreasing consistently but slowly, indicating the model is learning but the steps are too small
- A larger learning rate will allow the optimizer to take bigger steps toward the minimum
- The gradual, steady decrease suggests we're not near the optimal solution yet
- From the material example: lr=0.03 was used successfully for similar regression tasks

**Alternative approaches:**
- Increase the number of epochs (though this is less efficient)
- Use adaptive learning rate optimizers like Adam

### Part B (3 points)

**Two key considerations for smaller dataset:**

1. **Overfitting Risk:**
   - With 1/10th the data, the model may overfit more easily
   - Consider implementing regularization (L1/L2)
   - Use validation set to monitor generalization
   - Reduce model complexity if necessary

2. **Learning Rate Adjustment:**
   - May need to use a smaller learning rate for stability
   - Smaller datasets can lead to noisier gradients
   - Consider using learning rate scheduling
   - Monitor training more carefully for instability

**Additional considerations (bonus):**
- Data augmentation if applicable
- Cross-validation for better model evaluation
- Feature scaling becomes more important

### Part C (3 points)

**Scenarios where Huber loss is beneficial:**
- **Outlier Presence:** When dataset contains outliers that shouldn't heavily influence the model
- **Robust Regression:** For applications where extreme values are measurement errors
- **Mixed Data Quality:** When some data points are less reliable

**Expected Trade-offs:**

*Benefits:*
- Less sensitive to outliers than MSE
- More robust parameter estimation
- Prevents single extreme values from dominating loss

*Trade-offs:*
- More complex loss computation
- Additional hyperparameter (δ) to tune
- May underfit if outliers contain important information
- Less interpretable than simple MSE

**Mathematical insight:** Huber loss behaves like MSE for small errors and like MAE for large errors, combining benefits of both.

## Grading Rubric

**Part A (4 points):**
- 2 points: Correct identification of learning rate increase
- 2 points: Clear reasoning about slow convergence

**Part B (3 points):**
- 1.5 points each for two valid considerations
- Bonus 0.5 points for additional insights

**Part C (3 points):**
- 1 point: Scenario identification
- 2 points: Trade-off analysis

## Related Concepts
- Hyperparameter tuning
- Learning rate scheduling
- Overfitting and regularization
- Robust loss functions
- Data size effects on training

## Reference to Material
Section 3.5.4 (exercises) and Huber's robust loss function formula (3.5.1)
