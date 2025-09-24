# Question 7: Training Loop Analysis

**Question Type:** Practical Problem  
**Difficulty Level:** Medium  
**Learning Objective:** Apply understanding of training process to troubleshoot common issues

## Question Text

A student implements linear regression using the high-level API approach but gets poor results after training. Given the following training setup, identify potential issues and suggest improvements:

```python
model = LinearRegression(lr=10.0)  # Learning rate = 10.0
data = d2l.SyntheticRegressionData(w=torch.tensor([2, -3.4]), b=4.2)
trainer = d2l.Trainer(max_epochs=1)  # Only 1 epoch
trainer.fit(model, data)
```

The student reports that the loss increases during training instead of decreasing.

## Correct Answer

**Primary Issues Identified:**

1. **Learning rate too high (10.0):** This is likely causing the optimizer to overshoot the minimum, leading to divergence
2. **Too few epochs (1):** Insufficient training time for convergence

**Suggested Improvements:**

1. **Reduce learning rate:** Use lr=0.03 (as shown in the material) or start with 0.01-0.1 range
2. **Increase epochs:** Use at least 3-10 epochs for proper convergence
3. **Add monitoring:** Track loss values to verify convergence behavior

## Detailed Explanation

**Learning Rate Analysis:**
- Learning rate of 10.0 is extremely high for linear regression
- In gradient descent: new_param = old_param - lr * gradient
- High learning rate causes large parameter updates, potentially jumping over the minimum
- **Result:** Loss oscillates or increases instead of decreasing

**Training Duration:**
- 1 epoch may not provide enough gradient updates for convergence
- Linear regression typically converges quickly, but still needs multiple iterations
- **Rule of thumb:** Start with 3-10 epochs and monitor loss

**Corrected Implementation:**
```python
model = LinearRegression(lr=0.03)  # Reasonable learning rate
trainer = d2l.Trainer(max_epochs=3)  # Sufficient training time
trainer.fit(model, data)
```

**Additional Debugging:**
- Plot loss curves during training
- Check parameter values before/after training
- Verify data preprocessing and scaling

## Estimated Time to Answer
6-7 minutes

## Related Concepts/Topics
- Hyperparameter tuning
- Learning rate selection
- Training convergence
- Gradient descent dynamics
- Model debugging strategies
