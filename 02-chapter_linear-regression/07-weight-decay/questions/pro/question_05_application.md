# Question 5: Training Curve Analysis

## Question Details
- **Question Number:** 5
- **Question Type:** Scenario-based Analysis (Short Answer)
- **Difficulty Level:** Medium
- **Learning Objective:** Test ability to analyze and interpret training curves with weight decay
- **Estimated Time:** 8 minutes

## Question

You are training a neural network on a dataset with 500 training examples and 200 validation examples. Below are the training results for three different weight decay values after 20 epochs:

**Configuration A (λ = 0):**
- Training Loss: 0.12
- Validation Loss: 0.45
- Training Accuracy: 92%
- Validation Accuracy: 78%

**Configuration B (λ = 0.01):**
- Training Loss: 0.18
- Validation Loss: 0.25
- Training Accuracy: 88%
- Validation Accuracy: 85%

**Configuration C (λ = 0.1):**
- Training Loss: 0.35
- Validation Loss: 0.33
- Training Accuracy: 82%
- Validation Accuracy: 81%

**Answer the following questions:**

1. Which configuration shows the strongest signs of overfitting? Explain your reasoning.
2. Which configuration would you choose for deployment and why?
3. What would you recommend if you wanted to explore further improvements?
4. Explain the trade-offs observed as λ increases from 0 to 0.1.

## Answer

**1. Which configuration shows the strongest signs of overfitting?**

**Configuration A (λ = 0)** shows the strongest signs of overfitting because:
- Large gap between training and validation performance (92% vs 78% accuracy)
- Training loss much lower than validation loss (0.12 vs 0.45)
- The model performs very well on training data but poorly generalizes to unseen data
- This classic overfitting pattern occurs when no regularization is applied

**2. Which configuration would you choose for deployment?**

**Configuration B (λ = 0.01)** would be the best choice because:
- Best validation accuracy (85%) indicates good generalization
- Reasonable balance between training and validation performance
- Smallest validation loss (0.25) suggests best performance on unseen data
- The gap between training and validation metrics is moderate and acceptable

**3. What would you recommend for further improvements?**

Several strategies could be explored:
- **Fine-tune λ**: Try values between 0.01 and 0.05 to find the optimal balance
- **Cross-validation**: Use k-fold CV to get more robust estimates of performance
- **More data**: Collect additional training examples if possible
- **Other regularization**: Combine weight decay with dropout, batch normalization
- **Architecture changes**: Experiment with different model complexities
- **Learning rate schedule**: Adjust learning rate decay strategies

**4. Trade-offs as λ increases from 0 to 0.1:**

- **Bias-Variance Trade-off**: Higher λ increases bias but reduces variance
- **Training vs Validation Gap**: The performance gap decreases (good) but overall performance may decline
- **Model Complexity**: Higher λ forces simpler models with smaller weights
- **Convergence**: Very high λ (0.1) may prevent the model from fitting even the training data well
- **Generalization**: Moderate λ improves generalization, but excessive λ can cause underfitting

## Related Concepts/Topics
- Overfitting detection
- Model selection using validation sets
- Bias-variance trade-off
- Hyperparameter tuning
- Cross-validation

## Reference
Based on content from "Dive into Deep Learning" Chapter 3.7: Weight Decay