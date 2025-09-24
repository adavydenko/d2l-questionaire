# Question 10: Application - Practical Model Complexity Decisions

## Question Details
- **Question Number:** 10
- **Type:** Decision-Making Scenario
- **Difficulty Level:** Medium
- **Estimated Time:** 8 minutes

## Learning Objective
Test ability to make practical decisions about model complexity based on empirical results and understanding of overfitting/underfitting trade-offs.

## Question Text
You are developing a recommendation system for an e-commerce website. You've tested polynomial regression models of different degrees on your dataset of 10,000 user-item interactions. Here are your results:

| Model Degree | Parameters | Training MSE | Validation MSE | Training Time |
|--------------|------------|--------------|----------------|---------------|
| d=1 (Linear) | 50         | 2.45         | 2.52          | 2 seconds     |
| d=2          | 200        | 1.83         | 1.91          | 8 seconds     |
| d=3          | 500        | 1.24         | 1.45          | 25 seconds    |
| d=4          | 1,000      | 0.87         | 1.52          | 65 seconds    |
| d=5          | 2,000      | 0.45         | 1.73          | 180 seconds   |
| d=6          | 4,000      | 0.23         | 2.14          | 420 seconds   |

**Business constraints:**
- Model must update recommendations in real-time (< 100ms inference)
- Retraining happens daily with new user data
- Accuracy is important for user engagement

**Answer the following:**

1. **Identify the optimal model degree and justify your choice.** (4 points)

2. **Explain what you observe happening as degree increases.** (3 points)

3. **What would you recommend if the business suddenly had access to 1 million user interactions instead of 10,000?** (3 points)

## Correct Answer

### 1. Optimal model selection - Degree 3 (4 points):

**Choice: d=3 polynomial model**

**Justification:**
- **Best generalization:** Lowest validation MSE (1.45) indicates best performance on unseen data
- **Acceptable complexity:** 500 parameters manageable for daily retraining (25 seconds)
- **Good training performance:** Training MSE of 1.24 shows model captures patterns well
- **Sweet spot:** Balances underfitting (d=1,2) and overfitting (d=4,5,6) concerns

**Why not other degrees:**
- d=1,2: Higher validation error indicates underfitting
- d=4,5,6: Validation error increases despite lower training error (overfitting)

### 2. Observations as degree increases (3 points):

**Training MSE pattern:** Consistently decreases with higher degree (0.45 → 0.23)
- Higher-degree polynomials can always achieve equal or better fit on training data
- Eventually approaches perfect fit (memorization)

**Validation MSE pattern:** U-shaped curve with minimum at d=3
- **Decreases initially** (d=1→2→3): Model learns more relevant patterns
- **Increases later** (d=4→5→6): Model starts overfitting to training noise

**Generalization gap:** Widens dramatically after d=3
- d=3: Gap = 1.45 - 1.24 = 0.21
- d=6: Gap = 2.14 - 0.23 = 1.91

### 3. Recommendation for 1M samples (3 points):

**Likely choice: Higher degree model (d=4 or d=5)**

**Reasoning:**
- **More data supports complexity:** 1M samples can better constrain higher-degree models
- **Reduced overfitting risk:** Larger dataset makes spurious pattern learning less likely
- **Better pattern capture:** Complex user behaviors may require more expressive models

**Validation approach:**
- Re-run the same experiment with 1M samples
- Expect the optimal degree to shift higher (d=4 or d=5)
- Monitor both generalization gap and absolute validation performance

## Detailed Explanation

**The Classic Bias-Variance Trade-off:**
- **Low degrees:** High bias (underfitting), low variance
- **High degrees:** Low bias, high variance (overfitting)
- **Optimal degree:** Minimizes total error = bias² + variance + noise

**Practical considerations:**
- Training time increases significantly with complexity
- Real-time inference requirements favor simpler models
- Daily retraining means training efficiency matters

**Why d=3 is optimal here:**
- Captures non-linear user-item relationships
- Doesn't overfit to specific user behaviors
- Computationally efficient for business constraints

## Related Concepts
- Polynomial regression complexity
- Bias-variance decomposition
- Model selection with business constraints
- Computational efficiency trade-offs

## Reference to Source Material
From d2l.ai Chapter: "Higher-degree polynomials can achieve lower training error but increase generalization gap."