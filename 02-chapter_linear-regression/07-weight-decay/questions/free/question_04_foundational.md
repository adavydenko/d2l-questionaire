# Question 4: Regularization Parameter Lambda

**Question Type**: Multiple Choice  
**Difficulty Level**: Easy  
**Learning Objective**: Understand the role of the regularization parameter λ

## Question Text

In the weight decay formula L(w,b) + (λ/2) × ‖w‖², what happens when the regularization parameter λ is increased?

A) The model becomes more complex and prone to overfitting  
B) The weights become larger and less constrained  
C) The model becomes simpler with smaller weights  
D) The learning rate automatically increases  

## Correct Answer
**C) The model becomes simpler with smaller weights**

## Answer Explanations

**Correct (C)**: A larger λ value increases the penalty on large weights, forcing the optimization algorithm to find solutions with smaller weights. This results in a simpler model that is less likely to overfit.

**Mathematical Intuition**:
- When λ = 0: No regularization, weights can grow large
- When λ is small: Mild penalty, some constraint on weights
- When λ is large: Strong penalty, weights forced to be very small

**Incorrect Options**:
- **A)** Opposite effect - larger λ makes the model simpler and less prone to overfitting
- **B)** Opposite effect - larger λ constrains weights more, making them smaller
- **D)** λ doesn't directly affect the learning rate; these are separate hyperparameters

## Practical Implications

- **Too small λ**: May not prevent overfitting effectively
- **Too large λ**: May lead to underfitting by oversimplifying the model
- **Optimal λ**: Usually found through validation set tuning

## Estimated Time
2-3 minutes

## Related Concepts
- Hyperparameter tuning
- Bias-variance tradeoff
- Model complexity
- Overfitting vs underfitting
- Validation set selection