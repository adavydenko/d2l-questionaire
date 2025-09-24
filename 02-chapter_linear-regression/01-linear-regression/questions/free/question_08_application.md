# Question 8: Application - Hyperparameter vs Parameter Distinction

**Difficulty Level:** Medium  
**Question Type:** Classification Exercise  
**Learning Objective:** Test understanding of the distinction between parameters and hyperparameters  
**Estimated Time:** 4 minutes

## Question

Classify each of the following as either a "Parameter" or "Hyperparameter" in the context of training a linear regression model:

1. Weight vector (w)
2. Learning rate (η)
3. Bias term (b)
4. Minibatch size
5. Number of training epochs
6. Individual feature coefficients
7. Gradient clipping threshold

## Correct Answer

**Parameters:**
1. Weight vector (w) - ✓
3. Bias term (b) - ✓
6. Individual feature coefficients - ✓

**Hyperparameters:**
2. Learning rate (η) - ✓
4. Minibatch size - ✓
5. Number of training epochs - ✓
7. Gradient clipping threshold - ✓

## Explanation

**Parameters** are learned during training through the optimization process:
- **Weight vector (w)**: Automatically updated via gradient descent
- **Bias term (b)**: Learned alongside weights through backpropagation
- **Individual feature coefficients**: These are components of the weight vector

**Hyperparameters** are set before training and control the learning process:
- **Learning rate (η)**: Controls step size in gradient descent - must be chosen by user
- **Minibatch size**: Determines how many examples to use per update - set by user
- **Number of training epochs**: How many times to iterate through the dataset - chosen by user
- **Gradient clipping threshold**: If used, this prevents exploding gradients - user-defined

**Key Distinction:** Parameters are learned automatically, hyperparameters require manual tuning or automated search.

## Related Concepts
- Model training process
- Hyperparameter optimization
- Validation methodology

## Reference
D2L Chapter: Linear Regression - Hyperparameters section