# Question 2: Loss Function Selection

**Question Type:** Fill-in-the-blank  
**Difficulty Level:** Easy  
**Learning Objective:** Recall the appropriate loss function for linear regression tasks

## Question Text

In linear regression, the most commonly used loss function is **Mean Squared Error (MSE)**. Answer the following:

1. Write out the full name that the abbreviation MSE stands for (three words).
2. Write the exact PyTorch class name used to compute this loss (from the `torch.nn` module, including parentheses but no arguments).
3. Write the exact TensorFlow/Keras class name used to compute this loss (from the `tf.keras.losses` module, including parentheses but no arguments).

## Correct Answer
1. Mean Squared Error
2. `nn.MSELoss()`
3. `tf.keras.losses.MeanSquaredError()`

## Detailed Explanation

The **Mean Squared Error (MSE)** is the standard loss function for linear regression because:
1. It penalizes larger errors more heavily (quadratic penalty)
2. It has nice mathematical properties (differentiable everywhere)
3. It leads to the least squares solution
4. It's computationally efficient

**Framework implementations:**
- PyTorch: `nn.MSELoss()`
- TensorFlow: `tf.keras.losses.MeanSquaredError()`
- MXNet: `gluon.loss.L2Loss()`
- JAX: `optax.l2_loss()`

The MSE formula is: MSE = (1/n) * Σ(y_true - y_pred)²

## Estimated Time to Answer
1-2 minutes

## Related Concepts/Topics
- Loss functions in machine learning
- Regression vs classification metrics
- Framework-specific implementations
- Mathematical optimization
