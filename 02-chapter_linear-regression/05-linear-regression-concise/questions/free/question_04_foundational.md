# Question 4: Optimizer Configuration

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Identify the standard optimizer used for linear regression training

## Question Text

Which optimization algorithm is commonly used for training linear regression models in the provided implementation?

A) Adam optimizer
B) RMSprop optimizer  
C) Stochastic Gradient Descent (SGD)
D) AdaGrad optimizer

## Correct Answer
C) Stochastic Gradient Descent (SGD)

## Detailed Explanation

**Correct Answer (C):** Stochastic Gradient Descent (SGD) is used in the material with a learning rate of 0.03.

**Why SGD is appropriate for linear regression:**
- Linear regression has a convex loss surface, so SGD will converge to the global minimum
- SGD is simple and effective for linear models
- No need for adaptive learning rates in this simple case
- Computationally efficient

**Framework implementations shown:**
- PyTorch: `torch.optim.SGD(self.parameters(), self.lr)`
- TensorFlow: `tf.keras.optimizers.SGD(self.lr)`
- MXNet: `gluon.Trainer(self.collect_params(), 'sgd', {'learning_rate': self.lr})`
- JAX: `optax.sgd(self.lr)`

**Why other optimizers are not necessary:**
- A, B, D) Adam, RMSprop, and AdaGrad are more sophisticated optimizers designed for complex non-convex problems. While they can work for linear regression, SGD is simpler and equally effective.

## Estimated Time to Answer
2-3 minutes

## Related Concepts/Topics
- Optimization algorithms
- Convex optimization
- Learning rate scheduling
- Framework optimizer implementations
