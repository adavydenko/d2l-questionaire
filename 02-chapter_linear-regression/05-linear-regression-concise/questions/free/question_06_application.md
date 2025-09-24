# Question 6: Framework Comparison

**Question Type:** Scenario-based Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Analyze differences between framework implementations

## Question Text

You are implementing linear regression across different frameworks. Which of the following statements about framework-specific differences is MOST accurate?

A) All frameworks use identical syntax for defining linear layers
B) Parameter access methods are standardized across all frameworks  
C) Loss function implementations vary in naming but serve the same mathematical purpose
D) Optimizer configuration is identical across all frameworks

## Correct Answer
C) Loss function implementations vary in naming but serve the same mathematical purpose

## Detailed Explanation

**Correct Answer (C):** While the mathematical function is identical (Mean Squared Error), frameworks use different naming conventions:
- PyTorch: `nn.MSELoss()`
- TensorFlow: `tf.keras.losses.MeanSquaredError()`
- MXNet: `gluon.loss.L2Loss()`
- JAX: `optax.l2_loss()`

All compute the same MSE formula but with different APIs.

**Why other answers are incorrect:**

**A) Layer syntax varies:**
- PyTorch: `nn.LazyLinear(1)`
- TensorFlow: `tf.keras.layers.Dense(1)`
- MXNet: `nn.Dense(1)`
- JAX: `nn.Dense(1)` (but different module structure)

**B) Parameter access differs:**
- PyTorch: `self.net.weight.data`, `self.net.bias.data`
- TensorFlow: `self.get_weights()[0]`, `self.get_weights()[1]`
- MXNet: `self.net.weight.data()`, `self.net.bias.data()`
- JAX: `state.params['net']['kernel']`, `state.params['net']['bias']`

**D) Optimizer configuration varies:**
- PyTorch: `torch.optim.SGD(self.parameters(), self.lr)`
- TensorFlow: `tf.keras.optimizers.SGD(self.lr)`
- MXNet: `gluon.Trainer(...)`
- JAX: `optax.sgd(self.lr)`

## Estimated Time to Answer
4-5 minutes

## Related Concepts/Topics
- Framework ecosystem differences
- API design patterns
- Cross-framework compatibility
- Software abstraction levels
