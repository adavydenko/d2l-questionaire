# Question 2: Foundational Understanding

## Question Details
- **Question Number**: 2
- **Type**: True/False with Explanation
- **Difficulty Level**: Easy
- **Learning Objective**: Test understanding of automatic differentiation and backpropagation in custom modules
- **Estimated Time**: 4 minutes

## Question

**True or False**: When creating a custom module in deep learning frameworks, you must manually implement both the forward propagation method and the backward propagation (gradient calculation) method.

## Answer
**Correct Answer**: False

## Detailed Explanation

**Why the statement is False**:
Modern deep learning frameworks provide **automatic differentiation** capabilities that handle backpropagation automatically. When creating custom modules, developers only need to:

1. **Define the constructor (`__init__`)**: Initialize parameters and sub-modules
2. **Implement forward propagation**: Define how input `X` is transformed to output in the `forward()` method (PyTorch/MXNet) or `__call__()`/`call()` method (JAX/TensorFlow)

The framework automatically:
- Tracks computational graphs during forward passes
- Computes gradients using automatic differentiation
- Handles parameter updates during optimization

**Key Benefits**:
- Simplifies module development
- Reduces implementation errors
- Allows focus on architecture design rather than gradient mechanics
- Enables complex control flow in forward passes without manual gradient computation

## Related Concepts
- Automatic differentiation (Section 2.5)
- Computational graphs
- Parameter management
- Framework-specific base classes (nn.Module, nn.Block, tf.keras.Model)

## Real-world Application
This automatic differentiation capability enables researchers to rapidly prototype complex architectures and experiment with novel layer designs without worrying about gradient implementation details.