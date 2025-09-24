# Foundational Question 4: Backward Pass Purpose

**Difficulty Level:** Easy  
**Learning Objective:** Students will identify the primary purpose of the backward pass in neural networks  
**Format:** Multiple Choice  
**Estimated Time:** 50 seconds

## Question

The primary purpose of the backward pass (backpropagation) in neural network training is to:

A) Compute the network's predictions on new data  
B) Initialize the network weights to appropriate starting values  
C) Calculate gradients needed to update network parameters  
D) Evaluate the network's performance on validation data

## Answer

**Correct Answer:** C

## Explanation

The backward pass specifically calculates gradients (partial derivatives) of the loss function with respect to each parameter in the network. These gradients indicate how much each parameter should be adjusted to minimize the loss. The gradients are then used by optimization algorithms (like SGD or Adam) to update the parameters, enabling the network to learn from training data.

## Related Concepts

- Gradient descent
- Parameter updates
- Optimization algorithms
- Loss minimization