# Foundational Question 3: Backpropagation Definition

**Difficulty Level:** Easy  
**Learning Objective:** Students will recognize the correct definition of backpropagation  
**Format:** True/False  
**Estimated Time:** 30 seconds

## Question

True or False: Backpropagation is an algorithm that computes gradients of the loss function with respect to network parameters by applying the chain rule in reverse order through the network.

## Answer

**Correct Answer:** True

## Explanation

This statement correctly defines backpropagation. The algorithm uses the chain rule of calculus to efficiently compute gradients by starting from the output layer (where the loss is computed) and working backwards through each layer. This reverse-order computation allows us to calculate how much each parameter contributed to the total loss, enabling effective parameter updates during training.

## Related Concepts

- Chain rule
- Gradient computation
- Loss function
- Parameter updates