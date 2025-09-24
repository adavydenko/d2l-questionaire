# Foundational Question 7: Chain Rule Application

**Difficulty Level:** Easy  
**Learning Objective:** Students will recognize how the chain rule enables backpropagation  
**Format:** True/False  
**Estimated Time:** 35 seconds

## Question

True or False: The chain rule allows backpropagation to compute gradients efficiently by breaking complex derivatives into simpler, manageable parts that can be computed layer by layer.

## Answer

**Correct Answer:** True

## Explanation

This statement accurately describes how the chain rule enables efficient gradient computation in deep networks. Instead of computing complex derivatives directly, the chain rule allows us to decompose them into simpler partial derivatives that can be computed locally at each layer. This decomposition makes backpropagation computationally feasible for deep networks with many layers.

## Related Concepts

- Calculus
- Partial derivatives
- Gradient computation
- Layer-wise computation