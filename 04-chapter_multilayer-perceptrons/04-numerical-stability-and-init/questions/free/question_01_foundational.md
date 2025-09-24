# Question 1: Foundational - Multiple Choice

**Difficulty Level:** Easy
**Question Type:** Multiple Choice
**Learning Objective:** Test basic understanding of vanishing gradient problem
**Estimated Time:** 3 minutes

## Question

Which of the following best describes the vanishing gradient problem in deep neural networks?

A) Gradients become too large during backpropagation, causing parameter updates to explode
B) Gradients become progressively smaller as they propagate backward through many layers, making it difficult to train early layers
C) Gradients oscillate between positive and negative values during training
D) Gradients remain constant throughout all layers of the network

## Correct Answer
**B) Gradients become progressively smaller as they propagate backward through many layers, making it difficult to train early layers**

## Explanation

**Correct Answer (B):** This accurately describes the vanishing gradient problem. During backpropagation, gradients are computed as a product of matrices (∂h^(L)/∂h^(L-1) × ... × ∂h^(l+1)/∂h^(l)). When these matrices have small eigenvalues or when activation functions like sigmoid have small derivatives, the product becomes progressively smaller, making it nearly impossible to update parameters in early layers effectively.

**Incorrect Options:**
- **A)** This describes the exploding gradient problem, not vanishing gradients
- **C)** Gradient oscillation is a different issue related to learning rate and optimization dynamics
- **D)** Constant gradients would actually be ideal for training; the problem is when gradients approach zero

**Related Concepts:** 
- Backpropagation algorithm
- Chain rule of calculus
- Sigmoid activation function limitations
- Deep network training challenges

**Reference:** Section 5.4.1 - "Vanishing and Exploding Gradients" discusses how gradient computation involves matrix products that can lead to numerical instability.