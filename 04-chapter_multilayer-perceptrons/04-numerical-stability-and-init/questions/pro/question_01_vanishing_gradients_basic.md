# Question 1: Vanishing Gradients - Basic Understanding

## Question Details
- **Question Type:** Multiple Choice
- **Difficulty Level:** Easy (Foundational)
- **Learning Objective:** Test basic understanding of vanishing gradient problem definition and causes
- **Estimated Time:** 3-5 minutes
- **Related Concepts:** Numerical stability, gradient computation, deep neural networks

## Question Text

What is the primary characteristic of the vanishing gradient problem in deep neural networks?

**A)** Gradients become excessively large, causing model parameters to oscillate wildly

**B)** Gradients become excessively small, making parameter updates negligible and learning extremely slow

**C)** Gradients become zero exactly, stopping all learning immediately

**D)** Gradients alternate between positive and negative values unpredictably

## Correct Answer
**B)** Gradients become excessively small, making parameter updates negligible and learning extremely slow

## Detailed Explanation

### Correct Answer (B)
The vanishing gradient problem occurs when gradients become excessively small as they propagate backward through the layers of a deep neural network. This happens because the gradient of the output with respect to weights in earlier layers is computed as a product of many matrices (one for each layer). When these matrices have small eigenvalues (often due to activation functions like sigmoid), their product becomes exponentially small, leading to tiny gradients that result in negligible parameter updates and extremely slow or stalled learning.

### Why Other Options Are Incorrect
- **Option A:** This describes the exploding gradient problem, not vanishing gradients
- **Option C:** Gradients rarely become exactly zero; they become very close to zero but not precisely zero
- **Option D:** This describes gradient instability but not specifically the vanishing gradient problem

### Mathematical Context
The gradient is computed as a product of L-l matrices: ∂o/∂W^(l) = M^(L) × M^(L-1) × ... × M^(l+1) × v^(l)

When each matrix M has eigenvalues less than 1, the product becomes exponentially small with increasing depth.

### Real-World Impact
This problem was particularly severe in early deep learning with sigmoid activation functions, where gradients would vanish for inputs far from zero, effectively preventing training of deep networks.