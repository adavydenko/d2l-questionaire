# Question 1: Automatic Differentiation Definition

## Question Details
- **Question Type**: Multiple Choice
- **Difficulty Level**: Easy (Foundational)
- **Learning Objective**: Students will be able to define automatic differentiation and identify its core purpose in deep learning
- **Estimated Time**: 3 minutes

## Question

What is **automatic differentiation (autograd)** in the context of deep learning?

A) A manual process of calculating derivatives using symbolic math
B) An automated process of calculating derivatives by constructing computational graphs and applying backpropagation
C) A technique for optimizing neural network architectures
D) A method for preprocessing data before training neural networks

## Answer

**Correct Answer**: B) An automated process of calculating derivatives by constructing computational graphs and applying backpropagation

## Explanation

**Correct Answer (B)**: Automatic differentiation (autograd) is indeed the automated process of calculating derivatives. It works by:
- Constructing a computational graph that tracks dependencies between values
- Using backpropagation to apply the chain rule backward through this graph
- Eliminating the tedium and error-proneness of manual differentiation for complex models

**Why other answers are incorrect**:
- **A)** Manual calculation contradicts the "automatic" aspect of autograd
- **C)** While autograd enables optimization, it's specifically about derivative calculation, not architecture optimization
- **D)** Autograd is used during training for gradient computation, not for data preprocessing

## Related Concepts
- Computational graphs
- Backpropagation algorithm
- Chain rule in calculus
- Gradient-based optimization
- Deep learning frameworks (PyTorch, TensorFlow, etc.)

## Reference Material
Based on d2l.ai Chapter: Automatic Differentiation

---
*MiniMax Agent - Educational Content Creator*