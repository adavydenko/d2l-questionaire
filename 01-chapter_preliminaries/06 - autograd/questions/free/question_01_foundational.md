# Question 1: Foundational - Basic Concept Understanding

**Difficulty Level:** Easy  
**Learning Objective:** Test basic understanding of automatic differentiation definition and purpose  
**Question Type:** Multiple Choice  
**Estimated Time:** 2-3 minutes  

## Question:
What is the primary purpose of automatic differentiation (autograd) in deep learning?

A) To automatically optimize neural network architectures  
B) To calculate derivatives for optimization algorithms in deep networks  
C) To automatically generate training data for neural networks  
D) To compress neural network models for deployment  

## Correct Answer:
B) To calculate derivatives for optimization algorithms in deep networks

## Detailed Explanation:
**Correct Answer (B):** Automatic differentiation is specifically designed to calculate derivatives efficiently and accurately for optimization algorithms used in training deep neural networks. It builds a computational graph to track dependencies and applies the chain rule backwards through the graph (backpropagation) to compute gradients needed for optimization.

**Why other options are incorrect:**
- A) Autograd doesn't optimize architectures - it computes gradients for given architectures
- C) Autograd doesn't generate data - it computes derivatives of existing computations
- D) Autograd is not related to model compression - it's about gradient computation

## Related Concepts/Topics:
- Computational graphs
- Backpropagation
- Chain rule
- Optimization algorithms
- Deep learning training process

## Reference:
Based on the chapter's introduction explaining that autograd "calculates derivatives for optimization algorithms in deep networks" and "builds a computational graph to track dependencies."