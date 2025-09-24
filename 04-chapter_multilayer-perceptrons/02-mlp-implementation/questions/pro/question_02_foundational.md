# Question 2: Parameter Initialization

## Question Details
- **Question Number:** 2
- **Type:** True/False
- **Difficulty Level:** Easy
- **Learning Objective:** Recall proper parameter initialization techniques for MLPs
- **Estimated Time:** 2 minutes
- **Related Concepts:** Weight initialization, bias initialization, gradient tracking

## Question Text

True or False: In the MLP implementation for Fashion-MNIST, both weight matrices and bias vectors should be initialized with random values drawn from a normal distribution with mean=0 and standard deviation=0.01.

## Correct Answer
**False**

## Detailed Explanation

**Correct Answer: False**

According to the chapter implementation:
- **Weight matrices (W1, W2)** are initialized with random values from a normal distribution (mean=0, sigma=0.01)
- **Bias vectors (b1, b2)** are initialized with **zeros**, not random values

This is a standard practice in deep learning:
- **Weights:** Random initialization breaks symmetry and provides diversity in initial representations
- **Biases:** Zero initialization is common and sufficient since the random weights already provide asymmetry

**Implementation details from the chapter:**
- W1: shape (784, 256) - random normal initialization
- b1: shape (256,) - zero initialization  
- W2: shape (256, 10) - random normal initialization
- b2: shape (10,) - zero initialization

**Why this matters:** Proper initialization is crucial for gradient flow and convergence during training. Incorrect initialization can lead to vanishing/exploding gradients or symmetry problems.
