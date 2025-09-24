# Question 1: Basic Softmax Function Understanding

**Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Test basic understanding of the softmax function and its purpose

## Question:
What is the primary purpose of the softmax function in multiclass classification?

A) To convert raw scores into a probability distribution  
B) To reduce the dimensionality of input features  
C) To apply non-linear transformations to hidden layers  
D) To compute the gradient of the loss function  

## Correct Answer:
A) To convert raw scores into a probability distribution

## Detailed Explanation:
**Correct Answer (A):** The softmax function takes a vector of raw scores (logits) and converts them into a probability distribution where each element is between 0 and 1, and all elements sum to 1. This makes it ideal for multiclass classification where we need to assign probabilities to different classes.

**Incorrect Answers:**
- **B)** Dimensionality reduction is typically handled by techniques like PCA or feature selection, not softmax
- **C)** Non-linear transformations in hidden layers are usually performed by activation functions like ReLU or sigmoid
- **D)** While softmax is used in the computation of gradients, its primary purpose is probability conversion

## Related Concepts:
- Probability distributions
- Multiclass classification
- Logits vs. probabilities
- Normalization techniques

**Estimated Time:** 2 minutes

**Reference:** Softmax function definition and mathematical properties from d2l.ai Chapter 4.1