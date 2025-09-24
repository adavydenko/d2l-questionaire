# Question 1: Tensor Fundamentals

**Question Type:** Multiple Choice
**Difficulty Level:** Easy
**Learning Objective:** Test understanding of basic tensor terminology and concepts
**Estimated Time:** 2 minutes

## Question

In the context of deep learning frameworks, what is the correct definition of a tensor?

A) A 2-dimensional array of numerical values, also known as a matrix
B) A 1-dimensional array of numerical values, also known as a vector
C) A (possibly multidimensional) array of numerical values that can be 1D (vector), 2D (matrix), or k-dimensional
D) A special data structure that only exists in PyTorch

## Correct Answer
**C) A (possibly multidimensional) array of numerical values that can be 1D (vector), 2D (matrix), or k-dimensional**

## Detailed Explanation

**Correct Answer (C):** This is the comprehensive and accurate definition. A tensor is a generalization that encompasses:
- 1-dimensional case: called a vector
- 2-dimensional case: called a matrix  
- k > 2 dimensions: called a kth-order tensor

**Why other answers are incorrect:**
- **A)** Too restrictive - tensors are not limited to 2 dimensions
- **B)** Too restrictive - tensors are not limited to 1 dimension
- **D)** Incorrect - tensors exist in all major deep learning frameworks (PyTorch, MXNet, JAX, TensorFlow)

**Reference:** Chapter 2.1.1 - "A tensor represents a (possibly multidimensional) array of numerical values"

## Related Concepts
- N-dimensional arrays
- Vector and matrix terminology
- Deep learning framework data structures
- NumPy ndarray relationship