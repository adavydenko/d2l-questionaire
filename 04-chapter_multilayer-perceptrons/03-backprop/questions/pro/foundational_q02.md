# Foundational Question 2: Matrix Operations in Forward Pass

**Difficulty Level:** Easy  
**Learning Objective:** Students will identify the basic mathematical operation performed in forward propagation  
**Format:** Fill-in-the-blank  
**Estimated Time:** 60 seconds

## Question

In the forward pass of a fully connected layer, the output is computed as:
output = _______ + bias, where the blank represents the core linear transformation.

## Answer

**Correct Answer:** input × weight (or weight × input, or matrix multiplication)

## Explanation

The fundamental operation in a fully connected layer's forward pass is matrix multiplication between the input and weight matrix, followed by adding the bias vector. This linear transformation (input × weight + bias) is then typically followed by a non-linear activation function. This matrix multiplication is what allows the layer to learn complex transformations of the input data.

## Related Concepts

- Linear transformation
- Matrix multiplication
- Bias terms
- Fully connected layers