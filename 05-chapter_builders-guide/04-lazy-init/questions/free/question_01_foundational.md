# Question 1: Foundational - Definition of Lazy Initialization

## Question Details
- **Question Number:** 1
- **Question Type:** Multiple Choice
- **Difficulty Level:** Easy
- **Learning Objective:** Define and identify the core concept of lazy initialization in deep learning frameworks
- **Estimated Time:** 2-3 minutes
- **Related Concepts:** Parameter initialization, network construction, deep learning frameworks

## Question

What is lazy initialization in the context of deep learning frameworks?

A) A method to reduce computational complexity by skipping certain layers during training
B) The practice of deferring parameter allocation and initialization until the first forward pass with actual data
C) A technique to initialize parameters with smaller random values to prevent vanishing gradients
D) An optimization that delays gradient computation until the backward pass

## Correct Answer
**B) The practice of deferring parameter allocation and initialization until the first forward pass with actual data**

## Detailed Explanation

**Correct Answer (B):** Lazy initialization is a framework feature that delays the concrete allocation and initialization of network parameters (weights and biases) until the first time actual data is passed through the model. This allows the framework to automatically infer the shapes and sizes of each layer based on the input data dimensions.

**Why other options are incorrect:**
- **A)** This describes layer skipping or pruning techniques, not lazy initialization
- **C)** This describes initialization strategies (like Xavier/He initialization), not the timing of when initialization occurs
- **D)** This describes aspects of automatic differentiation, not parameter initialization timing

## Key Concept
Lazy initialization eliminates the need to explicitly specify input and output dimensions for every layer during network construction, making model definition more flexible and less error-prone.

## Reference
Based on D2L.ai Chapter: "The framework defers initialization, waiting until the first time data is passed through the model, to infer the sizes of each layer on the fly."
