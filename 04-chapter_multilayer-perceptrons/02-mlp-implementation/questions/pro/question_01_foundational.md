# Question 1: MLP Conceptual Understanding

## Question Details
- **Question Number:** 1
- **Type:** Multiple Choice
- **Difficulty Level:** Easy
- **Learning Objective:** Understand the key conceptual difference between MLPs and simple linear models
- **Estimated Time:** 3 minutes
- **Related Concepts:** Neural network architecture, layer concatenation, model complexity

## Question Text

What is the primary conceptual difference between a Multilayer Perceptron (MLP) and a simple linear model when processing Fashion-MNIST data?

A) MLPs use different loss functions than linear models
B) MLPs concatenate multiple layers with nonlinear activations between them
C) MLPs require larger batch sizes for training
D) MLPs use different optimization algorithms
E) MLPs only work with image data

## Answer Options
- A) MLPs use different loss functions than linear models
- B) MLPs concatenate multiple layers with nonlinear activations between them ✓
- C) MLPs require larger batch sizes for training
- D) MLPs use different optimization algorithms
- E) MLPs only work with image data

## Correct Answer
**B) MLPs concatenate multiple layers with nonlinear activations between them**

## Detailed Explanation

**Correct Answer (B):** This is the fundamental architectural difference. MLPs stack multiple layers (typically with nonlinear activation functions like ReLU) to create more complex decision boundaries, while simple linear models have only one linear transformation from input to output.

**Why other options are incorrect:**
- **A)** Both MLPs and linear models can use the same loss functions (e.g., cross-entropy for classification)
- **C)** Batch size is a hyperparameter independent of model architecture
- **D)** Both can use the same optimization algorithms (e.g., SGD, Adam)
- **E)** MLPs can work with any type of tabular or structured data, not just images

**Reference:** The chapter emphasizes that "concatenating multiple layers" is the key conceptual difference, transforming the simple linear model X@W + b into a multi-layer architecture with intermediate nonlinear transformations.
