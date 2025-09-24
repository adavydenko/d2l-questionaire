# Application Question 5: Dimensionality Transformation

**Difficulty Level:** Medium  
**Learning Objective:** Calculate dimensionality transformations across different types of neural network layers  
**Format:** Short Answer  
**Estimated Time:** 3 minutes

## Question

Design a neural network that transforms an input of shape (batch_size, 512) to an output of shape (batch_size, 10) using exactly 3 hidden layers with the following constraints:

**Constraints:**
- First hidden layer must reduce dimensionality by exactly 50%
- Second hidden layer must use 128 neurons
- Third hidden layer must reduce the previous layer's output by 75%
- Include appropriate activation functions for a classification task

**Task:** Specify the exact architecture including layer sizes, and verify that the dimensions work correctly.

## Answer

**Network Architecture:**
```
Input Layer: (batch_size, 512)
Hidden Layer 1: (batch_size, 256) with ReLU activation [50% reduction: 512 → 256]
Hidden Layer 2: (batch_size, 128) with ReLU activation [constraint requirement]  
Hidden Layer 3: (batch_size, 32) with ReLU activation [75% reduction: 128 → 32]
Output Layer: (batch_size, 10) with Softmax activation [classification]
```

**Dimension Verification:**
```
512 → 256 (Hidden 1): 256 = 512 × 0.5 ✓
256 → 128 (Hidden 2): Required constraint ✓  
128 → 32 (Hidden 3): 32 = 128 × 0.25 (75% reduction) ✓
32 → 10 (Output): Classification requirement ✓
```

**Weight Matrix Dimensions:**
- W1: 512 × 256, b1: 256
- W2: 256 × 128, b2: 128
- W3: 128 × 32, b3: 32
- W4: 32 × 10, b4: 10

## Explanation

Dimensionality design requires careful planning:
1. **Constraint Satisfaction:** Each layer must meet specified requirements
2. **Matrix Compatibility:** Output of layer i must match input of layer i+1
3. **Activation Choice:** ReLU for hidden layers, Softmax for classification
4. **Parameter Count:** Total parameters = sum of all weight matrices and biases

## Related Concepts

- Network architecture design
- Matrix dimensions
- Parameter counting
- Activation functions