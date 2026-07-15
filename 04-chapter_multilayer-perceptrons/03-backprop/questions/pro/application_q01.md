# Application Question 1: Forward Propagation Implementation

**Difficulty Level:** Medium  
**Learning Objective:** Apply forward propagation calculations to a multi-layer neural network with specified activation functions  
**Format:** Short Answer/Coding  
**Estimated Time:** 4 minutes

## Question

Given a 3-layer neural network with the following specifications:
- Input layer: 4 neurons
- Hidden layer 1: 6 neurons with ReLU activation
- Hidden layer 2: 3 neurons with Sigmoid activation  
- Output layer: 2 neurons with Softmax activation

**Scenario:** You receive an input vector x = [0.5, -0.2, 0.8, -0.1]

**Task:** Implement the forward propagation calculation for this network. Assume the following weight matrices and bias vectors are given:
- W1 (4×6), b1 (6×1)
- W2 (6×3), b2 (3×1)  
- W3 (3×2), b3 (2×1)

Write the computational steps in pseudocode or Python, showing how you would compute the final output probabilities.

## Answer

```python
# Forward propagation implementation
def forward_propagation(x, W1, b1, W2, b2, W3, b3):
    # Layer 1: Linear transformation + ReLU
    z1 = np.dot(x, W1) + b1
    a1 = np.maximum(0, z1)  # ReLU activation
    
    # Layer 2: Linear transformation + Sigmoid
    z2 = np.dot(a1, W2) + b2
    a2 = 1 / (1 + np.exp(-z2))  # Sigmoid activation
    
    # Layer 3: Linear transformation + Softmax
    z3 = np.dot(a2, W3) + b3
    exp_z3 = np.exp(z3 - np.max(z3))  # Numerical stability
    a3 = exp_z3 / np.sum(exp_z3)  # Softmax activation
    
    return a3, (z1, a1, z2, a2, z3)  # Return output and intermediate values
```

## Explanation

The forward propagation process involves sequential application of linear transformations followed by activation functions. Key points:
1. **Linear Transformation:** Each layer computes z = a_prev @ W + b, where W is shaped (input_size × output_size)
2. **Activation Functions:** Applied element-wise to introduce non-linearity
3. **Intermediate Storage:** Values (z1, a1, z2, a2, z3) must be cached for backpropagation
4. **Numerical Stability:** Softmax uses the max subtraction trick to prevent overflow

## Related Concepts

- Matrix multiplication
- Activation functions
- Numerical stability
- Computational graphs