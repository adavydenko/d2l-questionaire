# Question 6: Forward Pass Implementation

## Question Details
- **Question Number:** 6
- **Type:** Short Answer with Calculation
- **Difficulty Level:** Medium
- **Learning Objective:** Apply understanding of forward pass mechanics to trace data flow
- **Estimated Time:** 10 minutes
- **Related Concepts:** Matrix operations, activation functions, data reshaping, forward propagation

## Question Text

You are implementing the forward pass for a Fashion-MNIST MLP from scratch. Given the following:

**Input:** A single Fashion-MNIST image (28×28)
**Architecture:** 784 → 256 → 10 (ReLU activation)
**Current tensors:**
- X: Input batch of shape (32, 28, 28) - 32 images
- W1: Weight matrix (784, 256)
- b1: Bias vector (256,)
- W2: Weight matrix (256, 10) 
- b2: Bias vector (10,)

**Questions:**
1. What shape will X have after reshaping for the first layer?
2. What are the shapes of the intermediate results after each operation?
3. Write the mathematical expressions for each step of the forward pass
4. What potential issue might arise if you forget the ReLU activation?

## Answer Key

**1. Shape after reshaping:**
- Original X: (32, 28, 28)
- Reshaped X: (32, 784) - flattened last two dimensions

**2. Intermediate shapes:**
- X_flat: (32, 784)
- Z1 = X_flat @ W1 + b1: (32, 256)
- H = ReLU(Z1): (32, 256)
- Z2 = H @ W2 + b2: (32, 10)
- Output: (32, 10)

**3. Mathematical expressions:**
```
X_flat = X.reshape(32, -1)  # or X.view(32, -1) in PyTorch
Z1 = X_flat @ W1 + b1
H = max(0, Z1)  # ReLU activation
Z2 = H @ W2 + b2
Output = Z2
```

**4. Issue without ReLU:**
Without ReLU activation, the network becomes equivalent to a single linear layer due to the mathematical property that compositions of linear transformations are linear.

## Detailed Explanation

**Shape transformations:**
The reshaping step is crucial - Fashion-MNIST images (28×28) must be flattened to 784-dimensional vectors for the dense layer. Broadcasting ensures bias addition works correctly.

**Mathematical flow:**
1. **Flatten:** Convert 2D images to 1D vectors for compatibility with dense layers
2. **First linear transformation:** Z1 = XW1 + b1 maps 784 features to 256 hidden units
3. **Nonlinearity:** ReLU activation introduces nonlinearity, enabling complex pattern learning
4. **Second linear transformation:** Z2 = HW2 + b2 maps 256 hidden units to 10 class scores

**Critical importance of ReLU:**
Without activation functions, the entire network reduces to:
```
Output = ((X @ W1 + b1) @ W2 + b2) = X @ (W1 @ W2) + (b1 @ W2 + b2)
```
This is mathematically equivalent to a single linear layer, eliminating the benefit of depth.

**Implementation considerations:**
- Batch processing: All operations handle batches (dimension 0)
- Memory efficiency: In-place operations where possible
- Numerical stability: ReLU helps avoid vanishing gradients compared to sigmoid/tanh
