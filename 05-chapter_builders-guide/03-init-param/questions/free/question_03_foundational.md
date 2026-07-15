# Question 3: Foundational - Built-in Initialization Methods

## Question Details
- **Question Number**: 3
- **Difficulty Level**: Easy
- **Question Type**: Fill in the blank
- **Learning Objective**: Identify common built-in initialization methods and their characteristics
- **Estimated Time**: 2 minutes
- **Related Concepts**: Normal distribution, constant initialization, Xavier initialization

## Question
Complete the following statements about common initialization methods:

1. Normal distribution initialization typically uses a mean of _______ and a standard deviation of _______.

2. In constant initialization, all weights are set to the same fixed scalar value (e.g., 1). Name the term that describes this type of value: _______ initialization. Biases are typically set to _______.

3. Xavier (Glorot) initialization is designed to maintain similar _______ of activations and gradients across layers.

## Answer
**Correct Answers**:
1. **0**, **0.01** (or any small positive value; 0.01 is the standard example used in the chapter)
2. **constant**, **zero**
3. **variance** (or scale)

## Explanation
1. **Normal initialization** typically uses mean=0 and a small standard deviation (commonly 0.01) to initialize weights as Gaussian random variables, preventing initial values from being too large or too small.

2. **Constant initialization** sets all weights to the same fixed scalar value. The method is named "constant" initialization because every weight receives the same constant. Biases are typically initialized to zero to avoid introducing a fixed offset at the start of training.

3. **Xavier initialization** is specifically designed to maintain the variance of activations and gradients roughly constant across layers, helping to prevent vanishing or exploding gradients in deep networks.

## Reference
Built-in initialization strategies section from D2L.ai parameter initialization chapter
