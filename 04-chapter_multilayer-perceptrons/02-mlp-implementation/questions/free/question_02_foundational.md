# Question 2: Foundational (Easy)

## Question Type: Fill-in-the-blank
## Difficulty Level: Easy
## Learning Objective: Recall the ReLU activation function implementation
## Estimated Time: 2 minutes

## Question:
Complete the implementation of the ReLU activation function in PyTorch:

```python
def relu(X):
    a = torch.zeros_like(X)
    return torch.______(X, a)
```

Fill in the blank: ________________

## Correct Answer: max

## Detailed Explanation:
The ReLU (Rectified Linear Unit) activation function is defined as:
ReLU(x) = max(0, x)

In PyTorch, this is implemented using `torch.max(X, a)` where:
- `X` is the input tensor
- `a` is a tensor of zeros with the same shape as X
- The function returns the element-wise maximum between X and 0

This effectively:
- Keeps positive values unchanged (max(positive_value, 0) = positive_value)
- Sets negative values to zero (max(negative_value, 0) = 0)

## Alternative Implementations:
Other frameworks use similar approaches:
- MXNet: `np.maximum(X, 0)`
- JAX: `jnp.maximum(X, 0)`
- TensorFlow: `tf.math.maximum(X, 0)`

## Related Concepts:
- Activation functions
- Non-linearity in neural networks
- Element-wise operations
- PyTorch tensor operations

## Reference to Material:
Direct implementation shown in the chapter under the "Model" section for from-scratch implementation.