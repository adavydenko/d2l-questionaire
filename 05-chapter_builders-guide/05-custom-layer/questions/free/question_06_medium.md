# Question 6: Practical Application

**Question Type:** Short Answer with Code  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to implement custom layers for specific mathematical operations

## Question Text

You need to create a custom layer that implements a "Gated Linear Unit" (GLU) operation. A GLU takes an input tensor, splits it in half along the last dimension, applies a sigmoid activation to the second half, and then element-wise multiplies the first half by the sigmoid-activated second half.

Mathematically: `GLU(X) = X[:, :n//2] * sigmoid(X[:, n//2:])`

1. Implement this as a PyTorch custom layer
2. Explain why this layer doesn't need learnable parameters
3. What would be the output shape if the input shape is `(batch_size, 256)`?

## Expected Answer

1. **Implementation:**
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedLinearUnit(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, X):
        # Split input in half along the last dimension
        n = X.shape[-1]
        first_half = X[:, :n//2]
        second_half = X[:, n//2:]
        
        # Apply sigmoid to second half and multiply with first half
        return first_half * torch.sigmoid(second_half)
```

2. **Why no learnable parameters:** The GLU operation is a fixed mathematical transformation that doesn't require any learnable weights or biases. It only involves:
   - Tensor slicing (deterministic)
   - Sigmoid activation (fixed function)
   - Element-wise multiplication (deterministic)
   
   All these operations are based on the input data itself, not on parameters that need to be learned during training.

3. **Output shape:** If input shape is `(batch_size, 256)`, the output shape would be `(batch_size, 128)` because:
   - First half: `(batch_size, 128)` 
   - Second half: `(batch_size, 128)`
   - Result: `(batch_size, 128)` after element-wise multiplication

## Detailed Explanation

The Gated Linear Unit is used in models like GLU networks and some transformer variants. It provides a way to control information flow by using part of the input as a gate for the other part. This is similar to attention mechanisms but applied at the feature level.

## Estimated Time to Answer
6-8 minutes

## Related Concepts/Topics
- Gating mechanisms in neural networks
- Tensor slicing and indexing
- Sigmoid activation function
- Element-wise operations
- Information flow control in deep learning
- GLU variants in modern architectures