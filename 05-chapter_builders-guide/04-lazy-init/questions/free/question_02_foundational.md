# Question 2: Foundational - Framework Implementation

## Question Details
- **Question Number:** 2
- **Question Type:** True/False
- **Difficulty Level:** Easy
- **Learning Objective:** Recognize lazy initialization implementations across different frameworks
- **Estimated Time:** 2 minutes
- **Related Concepts:** PyTorch nn.LazyLinear, MXNet Dense layers, framework differences

## Question

**True or False:** In PyTorch, the `nn.LazyLinear` layer allows you to define a linear layer without specifying the input dimension, which gets automatically inferred during the first forward pass.

## Correct Answer
**True**

## Detailed Explanation

**True:** PyTorch's `nn.LazyLinear` is specifically designed for lazy initialization. When you create a layer like `nn.LazyLinear(256)`, you only specify the output dimension (256), while the input dimension remains unspecified and gets automatically inferred when the first tensor passes through the layer.

**Example Code:**
```python
import torch
from torch import nn

# Define network with lazy initialization
net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))

# Before forward pass, input dimension is unknown
# After forward pass with input X of shape (2, 20):
X = torch.rand(2, 20)
net(X)
# Now net[0].weight.shape is torch.Size([256, 20])
```

## Key Benefits
1. **Simplified Definition:** No need to track input dimensions manually
2. **Flexibility:** Easy to modify network architecture without dimension calculations
3. **Error Reduction:** Automatic shape inference prevents dimension mismatch errors

## Framework Note
Similar lazy initialization concepts exist in other frameworks:
- **MXNet:** `nn.Dense` without explicit input shape
- **TensorFlow/Keras:** `tf.keras.layers.Dense` with implicit shape inference
- **JAX/Flax:** Manual initialization with dummy inputs
