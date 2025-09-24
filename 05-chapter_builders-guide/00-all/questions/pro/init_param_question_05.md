# Init Param - Question 5

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type**: Short Answer  
**Difficulty Level**: Medium  
**Learning Objective**: Implement built-in PyTorch initialization methods correctly  
**Estimated Time**: 6 minutes  
**Related Concepts**: PyTorch initialization functions, torch.nn.init module

**Question Text**: 
Write the PyTorch code to initialize a linear layer's weights using Xavier normal initialization and set all biases to zero. Assume the layer is stored in variable `linear_layer`.

**Correct Answer**:
```python
import torch.nn as nn

# Xavier normal initialization for weights
nn.init.xavier_normal_(linear_layer.weight)

# Set biases to zero
nn.init.constant_(linear_layer.bias, 0)
```

**Detailed Explanation**:
The solution uses PyTorch's `torch.nn.init` module, which provides various initialization functions:

**Key components**:
1. **`nn.init.xavier_normal_(tensor)`**: Initializes the tensor with Xavier normal distribution
   - Uses gain=1 by default
   - Computes std = gain * sqrt(2 / (fan_in + fan_out))
   - Fills tensor with normal distribution N(0, std²)

2. **`nn.init.constant_(tensor, value)`**: Fills tensor with a constant value
   - In this case, setting all biases to 0

**Important notes**:
- The underscore suffix (_) indicates in-place operations
- `linear_layer.weight` and `linear_layer.bias` are the parameter tensors
- Alternative: `nn.init.xavier_uniform_()` for uniform distribution
- You can specify gain parameter for different activation functions

**Alternative approaches**:
```python
# With specific gain for tanh activation
nn.init.xavier_normal_(linear_layer.weight, gain=nn.init.calculate_gain('tanh'))

# Or using functional approach
with torch.no_grad():
    linear_layer.weight.normal_(0, std_value)
    linear_layer.bias.fill_(0)
```

---

#