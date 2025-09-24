# Parameters - Question 7

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 7: Parameter Constraints and Parametrizations

**Question Type**: Application Problem  
**Difficulty Level**: Application (Medium)  
**Learning Objective**: Implement and understand parameter constraints using PyTorch parametrizations  
**Estimated Time**: 18 minutes  

**Question Text**:
You need to implement a neural network layer where the weight matrix must be symmetric (W = W^T). Using PyTorch's parametrization framework, implement this constraint and explain how it affects parameter storage and gradient computation.

**Correct Answer**:
```python
import torch
import torch.nn as nn
from torch.nn.utils import parametrize

# Define symmetric parametrization
class Symmetric(nn.Module):
    def forward(self, X):
        return X.triu() + X.triu(1).transpose(-1, -2)
    
    def right_inverse(self, A):
        # Extract upper triangular part for initialization
        return A.triu()

# Create a linear layer and apply symmetric parametrization
layer = nn.Linear(10, 10)

# Register the parametrization
parametrize.register_parametrization(layer, "weight", Symmetric())

# Now layer.weight is always symmetric
print("Weight is symmetric:", torch.allclose(layer.weight, layer.weight.t()))

# Access original (unconstrained) parameter
original_param = layer.parametrizations.weight.original
print("Original parameter shape:", original_param.shape)

# Initialize with a specific symmetric matrix
symmetric_init = torch.randn(10, 10)
symmetric_init = (symmetric_init + symmetric_init.t()) / 2
layer.weight = symmetric_init  # Uses right_inverse internally
```

**Effects on Parameter Storage and Gradients**:

1. **Storage**: The original parameter (`layer.parametrizations.weight.original`) stores the unconstrained values, while `layer.weight` becomes a computed property
2. **Gradient Flow**: Gradients flow through the parametrization transformation, automatically maintaining the constraint
3. **Memory**: No additional memory overhead - the constraint is enforced through computation, not duplication

**Detailed Explanation**:
Parametrizations transform how parameters are accessed and used without duplicating storage. The `forward` method defines the transformation (upper triangular + transpose), while `right_inverse` handles initialization. During backpropagation, gradients automatically flow through the parametrization, ensuring the constraint is maintained throughout training.

**Related Concepts**: Parameter constraints, matrix properties, parametrization framework, constrained optimization

---