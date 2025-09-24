# Model Construction - Question 4

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** Code Analysis  
**Difficulty Level:** Medium (Application)  
**Learning Objective:** Analyze custom module implementation and identify potential issues  
**Estimated Time:** 8 minutes  
**Related Concepts:** Custom module implementation, parameter registration, forward method

**Question Text:**  
Analyze the following custom PyTorch module implementation and identify what's wrong with it:

```python
import torch
import torch.nn as nn

class CustomLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = torch.randn(out_features, in_features)
        self.bias = torch.randn(out_features)
    
    def forward(self, x):
        return torch.matmul(x, self.weight.T) + self.bias
```

What issues exist, and how would you fix them?

**Correct Answer:**  
The main issues are:
1. **Parameters not registered**: `self.weight` and `self.bias` are regular tensors, not nn.Parameter objects
2. **No gradient computation**: Unregistered parameters won't participate in automatic differentiation
3. **Device mismatch potential**: Parameters may not move with the model to GPU/CPU

**Fixed version:**
```python
import torch
import torch.nn as nn

class CustomLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(out_features))
    
    def forward(self, x):
        return torch.matmul(x, self.weight.T) + self.bias
```

**Detailed Explanation:**  
The critical issue is that `self.weight` and `self.bias` are created as regular torch.Tensor objects rather than nn.Parameter objects. This means: they won't be included in `model.parameters()` calls, optimizers won't update them, they won't participate in automatic differentiation, and they won't move when calling `model.to(device)`. By wrapping them in nn.Parameter, they become properly registered parameters that integrate with PyTorch's parameter management system. The nn.Parameter class is essentially a tensor that tells PyTorch "this is a learnable parameter that should be included in optimization and gradient computation."

---