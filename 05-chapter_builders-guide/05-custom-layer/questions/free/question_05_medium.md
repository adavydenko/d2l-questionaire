# Question 5: Problem-Solving Analysis

**Question Type:** Scenario-based Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to analyze and troubleshoot custom layer implementation issues

## Question Text

A student implements the following custom layer in PyTorch:

```python
class MyLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = torch.randn(in_features, out_features)
        self.bias = torch.randn(out_features)
    
    def forward(self, x):
        return torch.matmul(x, self.weight) + self.bias
```

When they try to train a model using this layer, the parameters don't update during backpropagation. What is the most likely cause of this problem?

A) The matrix multiplication operation is incorrect  
B) The weight and bias are not wrapped in `nn.Parameter()`  
C) The forward method should be called `__call__` instead  
D) The bias addition is mathematically wrong  

## Correct Answer
**B) The weight and bias are not wrapped in `nn.Parameter()`**

## Answer Explanation

**Correct Answer (B):** In PyTorch, for tensors to be recognized as learnable parameters that should be updated during backpropagation, they must be wrapped in `nn.Parameter()`. Without this wrapper, PyTorch treats them as regular tensors that are not part of the model's parameter set.

**Correct implementation should be:**
```python
self.weight = nn.Parameter(torch.randn(in_features, out_features))
self.bias = nn.Parameter(torch.randn(out_features))
```

**Why other answers are incorrect:**
- **A)** The matrix multiplication `torch.matmul(x, self.weight)` is mathematically correct for a linear transformation
- **C)** PyTorch automatically calls the `forward` method when you invoke the module instance; `__call__` is not needed
- **D)** Adding bias after matrix multiplication is the standard operation for linear layers

**Key Learning Point:** This demonstrates the importance of proper parameter registration in PyTorch. Only `nn.Parameter` objects are automatically tracked for gradient computation and optimization.

## Estimated Time to Answer
4-5 minutes

## Related Concepts/Topics
- PyTorch parameter registration
- Gradient computation and backpropagation
- nn.Parameter wrapper
- Common implementation mistakes
- Parameter tracking in neural networks