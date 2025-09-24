# Custom Layer - Question 5

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 5: Application (Medium)

**Question Type:** Code Analysis  
**Difficulty Level:** Medium  
**Learning Objective:** Analyze forward propagation implementation and identify potential issues  
**Estimated Time:** 7 minutes  
**Related Concepts:** Forward propagation, tensor operations, gradient flow, method implementation

### Question Text:
Analyze the following custom layer implementation and identify the main issue that would prevent it from working correctly in a training pipeline:

```python
class CustomNormalization(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        
    def forward(self, x):
        # Calculate statistics
        mean = torch.mean(x, dim=0, keepdim=True)
        var = torch.var(x, dim=0, keepdim=True)
        
        # Normalize
        normalized = (x - mean) / torch.sqrt(var + 1e-5)
        
        # Apply learned transformation
        output = normalized * self.weight + self.bias
        
        # Store statistics for inspection
        self.running_mean = mean.detach()
        self.running_var = var.detach()
        
        return output.detach()
```

**Answer Options:**
A) The parameter initialization is incorrect - weight should be initialized to zeros and bias to ones  
B) The variance calculation should use unbiased=False parameter for consistency with batch normalization  
C) The final return statement calls .detach(), which breaks gradient flow for backpropagation  
D) The layer doesn't handle different input dimensions properly and will fail for 2D inputs

**Correct Answer:** C

**Detailed Explanation:**
The critical issue is in the final line: `return output.detach()`. The `.detach()` method creates a new tensor that shares the same data but doesn't require gradients, effectively breaking the computational graph at this point. This means:

1. **No gradients flow backward**: The layer's parameters (weight and bias) won't receive gradients during backpropagation
2. **No parameter updates**: Since gradients don't flow to the parameters, they won't be updated by the optimizer
3. **Training failure**: The layer effectively becomes frozen and cannot learn

**Why other options are incorrect:**

- **Option A**: The initialization is actually correct. Weight=1 and bias=0 are standard for normalization layers, providing an identity transformation initially.

- **Option B**: While `unbiased=False` is used in batch normalization, this isn't a critical error that would prevent training. The default `unbiased=True` would still work.

- **Option D**: The code would work fine for various input dimensions. The operations (mean, var along dim=0) are appropriate for typical use cases.

The solution would be to simply return `output` instead of `output.detach()`. The detachment of running statistics is correct since they're for monitoring, not training.

---