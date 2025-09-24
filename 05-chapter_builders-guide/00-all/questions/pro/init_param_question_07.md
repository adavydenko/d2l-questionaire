# Init Param - Question 7

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type**: Short Answer  
**Difficulty Level**: Medium  
**Learning Objective**: Demonstrate direct parameter manipulation techniques in PyTorch  
**Estimated Time**: 7 minutes  
**Related Concepts**: Parameter access, tensor operations, no_grad context

**Question Text**: 
You have a pre-trained model where you want to add small random noise (std=0.01) to all weight parameters while keeping biases unchanged. Write PyTorch code to accomplish this.

**Correct Answer**:
```python
import torch

with torch.no_grad():
    for name, param in model.named_parameters():
        if 'weight' in name:
            noise = torch.randn_like(param) * 0.01
            param.add_(noise)
```

**Detailed Explanation**:
This solution demonstrates several important PyTorch concepts for parameter manipulation:

**Key components**:

1. **`torch.no_grad()` context**: 
   - Disables gradient computation for efficiency
   - Prevents these operations from being tracked in the computational graph
   - Essential when modifying parameters outside of training

2. **`model.named_parameters()`**: 
   - Returns iterator over all model parameters with their names
   - Includes both weights and biases
   - Name strings help identify parameter types

3. **Parameter filtering**: 
   - `if 'weight' in name` filters to only weight parameters
   - Excludes bias parameters as requested
   - Could also use `param.dim() > 1` as weight tensors are typically multi-dimensional

4. **`torch.randn_like(param)`**: 
   - Generates random noise with same shape and device as parameter
   - Uses standard normal distribution (mean=0, std=1)
   - Multiplied by 0.01 to achieve desired standard deviation

5. **`param.add_(noise)`**: 
   - In-place addition operation (underscore suffix)
   - Modifies the parameter tensor directly
   - More memory efficient than `param = param + noise`

**Alternative approaches**:
```python
# More explicit filtering
for name, param in model.named_parameters():
    if 'weight' in name and param.requires_grad:
        param.data.add_(torch.randn_like(param) * 0.01)

# Using parameter groups
for param in model.parameters():
    if param.dim() > 1:  # weights are multi-dimensional
        param.data.add_(torch.randn_like(param) * 0.01)
```

---

## SYNTHESIS/ANALYSIS QUESTIONS (Hard)

#