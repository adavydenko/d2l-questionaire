# Init Param - Question 10

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type**: Coding Exercise  
**Difficulty Level**: Medium-Hard  
**Learning Objective**: Implement custom initialization functions and apply them to neural networks  
**Estimated Time**: 20 minutes  
**Related Concepts**: Custom initialization, PyTorch hooks, function implementation

**Question Text**: 
Implement a custom initialization function called `orthogonal_init` that initializes weight matrices to be orthogonal using SVD decomposition (to handle non-square matrices). Then write a second function `apply_orthogonal_init` that applies this initialization to every `nn.Linear` layer in a given model while leaving all other layer types unchanged. Biases in linear layers should be set to zero.

Your implementation must handle both square and rectangular weight matrices correctly. Use `torch.linalg.svd` (preferred over the deprecated `torch.svd`).

**Starter Code**:

```python
import torch
import torch.nn as nn
import math

def orthogonal_init(tensor, gain=1.0):
    """
    Initialize tensor with an orthogonal matrix using SVD decomposition.
    
    Args:
        tensor: 2-D (or higher) weight tensor to initialize in-place
        gain: Scaling factor applied after orthogonalization
    Returns:
        The initialized tensor
    """
    # TODO: implement
    pass

def apply_orthogonal_init(model, gain=1.0):
    """
    Apply orthogonal_init to every nn.Linear weight in the model.
    Set all linear biases to zero.
    
    Args:
        model: PyTorch nn.Module
        gain: Scaling factor forwarded to orthogonal_init
    """
    # TODO: implement
    pass
```

**Correct Answer**:

```python
import torch
import torch.nn as nn
import math

def orthogonal_init(tensor, gain=1.0):
    if tensor.ndimension() < 2:
        raise ValueError("Only tensors with 2 or more dimensions are supported")

    rows = tensor.size(0)
    cols = tensor.numel() // rows
    flattened = tensor.new(rows, cols).normal_(0, 1)

    if rows < cols:
        flattened.t_()

    # Use torch.linalg.svd (torch.svd is deprecated)
    U, S, Vh = torch.linalg.svd(flattened, full_matrices=False)
    # For rows >= cols after possible transpose, U is the orthogonal factor
    q = U if rows >= cols else Vh.mH

    with torch.no_grad():
        tensor.view_as(q).copy_(q)
        tensor.mul_(gain)

    return tensor

def apply_orthogonal_init(model, gain=1.0):
    for module in model.modules():
        if isinstance(module, nn.Linear):
            orthogonal_init(module.weight, gain)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
```

**Detailed Explanation**:

**Key Implementation Details**:

1. **SVD-based Orthogonal Initialization**:
   - Uses Singular Value Decomposition to create orthogonal matrices
   - Handles both square and rectangular matrices
   - More numerically stable than Gram-Schmidt process

2. **Tensor Manipulation**:
   - `tensor.numel() // rows` calculates total elements per row
   - Flattening and reshaping for SVD computation
   - In-place operations for memory efficiency

3. **Module Iteration**:
   - `model.modules()` recursively visits all modules
   - `isinstance(module, nn.Linear)` filters for linear layers only
   - Preserves other layer types unchanged

4. **Error Checking**:
   - Validates tensor dimensions (must be 2D or higher)
   - Handles edge cases for rectangular matrices

**Advanced Features**:
- **Gain parameter**: Allows scaling for different activation functions
- **Bias handling**: Sets biases to zero as common practice
- **Verification code**: Demonstrates how to check orthogonality property

**Why Orthogonal Initialization**:
- Preserves gradient magnitude through layers
- Helps with vanishing gradient problem
- Particularly useful for RNNs and very deep networks
- Maintains information flow in both forward and backward passes

**Extensions**:
- Could be modified for convolutional layers
- Could include layer-specific gain values
- Could be integrated with PyTorch's initialization framework

---
