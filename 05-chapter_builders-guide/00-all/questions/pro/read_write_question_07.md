# Read Write - Question 7

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** Code Completion  
**Difficulty Level:** Medium  
**Learning Objective:** Implement cross-framework tensor conversion  
**Estimated Time:** 6 minutes  

**Question Text:**
Complete the function to convert between PyTorch tensors and NumPy arrays, handling both directions and maintaining data integrity:

```python
import torch
import numpy as np

def convert_tensor_numpy(data, target_format='torch', device='cpu'):
    """
    Convert between PyTorch tensors and NumPy arrays
    
    Args:
        data: Input tensor (torch.Tensor) or array (numpy.ndarray)
        target_format: 'torch' or 'numpy'
        device: Target device for PyTorch tensors
    
    Returns:
        Converted data in target format
    """
    # Your code here
```

**Correct Answer:**
```python
def convert_tensor_numpy(data, target_format='torch', device='cpu'):
    if target_format == 'torch':
        if isinstance(data, np.ndarray):
            # Convert NumPy to PyTorch
            return torch.from_numpy(data).to(device)
        elif isinstance(data, torch.Tensor):
            # Already PyTorch, just ensure correct device
            return data.to(device)
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")
    
    elif target_format == 'numpy':
        if isinstance(data, torch.Tensor):
            # Convert PyTorch to NumPy (move to CPU first)
            return data.cpu().numpy()
        elif isinstance(data, np.ndarray):
            # Already NumPy
            return data
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")
    
    else:
        raise ValueError(f"Unsupported target format: {target_format}")
```

**Detailed Explanation:**
This function handles bidirectional conversion between PyTorch and NumPy:

**Key Considerations:**
1. **Type Checking**: Verifies input data type before conversion
2. **Device Handling**: For PyTorch tensors, ensures they're on the correct device
3. **CPU Requirement**: NumPy arrays exist only on CPU, so PyTorch tensors must be moved to CPU before conversion
4. **Memory Sharing**: `torch.from_numpy()` creates tensors that share memory with the original NumPy array
5. **Error Handling**: Provides clear error messages for invalid inputs

**Related Concepts:** cross-framework compatibility, memory management, device handling, type checking

---

## SYNTHESIS/ANALYSIS QUESTIONS (Hard)

#