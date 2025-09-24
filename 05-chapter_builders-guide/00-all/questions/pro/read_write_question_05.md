# Read Write - Question 5

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** Practical Implementation  
**Difficulty Level:** Medium  
**Learning Objective:** Implement robust tensor I/O with error handling and device management  
**Estimated Time:** 7 minutes  

**Question Text:**
Write a function `save_tensor_safely(tensor, filepath, device='cpu')` that:
1. Saves a tensor to the specified filepath
2. Handles potential file writing errors
3. Ensures the tensor is on the correct device before saving
4. Returns True if successful, False otherwise

**Correct Answer:**
```python
import torch
import os

def save_tensor_safely(tensor, filepath, device='cpu'):
    try:
        # Ensure tensor is on the correct device
        tensor = tensor.to(device)
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save the tensor
        torch.save(tensor, filepath)
        
        return True
        
    except Exception as e:
        print(f"Error saving tensor: {e}")
        return False
```

**Detailed Explanation:**
This function implements several important practices:

1. **Device Management**: Moves the tensor to the specified device before saving, ensuring consistency.

2. **Directory Creation**: Uses `os.makedirs()` with `exist_ok=True` to create the directory structure if it doesn't exist.

3. **Error Handling**: Wraps the save operation in a try-except block to catch file system errors, permission issues, or other exceptions.

4. **Return Value**: Provides feedback about the operation's success, enabling calling code to handle failures appropriately.

5. **Flexibility**: Allows specifying the target device, which is useful for standardizing saved tensors.

**Related Concepts:** exception handling, file system operations, device management, robust programming

---

#