# Question 12 - Coding Exercise

**Difficulty Level:** Basic to Medium  
**Question Type:** Code Debugging and Completion  
**Learning Objective:** Apply help() and dir() functions to debug and complete code  
**Estimated Time:** 6 minutes

## Question

The following code has several mistakes and incomplete sections. Use the documentation exploration techniques from the material to identify and fix the issues. Then complete the missing functionality:

```python
import torch
import torch.nn.functional as F

def create_and_analyze_tensor():
    # BUG 1: Incorrect parameter name
    tensor1 = torch.ones(shape=(3, 4), data_type=torch.float32)
    
    # BUG 2: Wrong device specification  
    tensor2 = torch.zeros(2, 3, device='gpu')
    
    # TODO: Complete this function to apply ReLU activation
    # Hint: Use torch.nn.functional module
    activated = ______(tensor1)
    
    # BUG 3: This will cause an error - fix the function call
    help_info = help(torch.ones())
    
    # TODO: Get list of all activation functions in torch.nn.functional
    # that contain 'relu' in their name (case insensitive)
    activation_functions = []
    # Your code here:
    ___________
    
    return tensor1, tensor2, activated, activation_functions

# Test the function
if __name__ == "__main__":
    result = create_and_analyze_tensor()
    print("Function completed successfully!")
```

**Instructions:**
1. Identify and fix the three bugs
2. Complete the two TODO sections
3. Explain what commands you would use to discover the correct syntax

## Expected Solution

```python
import torch
import torch.nn.functional as F

def create_and_analyze_tensor():
    # FIX 1: Changed 'data_type' to 'dtype' and 'shape=' to positional args
    tensor1 = torch.ones(3, 4, dtype=torch.float32)
    
    # FIX 2: Changed 'gpu' to 'cuda' (if CUDA available) or 'cpu'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tensor2 = torch.zeros(2, 3, device=device)
    
    # COMPLETED: Apply ReLU activation using torch.nn.functional
    activated = F.relu(tensor1)
    
    # FIX 3: help() should be called on the function, not function call
    # help(torch.ones)  # Commented out as it prints to stdout
    
    # COMPLETED: Get activation functions containing 'relu'
    activation_functions = []
    all_functions = dir(F)
    for func_name in all_functions:
        if 'relu' in func_name.lower() and not func_name.startswith('_'):
            activation_functions.append(func_name)
    
    return tensor1, tensor2, activated, activation_functions

# Debugging commands used:
def show_debugging_process():
    """
    Commands used to identify and fix the bugs:
    """
    print("Debugging commands used:")
    print("1. help(torch.ones) - to see correct parameter names")
    print("2. help(torch.zeros) - to see device specifications")
    print("3. dir(torch.nn.functional) - to find activation functions")
    print("4. help(F.relu) - to understand ReLU usage")
    print("5. torch.cuda.is_available() - to check CUDA availability")

# Test the function
if __name__ == "__main__":
    result = create_and_analyze_tensor()
    print("Function completed successfully!")
    print(f"Found {len(result[3])} ReLU-related functions: {result[3]}")  # 8 functions in torch 2.13+
    show_debugging_process()
```

## Detailed Bug Analysis

**Bug 1: Incorrect parameter name**
- **Problem:** `data_type=torch.float32` should be `dtype=torch.float32`
- **Discovery method:** `help(torch.ones)` shows the correct parameter name
- **Additional fix:** `shape=(3, 4)` should be positional arguments `3, 4`

**Bug 2: Wrong device specification**
- **Problem:** `device='gpu'` should be `device='cuda'` or `device='cpu'`
- **Discovery method:** `help(torch.zeros)` shows accepted device values
- **Best practice:** Check `torch.cuda.is_available()` first

**Bug 3: Incorrect help() usage**
- **Problem:** `help(torch.ones())` calls the function; should be `help(torch.ones)`
- **Discovery method:** Understanding that `help()` takes the function object, not a function call

## Learning Objectives Met
- Practical application of `help()` for debugging
- Using `dir()` for API exploration
- Understanding parameter naming conventions
- Device management in PyTorch
- Systematic debugging approach

## Expected Output
```
Function completed successfully!
Found 8 ReLU-related functions: ['leaky_relu', 'leaky_relu_', 'prelu', 'relu', 'relu6', 'relu_', 'rrelu', 'rrelu_']
Debugging commands used:
1. help(torch.ones) - to see correct parameter names
2. help(torch.zeros) - to see device specifications
3. dir(torch.nn.functional) - to find activation functions
4. help(F.relu) - to understand ReLU usage
5. torch.cuda.is_available() - to check CUDA availability
```

## Real-world Application
This exercise demonstrates the systematic debugging approach essential for working with any new library or API, combining documentation exploration with practical problem-solving.