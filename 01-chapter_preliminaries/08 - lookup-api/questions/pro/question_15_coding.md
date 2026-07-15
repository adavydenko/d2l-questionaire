# Question 15: Coding Exercise - API Exploration Implementation

## **Difficulty Level:** Medium-Hard
## **Learning Objective:** Implement practical API exploration techniques to solve coding problems
## **Topic:** Hands-on API Discovery and Usage

## **Question:**
You are given a partially completed Python script that needs to create tensors with specific properties across different deep learning frameworks. The script has several issues and missing implementations that require API exploration to fix.

**Given Code with Issues:**
```python
import torch
import tensorflow as tf
import jax.numpy as jnp

def create_tensors_comparison():
    """
    Create identical tensors across frameworks with the following specifications:
    - Shape: 3x4 matrix
    - All values should be 1.0
    - Data type: 32-bit floating point
    - Should work on GPU if available (PyTorch only)
    """
    
    # PyTorch implementation - HAS BUGS
    pytorch_tensor = torch.ones(shape=(3,4), data_type=torch.float32, gpu=True)
    
    # TensorFlow implementation - INCOMPLETE
    tensorflow_tensor = None  # TODO: Implement using API exploration
    
    # JAX implementation - INCOMPLETE  
    jax_tensor = None  # TODO: Implement using API exploration
    
    return pytorch_tensor, tensorflow_tensor, jax_tensor

def explore_random_functions():
    """
    Find and use a random number generation function from torch that:
    - Generates random numbers from a uniform distribution [0, 1)
    - Returns a tensor of shape (2, 3)
    """
    # TODO: Use API exploration (dir(torch), help()) to find the right function
    # TODO: Implement the function call
    pass

def get_function_info(module, function_name):
    """
    Create a function that uses API exploration tools to return information about any function
    Should return: function documentation, parameter list, and a simple test result
    """
    # TODO: Implement using dir(), help(), and function testing
    pass

if __name__ == "__main__":
    # Test the implementations
    create_tensors_comparison()
    explore_random_functions()
    
    # Test the exploration function
    info = get_function_info(torch, 'ones')
    print(info)
```

**Your Tasks:**

1. **Debug the PyTorch implementation** using `help()` to find the correct parameter names
2. **Complete the TensorFlow implementation** using API exploration to find the equivalent function
3. **Complete the JAX implementation** using API exploration techniques
4. **Implement `explore_random_functions()`** using `dir()` to discover the appropriate random function
5. **Implement `get_function_info()`** using multiple API exploration tools
6. **Add verification code** to ensure all tensors are equivalent

**Submission Requirements:**
- Working Python code with all functions implemented
- Comments showing which API exploration commands you used
- Brief explanation of any differences you discovered between frameworks

## **Sample Solution:**

```python
import torch
import tensorflow as tf
import jax.numpy as jnp
import sys

def create_tensors_comparison():
    """
    Create identical tensors across frameworks with the following specifications:
    - Shape: 3x4 matrix
    - All values should be 1.0
    - Data type: 32-bit floating point
    - Should work on GPU if available (PyTorch only)
    """
    
    # PyTorch implementation - FIXED BUGS
    # Used help(torch.ones) to find correct parameter names:
    # - 'shape=' is wrong, should be positional or 'size='
    # - 'data_type=' is wrong, should be 'dtype='
    # - 'gpu=' is wrong, should be 'device='
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pytorch_tensor = torch.ones(3, 4, dtype=torch.float32, device=device)
    
    # TensorFlow implementation - COMPLETED
    # Used help(tf.ones) to understand parameter requirements:
    # - First parameter is 'shape' as a list/tuple
    # - dtype parameter similar to PyTorch
    tensorflow_tensor = tf.ones([3, 4], dtype=tf.float32)
    
    # JAX implementation - COMPLETED
    # Used help(jnp.ones) to understand JAX numpy interface:
    # - Shape as tuple (similar to numpy)
    # - dtype parameter available
    jax_tensor = jnp.ones((3, 4), dtype=jnp.float32)
    
    return pytorch_tensor, tensorflow_tensor, jax_tensor

def explore_random_functions():
    """
    Find and use a random number generation function from torch that:
    - Generates random numbers from a uniform distribution [0, 1)
    - Returns a tensor of shape (2, 3)
    """
    # API exploration used: dir(torch)
    # Found: rand, randn, randint, etc.
    # Used help(torch.rand) to understand parameters:
    # torch.random contains only Generator and seeding utilities, not sampling functions.
    # Uniform sampling lives directly in torch as torch.rand(*size).
    
    # torch.rand(*size, dtype=None, device=None) - samples uniform U[0, 1)
    random_tensor = torch.rand(2, 3)
    print(f"Random tensor shape: {random_tensor.shape}")
    print(f"Random tensor values: {random_tensor}")
    return random_tensor

def get_function_info(module, function_name):
    """
    Create a function that uses API exploration tools to return information about any function
    Should return: function documentation, parameter list, and a simple test result
    """
    # Check if function exists using dir()
    available_functions = dir(module)
    if function_name not in available_functions:
        return f"Function {function_name} not found in {module.__name__}"
    
    # Get the function object
    func = getattr(module, function_name)
    
    # Get documentation using help() - capture it as string
    import io
    from contextlib import redirect_stdout
    
    doc_capture = io.StringIO()
    with redirect_stdout(doc_capture):
        help(func)
    documentation = doc_capture.getvalue()
    
    # Extract basic info
    func_info = {
        'function_name': function_name,
        'module': module.__name__,
        'documentation': documentation[:500] + "..." if len(documentation) > 500 else documentation,
        'callable': callable(func)
    }
    
    # Try a simple test if it's torch.ones
    if function_name == 'ones' and module.__name__ == 'torch':
        try:
            test_result = func(2, 2)
            func_info['test_result'] = f"torch.ones(2,2) = {test_result}"
        except Exception as e:
            func_info['test_result'] = f"Test failed: {e}"
    
    return func_info

def verify_tensor_equivalence(pytorch_tensor, tensorflow_tensor, jax_tensor):
    """
    Verify that all tensors have equivalent values and properties
    """
    print("\n=== TENSOR VERIFICATION ===")
    
    # Convert all to numpy for comparison
    pt_numpy = pytorch_tensor.cpu().numpy() if pytorch_tensor.device.type == 'cuda' else pytorch_tensor.numpy()
    tf_numpy = tensorflow_tensor.numpy()
    jax_numpy = jax_tensor  # JAX arrays are already numpy-compatible
    
    print(f"PyTorch tensor shape: {pt_numpy.shape}, dtype: {pt_numpy.dtype}")
    print(f"TensorFlow tensor shape: {tf_numpy.shape}, dtype: {tf_numpy.dtype}")
    print(f"JAX tensor shape: {jax_numpy.shape}, dtype: {jax_numpy.dtype}")
    
    # Check if all values are equivalent
    import numpy as np
    pt_tf_equal = np.allclose(pt_numpy, tf_numpy)
    tf_jax_equal = np.allclose(tf_numpy, jax_numpy)
    pt_jax_equal = np.allclose(pt_numpy, jax_numpy)
    
    print(f"\nEquivalence check:")
    print(f"PyTorch == TensorFlow: {pt_tf_equal}")
    print(f"TensorFlow == JAX: {tf_jax_equal}")
    print(f"PyTorch == JAX: {pt_jax_equal}")
    
    if pt_tf_equal and tf_jax_equal and pt_jax_equal:
        print("\u2713 All tensors are equivalent!")
    else:
        print("❌ Tensors are not equivalent - check implementations")

if __name__ == "__main__":
    print("=== TESTING TENSOR CREATION ===")
    
    # Test the implementations
    pt_tensor, tf_tensor, jax_tensor = create_tensors_comparison()
    
    print("\n=== TESTING RANDOM FUNCTION EXPLORATION ===")
    explore_random_functions()
    
    print("\n=== TESTING FUNCTION INFO EXTRACTION ===")
    # Test the exploration function
    info = get_function_info(torch, 'ones')
    print(f"Function info keys: {info.keys()}")
    print(f"Test result: {info.get('test_result', 'N/A')}")
    
    # Verify tensor equivalence
    verify_tensor_equivalence(pt_tensor, tf_tensor, jax_tensor)
```

## **Key Learning Demonstrations:**

1. **API Exploration Commands Used:**
   ```python
   # Used to fix PyTorch bugs:
   help(torch.ones)
   
   # Used to implement TensorFlow:
   help(tf.ones)
   
   # Used to implement JAX:
   help(jnp.ones)
   
   # Used to discover random functions:
   dir(torch)
   help(torch.rand)
   
   # Used to check function existence:
   dir(torch)
   ```

2. **Framework Differences Discovered:**
   - **Parameter naming:** PyTorch uses `dtype`, `device`; TensorFlow uses similar; JAX follows NumPy
   - **Shape specification:** PyTorch uses positional args, TensorFlow uses lists, JAX uses tuples
   - **Default dtypes:** Different across frameworks
   - **GPU handling:** Only PyTorch implementation required device specification

## **Common Student Mistakes to Address:**
- Not using `help()` before attempting to fix the bugs
- Assuming parameter names are identical across frameworks
- Forgetting to check GPU availability before using CUDA device
- Not verifying that the implementations actually work

## **Extensions for Advanced Students:**
- Add error handling for missing frameworks
- Implement automatic framework detection
- Create a unified interface that works with any available framework
- Add performance benchmarking between frameworks

## **Reference:** Chapter 2.7 Documentation - Practical application of all exploration tools

## **Estimated Time to Complete:** 25-30 minutes

## **Related Concepts:**
- Cross-framework compatibility
- API exploration workflows
- Debugging with documentation tools
- Function parameter mapping
- Tensor operations across frameworks