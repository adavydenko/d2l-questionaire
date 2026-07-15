# Question 12: Comprehensive Coding Challenge

**Question Type:** Coding Exercise (Mixed Difficulty)
**Learning Objective:** Test practical implementation skills and understanding of tensor operations
**Estimated Time:** 15 minutes

## Question

You are building a mini neural network library that needs to work across PyTorch, JAX, and NumPy. Your task is to implement several key tensor operations with proper error handling.

**Part A: Basic Implementation (Easy - 4 points)**
Implement a function that creates and manipulates tensors:

```python
def create_and_reshape_tensor(framework, size, target_shape):
    """
    Create a tensor of sequential values and reshape it.
    
    Args:
        framework: 'pytorch', 'jax', or 'numpy'
        size: Total number of elements
        target_shape: Tuple representing target shape
        
    Returns:
        Reshaped tensor in the specified framework
        
    Example:
        create_and_reshape_tensor('pytorch', 12, (3, 4))
        # Should return PyTorch tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
    """
    # Your implementation here
```

**Part B: Broadcasting Operations (Medium - 6 points)**
Implement a function that performs normalization using broadcasting:

```python
def normalize_by_channel(data, means, stds, framework):
    """
    Normalize data by subtracting channel means and dividing by channel stds.
    
    Args:
        data: Input tensor with shape (C, H, W) where C=channels, H=height, W=width
        means: Tensor with shape (C,) containing mean for each channel  
        stds: Tensor with shape (C,) containing std for each channel
        framework: 'pytorch', 'jax', or 'numpy'
        
    Returns:
        Normalized tensor: (data - means) / stds with proper broadcasting
        
    Note: Handle the shape compatibility for broadcasting correctly
    """
    # Your implementation here
```

**Part C: Memory-Efficient Operations (Hard - 6 points)**
Implement a function that performs in-place operations where possible:

```python
def efficient_batch_update(tensors, weights, learning_rate, framework):
    """
    Update a list of tensors using gradient descent: tensor -= learning_rate * weight
    Use in-place operations where possible for memory efficiency.
    
    Args:
        tensors: List of tensors to update
        weights: List of gradient tensors (same shapes as tensors)
        learning_rate: Scalar learning rate
        framework: 'pytorch', 'jax', or 'numpy'
        
    Returns:
        List of updated tensors
        
    Note: 
    - For PyTorch/NumPy: use in-place operations when possible
    - For JAX: handle immutability appropriately
    - Validate that tensors and weights have compatible shapes
    """
    # Your implementation here
```

**Part D: Error Handling and Integration (Hard - 4 points)**
Create a function that integrates all the above with proper error handling:

```python
def integrated_tensor_pipeline(data_size, target_shape, channel_means, 
                              channel_stds, gradients, lr, framework):
    """
    Complete pipeline that:
    1. Creates and reshapes a tensor
    2. Normalizes it by channel
    3. Applies gradient updates
    4. Handles all potential errors gracefully
    
    Args:
        gradients: A single array whose shape matches the normalized tensor,
                   or a list containing exactly one such array.
    Returns:
        dict with keys: 'success', 'result', 'error_message'
    """
    # Your implementation here
```

## Sample Solution

```python
import numpy as np
try:
    import torch
except ImportError:
    torch = None
try:
    import jax.numpy as jnp
except ImportError:
    jnp = None

class TensorError(Exception):
    """Custom exception for tensor operations"""
    pass

# Part A: Basic Implementation (Easy)
def create_and_reshape_tensor(framework, size, target_shape):
    """
    Create a tensor of sequential values and reshape it.
    """
    # Validate inputs
    if not isinstance(size, int) or size <= 0:
        raise ValueError("Size must be a positive integer")
    
    if not isinstance(target_shape, (tuple, list)):
        raise ValueError("Target shape must be a tuple or list")
    
    # Check if target shape is compatible with size
    target_size = 1
    for dim in target_shape:
        if dim <= 0:
            raise ValueError("All dimensions must be positive")
        target_size *= dim
    
    if target_size != size:
        raise ValueError(f"Target shape {target_shape} incompatible with size {size}")
    
    # Create tensor based on framework
    if framework == 'numpy':
        tensor = np.arange(size)
        return tensor.reshape(target_shape)
        
    elif framework == 'pytorch':
        if torch is None:
            raise ImportError("PyTorch not available")
        tensor = torch.arange(size, dtype=torch.float32)
        return tensor.reshape(target_shape)
        
    elif framework == 'jax':
        if jnp is None:
            raise ImportError("JAX not available")
        tensor = jnp.arange(size)
        return tensor.reshape(target_shape)
        
    else:
        raise ValueError(f"Unsupported framework: {framework}")

# Part B: Broadcasting Operations (Medium)
def normalize_by_channel(data, means, stds, framework):
    """
    Normalize data by subtracting channel means and dividing by channel stds.
    """
    # Validate inputs
    if not hasattr(data, 'shape') or len(data.shape) != 3:
        raise ValueError("Data must be a 3D tensor (C, H, W)")
        
    if not hasattr(means, 'shape') or len(means.shape) != 1:
        raise ValueError("Means must be a 1D tensor")
        
    if not hasattr(stds, 'shape') or len(stds.shape) != 1:
        raise ValueError("Stds must be a 1D tensor")
    
    C, H, W = data.shape
    
    if means.shape[0] != C or stds.shape[0] != C:
        raise ValueError(f"Means and stds must have {C} elements to match data channels")
    
    # Check for zero standard deviations
    if framework == 'numpy':
        if np.any(stds == 0):
            raise ValueError("Standard deviations cannot be zero")
        # Reshape for broadcasting: (C,) -> (C, 1, 1)
        means_reshaped = means.reshape(C, 1, 1)
        stds_reshaped = stds.reshape(C, 1, 1)
        return (data - means_reshaped) / stds_reshaped
        
    elif framework == 'pytorch':
        if torch.any(stds == 0):
            raise ValueError("Standard deviations cannot be zero")
        # Use unsqueeze for broadcasting
        means_reshaped = means.unsqueeze(1).unsqueeze(2)  # (C,) -> (C, 1, 1)
        stds_reshaped = stds.unsqueeze(1).unsqueeze(2)
        return (data - means_reshaped) / stds_reshaped
        
    elif framework == 'jax':
        if jnp.any(stds == 0):
            raise ValueError("Standard deviations cannot be zero")
        # JAX reshape for broadcasting
        means_reshaped = means.reshape(C, 1, 1)
        stds_reshaped = stds.reshape(C, 1, 1)
        return (data - means_reshaped) / stds_reshaped
        
    else:
        raise ValueError(f"Unsupported framework: {framework}")

# Part C: Memory-Efficient Operations (Hard)
def efficient_batch_update(tensors, weights, learning_rate, framework):
    """
    Update tensors using gradient descent with in-place operations where possible.
    """
    if len(tensors) != len(weights):
        raise ValueError("Tensors and weights lists must have the same length")
        
    if not isinstance(learning_rate, (int, float)) or learning_rate < 0:
        raise ValueError("Learning rate must be a non-negative number")
    
    # Validate shape compatibility
    for i, (tensor, weight) in enumerate(zip(tensors, weights)):
        if not hasattr(tensor, 'shape') or not hasattr(weight, 'shape'):
            raise ValueError(f"Tensors and weights must have shape attribute (index {i})")
        if tensor.shape != weight.shape:
            raise ValueError(f"Shape mismatch at index {i}: {tensor.shape} vs {weight.shape}")
    
    updated_tensors = []
    
    if framework == 'numpy':
        for tensor, weight in zip(tensors, weights):
            # In-place operation for NumPy
            updated_tensor = tensor.copy()  # Create copy to avoid modifying original
            updated_tensor -= learning_rate * weight  # In-place update
            updated_tensors.append(updated_tensor)
            
    elif framework == 'pytorch':
        for tensor, weight in zip(tensors, weights):
            # Use in-place operations for efficiency
            updated_tensor = tensor.clone()  # Create copy
            updated_tensor.sub_(weight * learning_rate)  # In-place subtraction
            updated_tensors.append(updated_tensor)
            
    elif framework == 'jax':
        # JAX arrays are immutable, so we must create new arrays
        for tensor, weight in zip(tensors, weights):
            updated_tensor = tensor - learning_rate * weight
            updated_tensors.append(updated_tensor)
            
    else:
        raise ValueError(f"Unsupported framework: {framework}")
        
    return updated_tensors

# Part D: Error Handling and Integration (Hard)
def integrated_tensor_pipeline(data_size, target_shape, channel_means, 
                              channel_stds, gradients, lr, framework):
    """
    Complete pipeline with comprehensive error handling.
    """
    try:
        # Step 1: Create and reshape tensor
        tensor = create_and_reshape_tensor(framework, data_size, target_shape)
        
        # Step 2: Normalize by channel
        normalized = normalize_by_channel(tensor, channel_means, channel_stds, framework)
        
        # Step 3: Apply gradient updates
        # gradients may be a single array or a one-element list; normalise to list
        if not isinstance(gradients, list):
            gradients = [gradients]
        
        updated_tensors = efficient_batch_update([normalized], gradients, lr, framework)
        
        return {
            'success': True,
            'result': updated_tensors[0],
            'error_message': None
        }
        
    except ImportError as e:
        return {
            'success': False,
            'result': None,
            'error_message': f"Framework import error: {str(e)}"
        }
        
    except ValueError as e:
        return {
            'success': False,
            'result': None,
            'error_message': f"Value error: {str(e)}"
        }
        
    except TensorError as e:
        return {
            'success': False,
            'result': None,
            'error_message': f"Tensor operation error: {str(e)}"
        }
        
    except Exception as e:
        return {
            'success': False,
            'result': None,
            'error_message': f"Unexpected error: {str(e)}"
        }

# Example usage and testing:
if __name__ == "__main__":
    # Test the integrated pipeline
    test_cases = [
        {
            'data_size': 12,
            'target_shape': (3, 2, 2),
            'channel_means': np.array([0.5, 1.0, 1.5]),
            'channel_stds': np.array([0.5, 0.5, 0.5]),
            'gradients': np.random.randn(3, 2, 2),
            'lr': 0.01,
            'framework': 'numpy'
        }
    ]
    
    for i, test_case in enumerate(test_cases):
        print(f"\nTest Case {i+1}:")
        result = integrated_tensor_pipeline(**test_case)
        print(f"Success: {result['success']}")
        if result['success']:
            print(f"Result shape: {result['result'].shape}")
            print(f"Result mean: {np.mean(result['result']):.4f}")
        else:
            print(f"Error: {result['error_message']}")
```

## Evaluation Rubric

**Part A (4 points):**
- Correct tensor creation: 1 point
- Proper reshaping: 1 point  
- Framework handling: 1 point
- Error validation: 1 point

**Part B (6 points):**
- Correct broadcasting logic: 2 points
- Shape validation: 2 points
- Framework-specific implementations: 1 point
- Edge case handling (zero stds): 1 point

**Part C (6 points):**
- In-place operations for PyTorch/NumPy: 2 points
- JAX immutability handling: 2 points
- Shape validation: 1 point
- Memory efficiency considerations: 1 point

**Part D (4 points):**
- Integration of all components: 1 point
- Comprehensive error handling: 2 points
- Clean return format: 1 point

**Total: 20 points**

## Common Mistakes to Avoid
1. Not handling framework imports properly
2. Incorrect broadcasting shape manipulation
3. Forgetting JAX immutability constraints
4. Poor error handling and validation
5. Memory inefficiency in operations
6. Not testing edge cases (zero values, shape mismatches)

## Related Concepts
- Multi-framework tensor operations
- Broadcasting mechanics
- Memory management strategies
- Error handling in numerical computing
- In-place vs. copy operations
- Framework-specific optimizations