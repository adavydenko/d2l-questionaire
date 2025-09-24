# Question 6: Elementwise Operations in Practice

**Question Type:** Scenario-based Problem Solving
**Difficulty Level:** Medium
**Learning Objective:** Test ability to apply elementwise operations to solve practical problems
**Estimated Time:** 6 minutes

## Question

You're working on a computer vision project where you need to normalize image pixel values. You have:
- `pixel_values`: A tensor containing RGB pixel values in range [0, 255]
- `mean_values`: Tensor `[123.7, 116.3, 103.5]` (ImageNet means)
- `std_values`: Tensor `[58.4, 57.1, 57.4]` (ImageNet standard deviations)

The normalization formula is: `normalized = (pixel_values - mean_values) / std_values`

1. What type of operation is this normalization formula using?
2. If `pixel_values` has shape (3, 224, 224) and `mean_values` has shape (3,), explain how the operation works
3. Write PyTorch code to perform this normalization
4. What would happen if the shapes were incompatible?

## Correct Answers

**1. Type of operation:** This uses **elementwise binary operations** with **broadcasting**

**2. Shape compatibility explanation:**
- `pixel_values`: (3, 224, 224) - RGB channels × height × width
- `mean_values`: (3,) - one value per channel
- `std_values`: (3,) - one value per channel

Broadcasting works by:
- Expanding `mean_values` from (3,) to (3, 1, 1) conceptually
- Expanding `std_values` from (3,) to (3, 1, 1) conceptually  
- Now all tensors have compatible shapes for elementwise operations
- Each channel gets normalized by its respective mean and std

**3. PyTorch normalization code:**
```python
import torch

# Example setup
pixel_values = torch.rand(3, 224, 224) * 255  # Simulated RGB image
mean_values = torch.tensor([123.7, 116.3, 103.5])
std_values = torch.tensor([58.4, 57.1, 57.4])

# Method 1: Direct formula application
normalized = (pixel_values - mean_values.view(3, 1, 1)) / std_values.view(3, 1, 1)

# Method 2: Let broadcasting handle shape differences
# Note: This works because PyTorch broadcasting aligns shapes from right to left
mean_values = mean_values.view(-1, 1, 1)  # Reshape to (3, 1, 1)
std_values = std_values.view(-1, 1, 1)    # Reshape to (3, 1, 1)
normalized = (pixel_values - mean_values) / std_values

# Method 3: Using unsqueeze for clarity
mean_expanded = mean_values.unsqueeze(1).unsqueeze(2)  # (3,) -> (3, 1, 1)
std_expanded = std_values.unsqueeze(1).unsqueeze(2)    # (3,) -> (3, 1, 1)
normalized = (pixel_values - mean_expanded) / std_expanded
```

**4. Incompatible shapes:** If shapes were incompatible for broadcasting, PyTorch would raise a `RuntimeError`. For shapes to be broadcast-compatible, dimensions must either:
- Be equal, or
- One of them is 1, or  
- One of them doesn't exist (can be expanded)

## Detailed Explanation

**Broadcasting Mechanism:**
The broadcasting mechanism is a two-step procedure:
1. Expand arrays by copying elements along axes with length 1
2. Perform elementwise operation on the expanded arrays

**Why This Normalization Works:**
- **Channel-wise normalization:** Each RGB channel has different statistics
- **Spatial consistency:** Same normalization applied to all pixels in each channel
- **Memory efficiency:** Broadcasting avoids creating large intermediate tensors
- **Standard practice:** ImageNet normalization is widely used in computer vision

**Framework Equivalents:**
- MXNet: Same syntax with `np` instead of `torch`
- JAX: Same syntax with `jnp` instead of `torch`
- TensorFlow: Similar with `tf.` prefix for operations

## Related Concepts
- Broadcasting mechanism
- Computer vision preprocessing
- Channel-wise normalization
- Memory-efficient operations
- Shape manipulation for broadcasting