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
2. If `pixel_values` has shape (3, 224, 224) and `mean_values` has shape (3,), explain why a direct subtraction `pixel_values - mean_values` would raise a `RuntimeError`, and what explicit reshape is required before the operation can proceed.
3. Write PyTorch code to perform this normalization (include the necessary reshape).
4. What would happen if the shapes were incompatible even after any attempted reshape?

## Correct Answers

**1. Type of operation:** This uses **elementwise binary operations** with **broadcasting**

**2. Why direct subtraction fails, and what reshape is required:**
- `pixel_values`: (3, 224, 224) - RGB channels × height × width
- `mean_values`: (3,) - one value per channel

PyTorch broadcasting aligns shapes **from the right**:
```
pixel_values: (3, 224, 224)
mean_values:        (3,)   → treated as (1, 1, 3)
```
The last dimension of `mean_values` is 3, but the last dimension of `pixel_values` is 224. Because 3 ≠ 224 and neither is 1, PyTorch raises a `RuntimeError: The size of tensor a (224) must match the size of tensor b (3) at non-singleton dimension 2`.

To fix this, `mean_values` (and `std_values`) must be explicitly reshaped to **(3, 1, 1)** before the operation:
```
pixel_values:  (3, 224, 224)
mean_values:   (3,   1,   1)  ← explicit reshape via .view(3,1,1) or unsqueeze
```
Now dimensions align correctly: the first dim is 3 vs 3 (equal), the second is 224 vs 1 (broadcast), and the third is 224 vs 1 (broadcast). Each channel is normalized by its own mean/std across all 224×224 pixel locations.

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

**4. Incompatible shapes after reshape:** If the reshaped tensors still have dimensions that are incompatible for broadcasting (for example, if `mean_values` had 4 values instead of 3 and was reshaped to (4, 1, 1) while `pixel_values` has shape (3, 224, 224)), PyTorch would raise a `RuntimeError`. For dimensions to be broadcast-compatible they must either:
- Be equal, or
- One of them is 1 (the size-1 dimension is virtually replicated to match the other), or
- One of them doesn't exist in the smaller-rank tensor (treated as size 1)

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