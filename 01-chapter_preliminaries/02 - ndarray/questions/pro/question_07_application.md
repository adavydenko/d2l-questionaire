# Question 7: Concatenation and Data Assembly

**Question Type:** Practical Problem Solving
**Difficulty Level:** Medium  
**Learning Objective:** Test understanding of tensor concatenation for data assembly tasks
**Estimated Time:** 5 minutes

## Question

You're building a dataset for training where you need to combine multiple batches of data. You have:

- `batch1`: Shape (32, 784) - 32 images, each flattened to 784 pixels
- `batch2`: Shape (48, 784) - 48 images, same format
- `features1`: Shape (32, 10) - 32 feature vectors of length 10
- `features2`: Shape (32, 15) - 32 different feature vectors of length 15

**Tasks:**
1. Combine `batch1` and `batch2` to create a single dataset. Which axis should you concatenate along?
2. Combine `features1` and `features2` for the same 32 samples. Which axis should you concatenate along?
3. Write PyTorch code for both concatenations
4. Explain what would happen if you used the wrong axis

## Correct Answers

**1. Concatenate batches along axis 0 (rows/samples):**
- Reason: We want to stack more samples, keeping the same feature dimension (784)
- Result shape: (80, 784) - combining 32 + 48 = 80 samples

**2. Concatenate features along axis 1 (columns/features):**
- Reason: We want to combine different features for the same samples
- Result shape: (32, 25) - combining 10 + 15 = 25 features per sample

**3. PyTorch concatenation code:**
```python
import torch

# Simulate the tensors
batch1 = torch.randn(32, 784)
batch2 = torch.randn(48, 784) 
features1 = torch.randn(32, 10)
features2 = torch.randn(32, 15)

# Task 1: Combine batches (more samples)
combined_batches = torch.cat((batch1, batch2), dim=0)
print(f"Combined batches shape: {combined_batches.shape}")  # (80, 784)

# Task 2: Combine features (more features per sample)
combined_features = torch.cat((features1, features2), dim=1)
print(f"Combined features shape: {combined_features.shape}")  # (32, 25)
```

**4. Using wrong axis consequences:**

**Wrong axis for batches (dim=1 instead of dim=0):**
```python
# This would FAIL with shape mismatch error
# torch.cat((batch1, batch2), dim=1)  # ERROR!
# Cannot concatenate shapes (32, 784) and (48, 784) along dimension 1
# because dimension 0 sizes (32 vs 48) don't match
```

**Wrong axis for features (dim=0 instead of dim=1):**
```python
# This would FAIL with shape mismatch error  
# torch.cat((features1, features2), dim=0)  # ERROR!
# Cannot concatenate shapes (32, 10) and (32, 15) along dimension 0
# because dimension 1 sizes (10 vs 15) don't match
```

## Detailed Explanation

**Concatenation Rules:**
- All dimensions except the concatenation dimension must have the same size
- The concatenation dimension determines how tensors are "stacked"
- Axis 0: Stacking "vertically" (adding more rows/samples)
- Axis 1: Stacking "horizontally" (adding more columns/features)

**Common Use Cases:**
- **Training data assembly:** Combining batches from different sources
- **Feature engineering:** Combining different types of features
- **Model outputs:** Combining predictions from multiple models
- **Data augmentation:** Adding augmented samples to original data

**Framework Equivalents:**
- **MXNet:** `np.concatenate([tensor1, tensor2], axis=0)`
- **JAX:** `jnp.concatenate((tensor1, tensor2), axis=0)`
- **TensorFlow:** `tf.concat([tensor1, tensor2], axis=0)`

**Memory Considerations:**
- Concatenation creates a new tensor in memory
- For very large tensors, consider processing in chunks
- Alternative: Use data loaders that handle concatenation dynamically

## Related Concepts
- Tensor dimensions and axes
- Batch processing in machine learning  
- Feature concatenation and fusion
- Data pipeline design
- Memory management in deep learning