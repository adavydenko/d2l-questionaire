# Question 09: Broadcasting Problem Solving (Application)

## Question Metadata
- **Question Number**: 09
- **Question Type**: Practical Problem with Code Analysis
- **Difficulty Level**: Medium (Application)
- **Learning Objective**: Test ability to solve tensor broadcasting challenges in realistic scenarios
- **Bloom's Taxonomy Level**: Apply/Analyze
- **Related Topics**: Linear Algebra (2.3), Broadcasting, Tensor operations
- **Estimated Time to Answer**: 8-10 minutes

## Question

### Scenario:
You're implementing a batch normalization layer for a convolutional neural network. The layer needs to normalize feature maps across the batch dimension using learned parameters.

**Given Tensors**:
- **feature_maps**: Shape (32, 64, 28, 28) - [batch_size, channels, height, width]
- **running_mean**: Shape (64,) - Running mean for each channel
- **running_var**: Shape (64,) - Running variance for each channel  
- **gamma**: Shape (64,) - Learnable scaling parameter for each channel
- **beta**: Shape (64,) - Learnable shift parameter for each channel
- **epsilon**: Scalar value 1e-5 - Small constant for numerical stability

### The Normalization Formula:
```
output = gamma * ((feature_maps - running_mean) / sqrt(running_var + epsilon)) + beta
```

### Part A: Broadcasting Analysis (3 points)
1. **Identify the broadcasting challenge**: Which operations in the formula require broadcasting, and what are the shape mismatches?

2. **Explain the broadcasting rules**: For each broadcasting operation, describe how the shapes will be aligned and expanded.

3. **Predict intermediate shapes**: What will be the shape after each major operation in the formula?

### Part B: Implementation Strategy (4 points)
Your junior colleague attempts the following implementation but encounters shape errors:

```python
# Attempt 1 - This fails!
normalized = (feature_maps - running_mean) / torch.sqrt(running_var + epsilon)
output = gamma * normalized + beta
```

1. **Diagnose the error**: Why does this implementation fail?

2. **Provide corrected implementation**: Show how to properly reshape the parameters for broadcasting.

3. **Explain your solution**: Why does your fix work in terms of broadcasting rules?

4. **Alternative approach**: Suggest an alternative way to achieve the same result using different tensor operations.

### Part C: Edge Case Handling (3 points)
1. **Zero variance handling**: What happens if `running_var` contains zeros, and how would you handle this?

2. **Memory efficiency**: How could you implement this more memory-efficiently using in-place operations?

3. **Gradient considerations**: What should you be careful about if this operation needs to support automatic differentiation?

## Expected Answer

### Part A: Broadcasting Analysis

**1. Broadcasting Challenges**:
- **feature_maps** (32, 64, 28, 28) vs **running_mean** (64,): Mismatch in dimensions
- **feature_maps** (32, 64, 28, 28) vs **running_var** (64,): Same mismatch pattern
- **gamma** (64,) and **beta** (64,): Same broadcasting challenge

**2. Broadcasting Rules Application**:
- Arrays are aligned from the rightmost dimension
- **running_mean** (64,) becomes conceptually (1, 64, 1, 1) to match (32, 64, 28, 28)
- Missing dimensions are treated as size 1
- Dimensions of size 1 are broadcast to match the corresponding dimension

**3. Intermediate Shapes**:
```
feature_maps - running_mean: (32, 64, 28, 28) - (64,) → (32, 64, 28, 28)
sqrt(running_var + epsilon): (64,) → (64,) [scalar operations don't change shape]
normalized: (32, 64, 28, 28) / (64,) → (32, 64, 28, 28)
gamma * normalized: (64,) * (32, 64, 28, 28) → (32, 64, 28, 28)
final output: (32, 64, 28, 28) + (64,) → (32, 64, 28, 28)
```

### Part B: Implementation Strategy

**1. Error Diagnosis**:
The implementation fails because PyTorch aligns dimensions from the right. A 1D tensor of shape (64,) is implicitly treated as (1, 1, 1, 64), so it aligns against the width dimension (size 28), not the channel dimension (size 64). Since 64 != 28, PyTorch raises a RuntimeError. Explicit reshaping to (1, 64, 1, 1) is required so that the parameter is broadcast across the batch, height, and width dimensions while matching the channel dimension exactly.

**2. Corrected Implementation**:
```python
# Method 1: Explicit reshaping
running_mean = running_mean.view(1, -1, 1, 1)  # (1, 64, 1, 1)
running_var = running_var.view(1, -1, 1, 1)    # (1, 64, 1, 1)
gamma = gamma.view(1, -1, 1, 1)                # (1, 64, 1, 1)
beta = beta.view(1, -1, 1, 1)                  # (1, 64, 1, 1)

normalized = (feature_maps - running_mean) / torch.sqrt(running_var + epsilon)
output = gamma * normalized + beta
```

**3. Solution Explanation**:
- `view(1, -1, 1, 1)` reshapes (64,) to (1, 64, 1, 1)
- This explicit shape makes broadcasting unambiguous
- Now all dimensions align properly: (32, 64, 28, 28) with (1, 64, 1, 1)
- The singleton dimensions broadcast to match the feature map dimensions

**4. Alternative Approach**:
```python
# Method 2: Using unsqueeze
running_mean = running_mean.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
running_var = running_var.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
gamma = gamma.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
beta = beta.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)

# Method 3: Using indexing
normalized = (feature_maps - running_mean[None, :, None, None]) / \
            torch.sqrt(running_var[None, :, None, None] + epsilon)
output = gamma[None, :, None, None] * normalized + beta[None, :, None, None]
```

### Part C: Edge Case Handling

**1. Zero Variance Handling**:
```python
# Problem: Division by zero if running_var contains zeros
# Solution: Clamp minimum variance
running_var_safe = torch.clamp(running_var, min=epsilon)
normalized = (feature_maps - running_mean) / torch.sqrt(running_var_safe + epsilon)

# Alternative: Use epsilon more effectively
normalized = (feature_maps - running_mean) / torch.sqrt(running_var + epsilon)
# This naturally handles near-zero variance
```

**2. Memory Efficiency**:
```python
# In-place operations to save memory
feature_maps.sub_(running_mean.view(1, -1, 1, 1))  # In-place subtraction
feature_maps.div_(torch.sqrt(running_var.view(1, -1, 1, 1) + epsilon))  # In-place division
feature_maps.mul_(gamma.view(1, -1, 1, 1))  # In-place multiplication
feature_maps.add_(beta.view(1, -1, 1, 1))   # In-place addition
# Note: This modifies the original tensor
```

**3. Gradient Considerations**:
- **Avoid in-place operations** during training if you need gradients
- In-place operations can break the computational graph
- Use `.clone()` if you need to preserve the original tensor for gradient computation
- Be careful with numerical stability around zero variance regions

```python
# Gradient-safe implementation
if feature_maps.requires_grad:
    # Use out-of-place operations
    normalized = (feature_maps - running_mean.view(1, -1, 1, 1)) / \
                torch.sqrt(running_var.view(1, -1, 1, 1) + epsilon)
    output = gamma.view(1, -1, 1, 1) * normalized + beta.view(1, -1, 1, 1)
else:
    # Can use in-place for efficiency
    # ... in-place implementation
```

## Scoring Rubric

**Part A (3 points)**:
- Broadcasting identification: 1 point
- Broadcasting rules explanation: 1 point
- Shape prediction: 1 point

**Part B (4 points)**:
- Error diagnosis: 1 point
- Correct implementation: 2 points
- Solution explanation: 1 point

**Part C (3 points)**:
- Zero variance handling: 1 point
- Memory efficiency: 1 point
- Gradient considerations: 1 point

## Learning Connections
This problem integrates:
- **Broadcasting (2.3.5)**: Understanding automatic dimension expansion
- **Tensor Operations (2.3)**: Matrix arithmetic in deep learning contexts
- **Memory Efficiency (2.1.5)**: Practical optimization techniques
- **Automatic Differentiation (2.5)**: Gradient computation considerations

## Real-World Applications
- **Batch Normalization**: Core component in modern neural networks
- **Layer Normalization**: Similar broadcasting patterns
- **Feature Scaling**: Data preprocessing in various ML pipelines
- **Computer Vision**: Essential for CNN training stability

*Course: Introduction to Deep Learning*  
*Chapter: 2. Preliminaries - Linear Algebra*
