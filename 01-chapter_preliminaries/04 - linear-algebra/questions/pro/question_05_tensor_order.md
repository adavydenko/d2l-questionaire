# Question 5: Tensor Order and Dimensionality

## Question Details
- **Question Number**: 5
- **Difficulty Level**: Easy
- **Question Type**: Multiple Choice
- **Learning Objective**: Test understanding of tensor orders and their corresponding mathematical objects
- **Estimated Time**: 3 minutes
- **Related Concepts**: Tensors, tensor order, scalars, vectors, matrices, dimensionality

## Question

Match each mathematical object with its correct tensor order. Select the option where all mappings are correct:

1. Scalar (single number like 42)
2. Vector with 10 elements  
3. 5×7 matrix
4. 3D array with dimensions 2×4×3

Tensor Orders:
A) 0th-order tensor
B) 1st-order tensor  
C) 2nd-order tensor
D) 3rd-order tensor

## Answer Options
- 1-A, 2-B, 3-C, 4-D
- 1-B, 2-A, 3-D, 4-C
- 1-C, 2-D, 3-A, 4-B
- 1-D, 2-C, 3-B, 4-A

## Correct Answer
**1-A, 2-B, 3-C, 4-D**

## Detailed Explanation

**Understanding Tensor Order**: 
Tensor order (also called rank or degree) refers to the number of indices needed to specify an element.

**Detailed Analysis**:

**1. Scalar → 0th-order tensor (A)**
- A single number requires zero indices to specify
- Example: x = 42 (no subscripts needed)
- This is the most basic tensor

**2. Vector with 10 elements → 1st-order tensor (B)**
- Requires one index to specify an element
- Example: xᵢ where i ranges from 1 to 10
- **x** ∈ ℝ¹⁰

**3. 5×7 matrix → 2nd-order tensor (C)**
- Requires two indices to specify an element
- Example: aᵢⱼ where i ∈ {1,2,3,4,5} and j ∈ {1,2,3,4,5,6,7}
- **A** ∈ ℝ⁵×⁷

**4. 3D array (2×4×3) → 3rd-order tensor (D)**
- Requires three indices to specify an element  
- Example: xᵢⱼₖ where i ∈ {1,2}, j ∈ {1,2,3,4}, k ∈ {1,2,3}
- Common in deep learning for representing batches, channels, and spatial dimensions

**Key Concept**: Tensor order = number of axes = number of indices needed to locate an element

**Deep Learning Context**: 
- Scalars: single values (loss, learning rate)
- Vectors: 1D data (word embeddings, feature vectors)
- Matrices: 2D data (images, weight matrices)
- Higher-order tensors: batch processing, multi-dimensional data

## Reference to Material
This builds on the tensor definition from D2L.ai: "tensors give us a generic way of describing extensions to n-th order arrays."