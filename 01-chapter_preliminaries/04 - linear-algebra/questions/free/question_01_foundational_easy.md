# Question 1 - Foundational (Easy)

## Question Details
- **Question Number:** 1
- **Difficulty Level:** Easy
- **Question Type:** Multiple Choice
- **Learning Objective:** Test basic understanding of tensor hierarchy and mathematical notation
- **Estimated Time:** 2 minutes

## Question

In the context of deep learning and linear algebra, which of the following correctly describes the relationship between scalars, vectors, matrices, and tensors?

**A)** Scalars are 1st-order tensors, vectors are 2nd-order tensors, and matrices are 3rd-order tensors

**B)** Scalars are 0th-order tensors, vectors are 1st-order tensors, and matrices are 2nd-order tensors

**C)** All mathematical objects in linear algebra are matrices with different dimensions

**D)** Tensors are only used for objects with more than 3 dimensions

**E)** Scalars and vectors are fundamentally different from tensors

## Correct Answer
**B)** Scalars are 0th-order tensors, vectors are 1st-order tensors, and matrices are 2nd-order tensors

## Detailed Explanation

### Correct Answer (B):
The tensor hierarchy follows a clear order system:
- **Scalars**: 0th-order tensors (no axes) - single numerical values like `x = 3.0`
- **Vectors**: 1st-order tensors (1 axis) - fixed-length arrays like `[0, 1, 2]`
- **Matrices**: 2nd-order tensors (2 axes) - rectangular arrays with rows and columns
- **Higher-order tensors**: nth-order tensors (n axes) - generalized arrays

This classification is based on the number of axes (dimensions) each object has, not the number of elements.

### Why Other Options Are Incorrect:

**Option A**: Incorrect indexing - shifts all orders up by 1. This misrepresents the fundamental definition where scalars have zero axes.

**Option C**: Oversimplification - while matrices are 2D arrays, scalars and vectors have distinct mathematical properties and cannot be reduced to "matrices with different dimensions."

**Option D**: Incomplete understanding - tensors include all orders (0th, 1st, 2nd, and higher). The term "tensor" encompasses the entire hierarchy.

**Option E**: Conceptual error - scalars, vectors, and matrices are all special cases of tensors, not separate mathematical objects.

## Related Concepts
- Tensor notation: $x$ (scalar), $\mathbf{x}$ (vector), $\mathbf{X}$ (matrix), $\mathsf{X}$ (general tensor)
- Shape representation: scalar (), vector (n,), matrix (m,n), tensor (d₁,d₂,...,dₖ)
- PyTorch implementation: `torch.tensor(3.0)` (scalar), `torch.arange(3)` (vector), `torch.arange(6).reshape(2,3)` (matrix)

## Real-world Application
Understanding tensor hierarchy is crucial for:
- Neural network architectures (input shapes, layer compatibility)
- Computer vision (images as 3rd-order tensors: height × width × channels)
- Natural language processing (text sequences as 2nd-order tensors: batch × sequence_length)