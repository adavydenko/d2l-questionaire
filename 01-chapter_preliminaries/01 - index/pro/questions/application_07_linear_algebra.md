# Question 07: Linear Algebra Problem Solving (Application)

## Question Metadata
- **Question Number**: 07
- **Question Type**: Practical Problem with Multiple Parts
- **Difficulty Level**: Medium (Application)
- **Learning Objective**: Test ability to apply linear algebra concepts to solve practical deep learning problems
- **Bloom's Taxonomy Level**: Apply/Analyze
- **Related Topics**: Linear Algebra (2.3), Matrix operations, Dot products, Norms
- **Estimated Time to Answer**: 12-15 minutes

## Question

### Context:
You are implementing a simple neural network layer that performs a linear transformation followed by a similarity computation. Given the following scenario:

**Setup**:
- Input feature matrix **X** with shape (100, 64) - representing 100 samples with 64 features each
- Weight matrix **W** with shape (64, 32) - transforming 64 input features to 32 output features  
- Bias vector **b** with shape (32,) - bias terms for the 32 output features
- Reference vector **r** with shape (32,) - a reference pattern for similarity computation

### Part A: Matrix Operations (4 points)
Calculate the output of the linear transformation: **Y = XW + b**

1. What will be the **shape** of the resulting matrix Y?
2. Explain how **broadcasting** enables the addition of bias vector b to the matrix XW.
3. If X contains integer values and W contains floating-point values, what will be the **data type** of Y?

### Part B: Similarity Computation (4 points)
After obtaining Y, you need to compute the cosine similarity between each row of Y and the reference vector r.

Recall: Cosine similarity between vectors u and v is: **cos(θ) = (u · v) / (||u|| × ||v||)**

1. What **dot product** operation would you use to compute u · v for all rows of Y simultaneously?
2. Which **norm** (L1 or L2) should be used in the cosine similarity formula, and why?
3. Write the mathematical expression for computing cosine similarity between all rows of Y and vector r in a single vectorized operation.

### Part C: Memory Optimization (2 points)
Your implementation needs to handle larger datasets efficiently.

1. Suggest **two specific techniques** from the "Saving Memory" concepts that could be applied to this computation.
2. Explain when you might need to use **in-place operations** versus creating new tensors.

## Expected Answer

### Part A: Matrix Operations

**1. Shape of Y**:
- Y will have shape **(100, 32)**
- Reasoning: (100, 64) × (64, 32) → (100, 32), then (100, 32) + (32,) → (100, 32)

**2. Broadcasting Explanation**:
- The bias vector b (32,) is broadcast across the first dimension
- Each of the 100 rows in XW gets the same bias vector b added element-wise
- Broadcasting rules: the smaller array (32,) is conceptually expanded to (100, 32) without copying data
- The addition happens element-wise: Y[i, j] = (XW)[i, j] + b[j] for all i, j

**3. Data Type**:
- Y will have **floating-point data type**
- When operations involve mixed types (integer X, float W), the result promotes to the more precise type (float)
- This ensures no precision loss in the computation

### Part B: Similarity Computation

**1. Dot Product Operation**:
- Use **matrix-vector multiplication**: Y @ r (or Y.dot(r))
- This computes the dot product between each row of Y and vector r simultaneously
- Result shape: (100,) - one dot product value per sample

**2. Norm Selection**:
- Use **L2 norm (Euclidean norm)**
- Cosine similarity specifically requires L2 norm to measure vector magnitude
- L2 norm: ||u|| = √(u₁² + u₂² + ... + uₙ²)
- L1 norm would give Manhattan distance, not appropriate for cosine similarity

**3. Vectorized Cosine Similarity**:
```
cos_sim = (Y @ r) / (torch.norm(Y, dim=1) * torch.norm(r))
```
Where:
- `Y @ r` computes dot products for all rows
- `torch.norm(Y, dim=1)` computes L2 norm for each row
- `torch.norm(r)` computes L2 norm of reference vector
- Division broadcasts appropriately

### Part C: Memory Optimization

**1. Two Memory-Saving Techniques**:

a) **In-place operations**: Use operators like `+=`, `*=` to modify tensors without creating new memory
   - Example: `Y += b` instead of `Y = Y + b`

b) **Gradient computation control**: Use `torch.no_grad()` context when gradients aren't needed
   - Saves memory by not storing intermediate computations for backpropagation

Alternative techniques:
- **Chunking/Batching**: Process data in smaller chunks if full dataset doesn't fit in memory
- **Data type optimization**: Use lower precision (float16 vs float32) when accuracy permits

**2. In-place vs New Tensors**:
- **Use in-place operations** when:
  - Original data is no longer needed
  - Memory is constrained
  - Not computing gradients (in-place ops can break gradient computation)

- **Create new tensors** when:
  - Need to preserve original data
  - Computing gradients (safer for autograd)
  - Operations are part of a computational graph for backpropagation

## Scoring Rubric

**Part A (4 points)**:
- Shape calculation: 1 point
- Broadcasting explanation: 2 points  
- Data type reasoning: 1 point

**Part B (4 points)**:
- Dot product operation: 1 point
- Norm selection with reasoning: 2 points
- Vectorized expression: 1 point

**Part C (2 points)**:
- Two memory techniques: 1 point
- In-place vs new tensor reasoning: 1 point

## Learning Connections
This problem integrates multiple linear algebra concepts:
- **Matrix multiplication** (2.3.10): Understanding shape compatibility
- **Dot products** (2.3.8): Computing similarities
- **Norms** (2.3.11): Vector magnitude calculations
- **Broadcasting** (2.3.5): Efficient tensor operations
- **Memory efficiency** (2.1.5): Practical implementation considerations

## Real-World Applications
- **Recommendation systems**: Computing item similarities
- **Natural language processing**: Semantic similarity between embeddings
- **Computer vision**: Feature matching and image retrieval
- **Neural architecture search**: Comparing network representations

---
*Author: MiniMax Agent*  
*Course: Introduction to Deep Learning*  
*Chapter: 2. Preliminaries - Linear Algebra*