# Question 17: Predict PyTorch Output

## Question Details
- **Question Number**: 17
- **Difficulty Level**: Medium (Intermediate Coding)
- **Question Type**: Predict Output
- **Learning Objective**: Test understanding of PyTorch tensor operations, broadcasting rules, and linear algebra implementations
- **Estimated Time**: 10 minutes
- **Related Concepts**: Broadcasting, tensor operations, reduction operations, matrix multiplication, PyTorch semantics

## Question

**Predict the exact output** of the following PyTorch code. For each operation, determine both the **output values** and **tensor shapes**. Show your step-by-step reasoning.

```python
import torch

# Set random seed for reproducibility
torch.manual_seed(123)

# Define tensors
A = torch.tensor([[2.0, 1.0], 
                  [0.0, 3.0]])

B = torch.tensor([[1.0, -1.0], 
                  [2.0, 0.0]])

x = torch.tensor([1.0, 2.0])
y = torch.tensor([3.0, -1.0])

print(f"Initial shapes: A={A.shape}, B={B.shape}, x={x.shape}, y={y.shape}")

# Operation 1: Dot product
result_1 = torch.dot(x, y)
print(f"Operation 1 - torch.dot(x, y): {result_1}")

# Operation 2: Matrix multiplication
result_2 = torch.mm(A, B)
print(f"Operation 2 - torch.mm(A, B): {result_2}")

# Operation 3: Broadcasting addition
result_3 = A + x
print(f"Operation 3 - A + x: {result_3}")

# Operation 4: Matrix-vector multiplication
result_4 = torch.mv(A, x)
print(f"Operation 4 - torch.mv(A, x): {result_4}")

# Operation 5: Element-wise multiplication with broadcasting
result_5 = B * y.unsqueeze(0)
print(f"Operation 5 - B * y.unsqueeze(0): {result_5}")

# Operation 6: Frobenius norm
result_6 = torch.norm(A, p='fro')
print(f"Operation 6 - torch.norm(A, p='fro'): {result_6}")

# Operation 7: Sum with keepdims
result_7 = torch.sum(A, dim=1, keepdim=True)
print(f"Operation 7 - torch.sum(A, dim=1, keepdim=True): {result_7}")

# Operation 8: Cumulative sum
result_8 = torch.cumsum(A, dim=0)
print(f"Operation 8 - torch.cumsum(A, dim=0): {result_8}")

# Operation 9: Complex operation
temp = torch.mm(A, B)
result_9 = torch.norm(temp, p=1)
print(f"Operation 9 - torch.norm(torch.mm(A, B), p=1): {result_9}")

# Operation 10: Broadcasting with different shapes
result_10 = A * x.unsqueeze(1)
print(f"Operation 10 - A * x.unsqueeze(1): {result_10}")
```

**Tasks:**
a) Predict the exact output for each operation, including tensor shapes
b) Explain the broadcasting rules applied in operations 3, 5, and 10
c) Verify your predictions by explaining the mathematical computations step-by-step for operations 2, 4, and 9
d) Identify which operations change tensor dimensions and explain why

## Correct Answer

**Given Input Values:**
- A = [[2.0, 1.0], [0.0, 3.0]] (shape: [2, 2])
- B = [[1.0, -1.0], [2.0, 0.0]] (shape: [2, 2]) 
- x = [1.0, 2.0] (shape: [2])
- y = [3.0, -1.0] (shape: [2])

**Part a): Predicted Output**

```
Initial shapes: A=torch.Size([2, 2]), B=torch.Size([2, 2]), x=torch.Size([2]), y=torch.Size([2])

Operation 1 - torch.dot(x, y): tensor(1.0)

Operation 2 - torch.mm(A, B): tensor([[4.0, -2.0],
                                     [6.0, 0.0]])

Operation 3 - A + x: tensor([[3.0, 3.0],
                            [1.0, 5.0]])

Operation 4 - torch.mv(A, x): tensor([4.0, 6.0])

Operation 5 - B * y.unsqueeze(0): tensor([[3.0, 1.0],
                                         [6.0, -0.0]])

Operation 6 - torch.norm(A, p='fro'): tensor(3.7417)

Operation 7 - torch.sum(A, dim=1, keepdim=True): tensor([[3.0],
                                                        [3.0]])

Operation 8 - torch.cumsum(A, dim=0): tensor([[2.0, 1.0],
                                             [2.0, 4.0]])

Operation 9 - torch.norm(torch.mm(A, B), p=1): tensor(12.0)

Operation 10 - A * x.unsqueeze(1): tensor([[2.0, 2.0],
                                          [0.0, 6.0]])
```

**Part b): Broadcasting Rules Explanation**

**Operation 3: A + x**
- A shape: [2, 2]
- x shape: [2]
- Broadcasting rule: x is broadcast to [2, 2] by repeating along dimension 0
- x becomes [[1.0, 2.0], [1.0, 2.0]]
- Result: Element-wise addition

**Operation 5: B * y.unsqueeze(0)**
- B shape: [2, 2]
- y.unsqueeze(0) shape: [1, 2] (adds dimension at position 0)
- Broadcasting rule: [1, 2] broadcasts to [2, 2] by repeating along dimension 0
- y.unsqueeze(0) becomes [[3.0, -1.0], [3.0, -1.0]]
- Result: Element-wise multiplication

**Operation 10: A * x.unsqueeze(1)**
- A shape: [2, 2]
- x.unsqueeze(1) shape: [2, 1] (adds dimension at position 1)
- Broadcasting rule: [2, 1] broadcasts to [2, 2] by repeating along dimension 1
- x.unsqueeze(1) becomes [[1.0, 1.0], [2.0, 2.0]]
- Result: Element-wise multiplication

**Part c): Mathematical Computations**

**Operation 2: torch.mm(A, B)**
```
A @ B = [[2.0, 1.0]     [[1.0, -1.0]
         [0.0, 3.0]]  @  [2.0,  0.0]]

Result[0,0] = (2.0×1.0) + (1.0×2.0) = 2.0 + 2.0 = 4.0
Result[0,1] = (2.0×-1.0) + (1.0×0.0) = -2.0 + 0.0 = -2.0
Result[1,0] = (0.0×1.0) + (3.0×2.0) = 0.0 + 6.0 = 6.0
Result[1,1] = (0.0×-1.0) + (3.0×0.0) = 0.0 + 0.0 = 0.0

Result: [[4.0, -2.0], [6.0, 0.0]]
```

**Operation 4: torch.mv(A, x)**
```
A @ x = [[2.0, 1.0]     [1.0]
         [0.0, 3.0]]  @  [2.0]

Result[0] = (2.0×1.0) + (1.0×2.0) = 2.0 + 2.0 = 4.0
Result[1] = (0.0×1.0) + (3.0×2.0) = 0.0 + 6.0 = 6.0

Result: [4.0, 6.0]
```

**Operation 9: torch.norm(torch.mm(A, B), p=1)**
```
Step 1: torch.mm(A, B) = [[4.0, -2.0], [6.0, 0.0]] (from Operation 2)

Step 2: L1 norm = sum of absolute values of all elements
L1 norm = |4.0| + |-2.0| + |6.0| + |0.0|
        = 4.0 + 2.0 + 6.0 + 0.0
        = 12.0

Result: 12.0
```

**Part d): Operations that Change Tensor Dimensions**

**Dimension-Changing Operations:**

1. **Operation 1** (torch.dot): [2] × [2] → scalar
   - **Reason**: Dot product reduces two vectors to a single scalar value

2. **Operation 4** (torch.mv): [2,2] × [2] → [2]
   - **Reason**: Matrix-vector multiplication reduces dimensionality from matrix to vector

3. **Operation 6** (torch.norm): [2,2] → scalar
   - **Reason**: Frobenius norm reduces entire matrix to single magnitude value

4. **Operation 7** (torch.sum with keepdim=True): [2,2] → [2,1]
   - **Reason**: Sum along dim=1 eliminates that dimension, but keepdim=True preserves it as size 1

5. **Operation 9** (torch.norm of matrix): [2,2] → scalar
   - **Reason**: L1 norm reduces entire matrix to single value

**Dimension-Preserving Operations:**
- Operations 2, 3, 5, 8, 10: All maintain [2,2] shape
- **Reason**: These are element-wise operations or operations that preserve matrix structure

**Key Insights:**
- **Reduction operations** (norms, sums without keepdim) decrease dimensions
- **Element-wise operations** (broadcasting +, *, etc.) preserve dimensions
- **Matrix multiplication** follows specific rules: [m,n] × [n,p] → [m,p]
- **keepdim=True** preserves number of dimensions but may change sizes to 1

## Detailed Explanation

**Broadcasting Mechanics:**
1. **Alignment**: Tensors are aligned from the rightmost dimension
2. **Size comparison**: Dimensions are compatible if they're equal or one is 1
3. **Expansion**: Dimensions of size 1 are "stretched" to match
4. **Missing dimensions**: Treated as size 1

**PyTorch Specific Behaviors:**
- `unsqueeze(dim)` adds a dimension of size 1 at specified position
- `keepdim=True` in reduction operations preserves tensor rank
- Matrix operations follow standard linear algebra rules
- Broadcasting happens automatically for compatible shapes

**Common Pitfalls Tested:**
- Understanding when broadcasting applies vs matrix multiplication
- Predicting shapes after unsqueeze operations  
- Knowing which operations reduce dimensionality
- Computing norms correctly (element-wise operations vs reductions)

## Reference to Material
This question tests practical understanding of PyTorch implementations of concepts from the D2L.ai linear algebra chapter: dot products, matrix multiplication, broadcasting, norms, and reduction operations, requiring students to predict exact computational behavior.