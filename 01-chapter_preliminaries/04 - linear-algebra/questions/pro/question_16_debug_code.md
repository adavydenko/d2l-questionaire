# Question 16: Debug Linear Algebra Implementation

## Question Details
- **Question Number**: 16
- **Difficulty Level**: Medium (Basic Coding)
- **Question Type**: Debug/Fix Code
- **Learning Objective**: Test ability to identify and fix common implementation errors in linear algebra operations
- **Estimated Time**: 8 minutes
- **Related Concepts**: Matrix operations, broadcasting, tensor dimensions, PyTorch implementation

## Question

A student has implemented a function to calculate various norms and perform matrix operations, but their code contains several bugs. **Identify all bugs and provide the corrected version** with explanations.

```python
import torch
import torch.nn.functional as F

def linear_algebra_operations(x, y, W):
    """
    Perform various linear algebra operations.
    
    Args:
        x: vector of shape [d]
        y: vector of shape [d] 
        W: matrix of shape [m, d]
    
    Returns:
        dict with results of various operations
    """
    results = {}
    
    # Bug 1: Calculate dot product
    dot_product = torch.dot(x, y.T)
    results['dot_product'] = dot_product
    
    # Bug 2: Calculate L1 norm of x
    l1_norm = torch.norm(x, p=1, dim=1)
    results['l1_norm'] = l1_norm
    
    # Bug 3: Calculate L2 norm of x  
    l2_norm = torch.norm(x, p=2)
    results['l2_norm'] = l2_norm
    
    # Bug 4: Matrix-vector multiplication
    mv_result = torch.mm(W, x)
    results['matrix_vector'] = mv_result
    
    # Bug 5: Frobenius norm of W
    frobenius = torch.norm(W, p='fro', dim=[0, 1])
    results['frobenius'] = frobenius
    
    # Bug 6: Add scalar 1.0 to all elements of W
    W_plus_one = W + torch.ones_like(W)
    results['W_plus_scalar'] = W_plus_one
    
    # Bug 7: Element-wise multiplication of two matrices
    WW = W * W.transpose(0, 1)
    results['hadamard_square'] = WW
    
    return results

# Test the function
if __name__ == "__main__":
    torch.manual_seed(42)
    x = torch.randn(5)
    y = torch.randn(5)
    W = torch.randn(3, 5)
    
    result = linear_algebra_operations(x, y, W)
    print(f"Results: {result}")
```

**Tasks:**
a) Identify each bug by line number and explain what's wrong
b) Provide the corrected code with proper explanations
c) Explain what the correct output dimensions should be for each operation
d) Add one additional test case that would help catch these types of errors in the future

## Correct Answer

**Part a): Bug Identification**

**Bug 1 (Line 34)**: `torch.dot(x, y.T)`
- **Problem**: `y.T` is incorrect - vectors don't have transpose in the traditional sense, and `torch.dot` expects 1D tensors
- **Issue**: For 1D tensors, `.T` doesn't change anything, but it's conceptually wrong

**Bug 2 (Line 38)**: `torch.norm(x, p=1, dim=1)`
- **Problem**: `dim=1` is incorrect - vector `x` is 1D (shape [d]), so dimension 1 doesn't exist
- **Error**: Will cause runtime error or unexpected behavior

**Bug 3 (Line 42)**: This line is actually **correct**
- L2 norm calculation is proper for 1D tensor

**Bug 4 (Line 46)**: `torch.mm(W, x)`
- **Problem**: `torch.mm` expects 2D tensors, but `x` is 1D
- **Solution**: Use `torch.mv` for matrix-vector multiplication or reshape `x`

**Bug 5 (Line 50)**: `torch.norm(W, p='fro', dim=[0, 1])`
- **Problem**: When computing Frobenius norm, `dim` parameter shouldn't be specified (or should be `None`)
- **Issue**: Frobenius norm is over all elements, not along specific dimensions

**Bug 6 (Line 54)**: This line is **correct**
- Broadcasting works properly here

**Bug 7 (Line 58)**: `W * W.transpose(0, 1)`
- **Problem**: This isn't element-wise multiplication of W with itself
- **Issue**: `W.transpose(0, 1)` changes dimensions from [m,d] to [d,m], so shapes don't match for element-wise multiplication
- **Intent**: Should be `W * W` for Hadamard square

**Part b): Corrected Code**

```python
import torch
import torch.nn.functional as F

def linear_algebra_operations(x, y, W):
    """
    Perform various linear algebra operations.
    
    Args:
        x: vector of shape [d]
        y: vector of shape [d] 
        W: matrix of shape [m, d]
    
    Returns:
        dict with results of various operations
    """
    results = {}
    
    # Fixed Bug 1: Calculate dot product
    dot_product = torch.dot(x, y)  # Remove .T, both are 1D vectors
    results['dot_product'] = dot_product
    
    # Fixed Bug 2: Calculate L1 norm of x
    l1_norm = torch.norm(x, p=1)  # Remove dim=1, x is 1D
    results['l1_norm'] = l1_norm
    
    # Bug 3: Calculate L2 norm of x (was correct)
    l2_norm = torch.norm(x, p=2)
    results['l2_norm'] = l2_norm
    
    # Fixed Bug 4: Matrix-vector multiplication
    mv_result = torch.mv(W, x)  # Use torch.mv instead of torch.mm
    # Alternative: torch.mm(W, x.unsqueeze(1)).squeeze(1)
    results['matrix_vector'] = mv_result
    
    # Fixed Bug 5: Frobenius norm of W
    frobenius = torch.norm(W, p='fro')  # Remove dim parameter
    results['frobenius'] = frobenius
    
    # Bug 6: Add scalar 1.0 to all elements of W (was correct)
    W_plus_one = W + 1.0  # Can simplify, broadcasting handles it
    results['W_plus_scalar'] = W_plus_one
    
    # Fixed Bug 7: Element-wise multiplication (Hadamard square)
    WW = W * W  # Remove transpose - want element-wise square
    results['hadamard_square'] = WW
    
    return results

# Enhanced test function
def test_linear_algebra_operations():
    torch.manual_seed(42)
    x = torch.randn(5)
    y = torch.randn(5)
    W = torch.randn(3, 5)
    
    print(f"Input shapes: x={x.shape}, y={y.shape}, W={W.shape}")
    
    result = linear_algebra_operations(x, y, W)
    
    # Print results with shape information
    for key, value in result.items():
        if isinstance(value, torch.Tensor):
            print(f"{key}: shape={value.shape}, value={value}")
        else:
            print(f"{key}: {value}")
    
    return result

if __name__ == "__main__":
    test_linear_algebra_operations()
```

**Part c): Correct Output Dimensions**

- **dot_product**: Scalar (shape: `[]` or `torch.Size([])`)
- **l1_norm**: Scalar (shape: `[]`)
- **l2_norm**: Scalar (shape: `[]`)
- **matrix_vector**: Vector of shape `[m]` where `m=3` (shape: `torch.Size([3])`)
- **frobenius**: Scalar (shape: `[]`)
- **W_plus_scalar**: Matrix of shape `[m, d]` where `m=3, d=5` (shape: `torch.Size([3, 5])`)
- **hadamard_square**: Matrix of shape `[m, d]` where `m=3, d=5` (shape: `torch.Size([3, 5])`)

**Part d): Additional Test Case**

```python
def test_edge_cases():
    """
    Additional test case to catch common linear algebra errors.
    """
    print("\n=== Edge Case Testing ===")
    
    # Test case 1: Different sized inputs (should fail gracefully)
    try:
        x_wrong = torch.randn(4)  # Wrong size
        y = torch.randn(5)
        W = torch.randn(3, 5)
        
        # This should fail for dot product
        dot_result = torch.dot(x_wrong, y)
        print("ERROR: Should have failed with mismatched dimensions!")
    except RuntimeError as e:
        print(f"✓ Correctly caught dimension mismatch: {e}")
    
    # Test case 2: Matrix-vector dimension compatibility
    x = torch.randn(5)
    W_wrong = torch.randn(3, 4)  # Wrong inner dimension
    
    try:
        mv_result = torch.mv(W_wrong, x)
        print("ERROR: Should have failed with incompatible dimensions!")
    except RuntimeError as e:
        print(f"✓ Correctly caught matrix-vector dimension mismatch: {e}")
    
    # Test case 3: Verify mathematical properties
    x = torch.tensor([3.0, 4.0])
    expected_l2 = 5.0  # 3-4-5 triangle
    computed_l2 = torch.norm(x, p=2).item()
    
    print(f"Mathematical verification: L2 norm of [3,4] = {computed_l2:.6f} (expected: {expected_l2})")
    assert abs(computed_l2 - expected_l2) < 1e-6, "L2 norm calculation incorrect!"
    print("✓ L2 norm calculation verified")

if __name__ == "__main__":
    test_linear_algebra_operations()
    test_edge_cases()
```

## Detailed Explanation

**Key Learning Points:**

1. **Tensor Dimensions**: Understanding when operations expect 1D vs 2D tensors
2. **Broadcasting**: How PyTorch handles scalar-tensor operations automatically
3. **Function Selection**: Choosing appropriate functions (`torch.mv` vs `torch.mm`)
4. **Norm Computations**: Understanding dimension parameters in norm calculations
5. **Element-wise vs Matrix Operations**: Distinguishing between `*` and matrix multiplication

**Common Student Errors Addressed:**
- Misunderstanding vector transpose operations
- Incorrect dimension specifications in reduction operations
- Confusion between matrix multiplication and element-wise operations
- Wrong function choices for tensor operations

**Best Practices Demonstrated:**
- Proper error handling and testing
- Shape checking and verification
- Mathematical property validation
- Clear documentation and comments

## Reference to Material
This question tests practical implementation of core concepts from the D2L.ai linear algebra chapter: dot products, norms (L1, L2, Frobenius), matrix-vector multiplication, and element-wise operations, requiring students to translate theoretical knowledge into correct code.