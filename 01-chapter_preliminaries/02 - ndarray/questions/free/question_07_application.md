# Question 7: Memory-Efficient Operations

**Question Type:** Short Answer  
**Difficulty Level:** Medium  
**Learning Objective:** Students can identify and apply memory-efficient tensor operations  
**Estimated Time:** 5 minutes  

## Question Text

A student is working with large tensors in PyTorch and notices their program is running out of memory. They have the following code that updates a tensor:

```python
X = torch.randn(1000, 1000)  # Large tensor
for i in range(100):
    Y = torch.randn(1000, 1000)
    X = X + Y  # This line causes memory issues
```

**Part A:** Explain why this code is memory inefficient.  
**Part B:** Provide two different memory-efficient alternatives to the problematic line.  
**Part C:** What Python function can be used to verify that memory is being reused?  

## Expected Answer

**Part A: Why memory inefficient:**
The operation `X = X + Y` allocates new memory for the result on each iteration. The original `X` tensor is not reused, and new memory is allocated for each addition result. With 100 iterations, this creates many intermediate tensors that consume significant memory before garbage collection.

**Part B: Memory-efficient alternatives:**
1. **Augmented assignment:** `X += Y`
2. **In-place method:** `X.add_(Y)`

Both operations modify `X` in place without allocating a new tensor for the result. Note: slice assignment such as `X[:] = X + Y` is *not* a true in-place alternative — `X + Y` still creates a temporary tensor before the result is copied back, so it does not save peak memory.

**Part C: Verification function:**
The `id()` function in Python can track memory addresses to verify if the same memory location is being reused.

```python
original_id = id(X)
X += Y
print(id(X) == original_id)  # Should print True for in-place operations
```

## Detailed Explanation

**Memory Management Principles:**
- Operations like `X + Y` create new tensors, which is inefficient for repeated operations
- In-place operations modify existing tensors without new allocations
- This is particularly important for large tensors and iterative algorithms

**Framework Differences:**
- **PyTorch/MXNet:** Support true in-place operations with `+=` and trailing-underscore methods (e.g. `add_()`)
- **JAX:** Arrays are immutable, so true in-place operations aren't supported
- **TensorFlow:** `Variables` support `assign()` for mutable operations

## Related Concepts/Topics
- Memory management in deep learning
- In-place operations
- Tensor mutability across frameworks
- Memory profiling and optimization

## References
Section 2.1.5 "Saving Memory" - Memory-efficient tensor operations