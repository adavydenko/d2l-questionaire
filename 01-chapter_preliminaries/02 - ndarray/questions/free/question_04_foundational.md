# Question 4: Tensor Indexing Fundamentals

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Students understand basic tensor indexing and slicing syntax  
**Estimated Time:** 2 minutes  

## Question Text

Given a 3D tensor `X` with shape (4, 3, 2), which of the following indexing operations correctly selects the first two slices along axis 0?

A) `X[:2, :, :]`  
B) `X[0:2, :, :]`  
C) `X[0:2]`  
D) All of A, B, and C are correct  

## Answer Options
- **Correct Answer:** D) All of A, B, and C are correct

## Detailed Explanation

**Correct Answer (D):** All three indexing expressions produce the same result — a tensor of shape (2, 3, 2) containing the first two slices of `X` along axis 0.

- **A) `X[:2, :, :]`:** The idiomatic Python form. Omitting the start index in a slice defaults it to 0, so `:2` is exactly equivalent to `0:2`. Explicitly listing `, :, :` for the remaining axes is not required but makes the rank of the tensor clear.
- **B) `X[0:2, :, :]`:** The fully explicit form. Specifying `0:2` and `, :, :` leaves no ambiguity about which axes are being sliced.
- **C) `X[0:2]`:** When fewer indices than dimensions are provided, the unspecified trailing dimensions are implicitly treated as `:` (select all). This is equivalent to `X[0:2, :, :]`.

**Key principle:** In Python (and PyTorch/NumPy), a slice index applied to fewer dimensions than the tensor has is automatically broadcast to "select all" for the remaining dimensions. Additionally, omitting the start of a slice (`start:stop` → `:stop`) defaults `start` to 0.

## Related Concepts/Topics
- Multi-dimensional tensor indexing
- Axis-specific slicing
- Default behavior for partial indexing
- Slice notation (start:stop)

## References
Section 2.1.2 "Indexing and Slicing" - Tensor element access patterns