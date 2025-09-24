# Question 4: Tensor Indexing Fundamentals

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Students understand basic tensor indexing and slicing syntax  
**Estimated Time:** 2 minutes  

## Question Text

Given a 3D tensor `X` with shape (4, 3, 2), which of the following indexing operations is correct for accessing the first two rows of the tensor?

A) `X[0:2]`  
B) `X[:2, :, :]`  
C) `X[0:2, :, :]`  
D) Both A and C are correct  

## Answer Options
- **Correct Answer:** D) Both A and C are correct

## Detailed Explanation

**Correct Answer (D):** Both indexing methods are equivalent and correct.

**Why both A and C work:**
- **A) `X[0:2]`:** When only one index/slice is specified for a k-th order tensor, it applies along axis 0 (the first dimension). This selects the first two elements along the first axis.
- **C) `X[0:2, :, :]`:** This explicitly specifies the slice for all three dimensions - first two elements of axis 0, all elements of axes 1 and 2.

**Why B is technically correct but less common:**
- **B) `X[:2, :, :]`:** This also works (`:2` means from start to index 2, exclusive), but option A is more commonly seen in practice.

**Key principle:** The material states "When only one index/slice is specified for a k-th order tensor, it applies along axis 0."

## Related Concepts/Topics
- Multi-dimensional tensor indexing
- Axis-specific slicing
- Default behavior for partial indexing
- Slice notation (start:stop)

## References
Section 2.1.2 "Indexing and Slicing" - Tensor element access patterns