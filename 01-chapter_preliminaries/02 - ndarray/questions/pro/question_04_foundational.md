# Question 4: Basic Indexing and Slicing

**Question Type:** Multiple Choice
**Difficulty Level:** Easy
**Learning Objective:** Test understanding of basic tensor indexing operations
**Estimated Time:** 3 minutes

## Question

Given a 3×4 tensor `X` with the following values:
```
[[ 0,  1,  2,  3],
 [ 4,  5,  6,  7], 
 [ 8,  9, 10, 11]]
```

What does `X[1:3]` return?

A) `[4, 5, 6, 7]` (second row only)
B) `[[4, 5, 6, 7], [8, 9, 10, 11]]` (second and third rows)
C) `[[1, 2], [5, 6], [9, 10]]` (columns 1-2 of all rows)
D) `[[4, 5, 6, 7]]` (second row as 2D tensor)

## Correct Answer
**B) `[[4, 5, 6, 7], [8, 9, 10, 11]]` (second and third rows)**

## Detailed Explanation

**Correct Answer (B):** When using slice notation `[start:stop]` on a tensor, it returns elements from the first index (start) **including** that element, up to but **not including** the stop index. 

- `X[1:3]` means "rows 1 through 2" (index 1 included, index 3 excluded)
- Row index 1: `[4, 5, 6, 7]`
- Row index 2: `[8, 9, 10, 11]`
- Result: Both rows as a 2×4 tensor

**Why other answers are incorrect:**
- **A)** This would be `X[1]` (single row, not a slice)
- **C)** This would be `X[:, 1:3]` (all rows, columns 1-2)
- **D)** This would be `X[1:2]` (slice returning single row as 2D tensor)

**Key Indexing Rules:**
- Slicing uses `[start:stop]` where start is included, stop is excluded
- When only one index is specified for a kth-order tensor, it applies to axis 0 (rows)
- Negative indexing works: `X[-1]` selects the last row
- Single index returns lower dimensional result, slicing preserves dimensions

## Related Concepts
- Python slice notation
- Tensor axis indexing
- Dimensionality preservation
- Negative indexing