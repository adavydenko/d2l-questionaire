# Question 5: Broadcasting Fundamentals

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Students can identify when broadcasting will occur  
**Estimated Time:** 3 minutes  

## Question Text

Broadcasting allows elementwise operations between tensors of different shapes. Which pair of tensor shapes will successfully broadcast when performing addition?

A) (3, 4) and (2, 3)  
B) (3, 1) and (1, 4)  
C) (3, 4) and (4, 3)  
D) (2, 3, 4) and (3, 2, 1)  

## Answer Options
- **Correct Answer:** B) (3, 1) and (1, 4)

## Detailed Explanation

**Correct Answer (B):** Broadcasting works by expanding arrays along axes with length 1.

**Why B works:**
- Tensor 1: (3, 1) - has 3 rows, 1 column
- Tensor 2: (1, 4) - has 1 row, 4 columns  
- Broadcasting expands the first tensor across columns and the second across rows
- Result: (3, 4) tensor where each element is the sum of corresponding broadcasted elements

**Why other options don't work:**
- **A) (3, 4) and (2, 3):** Incompatible shapes - cannot align dimensions
- **C) (3, 4) and (4, 3):** Different shapes but no dimension is 1, so no broadcasting possible
- **D) (2, 3, 4) and (3, 2, 1):** While the last dimension can broadcast, the first dimensions are incompatible

**Broadcasting rule:** Dimensions are compared element-wise from the trailing dimension. Dimensions must either be equal, or one of them must be 1.

## Related Concepts/Topics
- Broadcasting mechanism
- Dimension compatibility
- Memory efficiency in tensor operations
- Elementwise binary operations

## References
Section 2.1.4 "Broadcasting" - Broadcasting procedure and examples