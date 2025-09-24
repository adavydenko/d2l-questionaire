# Question 3: Tensor Properties and Shape

**Question Type:** True/False with Explanation  
**Difficulty Level:** Easy  
**Learning Objective:** Students understand tensor shape and size properties  
**Estimated Time:** 3 minutes  

## Question Text

True or False: "When reshaping a tensor using `reshape(-1, 4)`, the -1 allows PyTorch to automatically infer the appropriate dimension size, but this operation changes the total number of elements in the tensor."

## Correct Answer
**False**

## Detailed Explanation

**Why False:** The statement is incorrect because reshape operations do NOT change the total number of elements in a tensor. The material explicitly states that `reshape` "changes the shape of a tensor without altering its size or values."

**What the statement gets right:**
- The -1 parameter does allow automatic inference of the dimension size
- The syntax `reshape(-1, 4)` is correct

**What the statement gets wrong:**
- Reshaping never changes the total number of elements (numel/size)
- The total number of elements must remain constant during reshaping

**Example:** If you have a tensor with 12 elements shaped as (3, 4), you can reshape it to (-1, 4) which becomes (3, 4), or (2, 6), or (12, 1), but always with exactly 12 elements.

## Related Concepts/Topics
- Tensor shape manipulation
- Memory layout and data preservation
- Automatic dimension inference
- `numel`/`size` property

## References
Section 2.1.1 "Getting Started" - Tensor reshaping and properties