# Question 3: Tensor Properties

**Question Type:** True/False with Explanation
**Difficulty Level:** Easy
**Learning Objective:** Test understanding of tensor property inspection methods
**Estimated Time:** 2 minutes

## Question

For each statement, indicate True or False and explain your reasoning:

1. In PyTorch, `x.numel()` returns the total number of elements in tensor `x`
2. In all frameworks (PyTorch, MXNet, JAX, TensorFlow), `x.shape` returns exactly the same format
3. For a tensor with shape (3, 4), the total number of elements is 7
4. The shape attribute tells you the length along each axis of a tensor

## Correct Answers

1. **True**
2. **False** 
3. **False**
4. **True**

## Detailed Explanations

**1. True:** `x.numel()` in PyTorch returns the total number of elements. For example, a tensor with shape (3, 4) has 12 elements.

**2. False:** While all frameworks have a shape attribute, the return format varies:
- PyTorch: `torch.Size([12])` 
- MXNet: `(12,)`
- JAX: `(12,)`  
- TensorFlow: `TensorShape([12])`

**3. False:** For a tensor with shape (3, 4), the total number of elements is 3 × 4 = 12, not 7. The total elements equals the product of all dimensions.

**4. True:** The shape attribute provides the length along each axis. For example, shape (3, 4) means 3 elements along the first axis and 4 elements along the second axis.

**Additional Framework Methods:**
- MXNet: `x.size` for total elements
- JAX: `x.size` for total elements  
- TensorFlow: `tf.size(x)` for total elements

## Related Concepts
- Tensor dimensions and axes
- Framework API differences
- Element counting in multidimensional arrays
- Shape interpretation