# Question 4: Foundational - Multiple Choice

## **Difficulty Level:** Easy
## **Learning Objective:** Test understanding of tensor creation functions across frameworks
## **Topic:** Cross-Framework Tensor Operations

## **Question:**
Which of the following functions would create a tensor/array filled with ones in PyTorch?

A) `torch.zeros()`
B) `torch.ones()`
C) `torch.empty()`
D) `torch.full()`

## **Correct Answer:** B) `torch.ones()`

## **Explanation:**
- **Correct (B):** `torch.ones()` specifically creates a tensor filled with the scalar value 1. This function accepts parameters like size, dtype, device, and requires_grad.
- **Incorrect (A):** `torch.zeros()` creates a tensor filled with zeros, not ones.
- **Incorrect (C):** `torch.empty()` creates an uninitialized tensor with arbitrary values.
- **Incorrect (D):** `torch.full()` can create a tensor filled with any specified value, but requires specifying the fill value explicitly.

## **Example Usage:**
```python
# Creates a 1D tensor with 4 ones
x = torch.ones(4)   # tensor([1., 1., 1., 1.])

# Creates a 2x3 tensor filled with ones
y = torch.ones(2, 3)  # tensor([[1., 1., 1.], [1., 1., 1.]])
```

## **Reference:** Chapter 2.7 Documentation - Code examples and function specifications

## **Estimated Time to Answer:** 2 minutes

## **Related Concepts:**
- PyTorch tensor creation
- Cross-framework equivalence
- Tensor initialization patterns
- Deep learning framework APIs