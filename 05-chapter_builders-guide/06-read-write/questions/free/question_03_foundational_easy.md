# Question 3: Foundational (Easy)

**Question Type:** Fill-in-the-blank  
**Difficulty Level:** Easy  
**Learning Objective:** Test recall of basic tensor saving syntax in PyTorch  
**Estimated Time:** 2 minutes

## Question:
Complete the following PyTorch code snippet to save a tensor `x` to a file named 'tensor_data':

```python
x = torch.arange(10)
_______._____(__, _____________)
```
*(Fill in the four blanks: module name, function name, object to save, filename string.)*

## Correct Answer:
```python
torch.save(x, 'tensor_data')
```

## Detailed Explanation:
The complete code should be:
```python
x = torch.arange(10)
torch.save(x, 'tensor_data')
```

**Breakdown:**
- **`torch`**: The PyTorch module
- **`.save()`**: The function for saving tensors/objects
- **`x`**: The tensor object to save
- **`'tensor_data'`**: The filename (as a string)

**Loading the saved tensor:**
```python
x_loaded = torch.load('tensor_data')
```

**Key Points:**
- The `save` function requires exactly 2 arguments: the object to save and the filename
- The filename should be provided as a string
- The same pattern works for saving lists and dictionaries of tensors

## Related Concepts/Topics:
- PyTorch tensor operations
- File naming conventions
- Basic I/O operations
- Tensor persistence

## Reference to Material:
From the chapter code example: "x = torch.arange(4); torch.save(x, 'x-file')"