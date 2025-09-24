# Question 4: Foundational - Framework Knowledge

**Difficulty Level:** Easy  
**Learning Objective:** Test basic knowledge of autograd implementation across frameworks  
**Question Type:** Multiple Choice  
**Estimated Time:** 2 minutes  

## Question:
Which of the following deep learning frameworks support automatic differentiation as discussed in the chapter?

A) Only PyTorch and TensorFlow  
B) PyTorch, MXNet, JAX, and TensorFlow  
C) Only PyTorch, TensorFlow, and Keras  
D) PyTorch, TensorFlow, Caffe, and Theano  

## Correct Answer:
B) PyTorch, MXNet, JAX, and TensorFlow

## Detailed Explanation:
**Correct Answer (B):** The chapter explicitly demonstrates automatic differentiation implementation across four major frameworks: PyTorch, MXNet, JAX, and TensorFlow. Each framework is shown with specific code examples for computing gradients.

**Why other options are incorrect:**
- A) Misses MXNet and JAX, which are extensively covered
- C) Keras is not mentioned as a separate framework (it's typically a high-level API for TensorFlow)
- D) Caffe and Theano are not covered in this chapter

**Framework-specific notes:**
- **PyTorch**: Uses `requires_grad_()` and `.backward()`
- **MXNet**: Uses `attach_grad()` and `autograd.record()`
- **JAX**: Uses functional `grad()` transform
- **TensorFlow**: Uses `GradientTape()` context manager

## Related Concepts/Topics:
- Deep learning framework comparison
- Cross-platform implementation
- API design differences
- Framework-specific syntax

## Reference:
Based on the chapter's comprehensive code examples section showing "frameworks_supported: ['PyTorch', 'MXNet', 'JAX', 'TensorFlow']" with detailed implementations for each.