# Parameters - Question 1

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 1: Parameter Access Methods Comparison

**Question Type**: Multiple Choice  
**Difficulty Level**: Foundational (Easy)  
**Learning Objective**: Understand the differences between key parameter access methods in PyTorch  
**Estimated Time**: 5 minutes  

**Question Text**:
In PyTorch, what is the key difference between `model.parameters()` and `model.named_parameters()`? Select the single best answer from options A–D below.

**Answer Options**:
A) `parameters()` returns only weights, while `named_parameters()` returns only biases
B) `parameters()` returns parameter tensors only, while `named_parameters()` returns tuples of (name, parameter)
C) `parameters()` includes gradients, while `named_parameters()` does not
D) `parameters()` works only with Sequential models, while `named_parameters()` works with all models

**Correct Answer**: B

**Detailed Explanation**:
The fundamental difference lies in what information is returned:
- `model.parameters()` returns an iterator over raw parameter tensors (torch.nn.Parameter objects) without any naming information
- `model.named_parameters()` returns an iterator over tuples where each tuple contains (`name`, `parameter`), where `name` is a string indicating the path to the parameter (e.g., "conv_block.0.weight")

Both methods return all learnable parameters (weights and biases) that have `requires_grad=True`, and both work with any PyTorch model architecture. The choice between them depends on whether you need to identify which parameter belongs to which layer.

**Related Concepts**: Parameter access, model introspection, parameter naming conventions

---
