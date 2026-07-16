# Parameters - Question 2

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 2: Gradient Access Fundamentals

**Question Type**: Multiple Choice  
**Difficulty Level**: Foundational (Easy)  
**Learning Objective**: Understand gradient access and initialization in PyTorch  
**Estimated Time**: 4 minutes  

**Question Text**:
When you first create a PyTorch model and before running any backpropagation, what is the value of `next(iter(model.parameters())).grad`? Select the single best answer from options A–D below.

Note: `model.parameters()` returns a generator, so it cannot be subscripted with `[0]`; use `next(iter(model.parameters()))` to obtain the first parameter tensor.

**Answer Options**:
A) An empty tensor with the same shape as the parameter
B) A tensor filled with zeros
C) A tensor filled with ones  
D) None

**Correct Answer**: D

**Detailed Explanation**:
When a PyTorch model is first created, the `.grad` attribute of all parameters is `None`. Gradients are only allocated and computed when `loss.backward()` is called for the first time. This is a memory optimization - PyTorch doesn't allocate memory for gradients until they're actually needed.

After the first backward pass, the `.grad` attribute will contain the computed gradients. In subsequent iterations, `optimizer.zero_grad()` is typically called to reset these gradients to zero (not None) to prevent accumulation from previous iterations.

**Related Concepts**: Gradient computation, backpropagation, memory optimization, training loop

---
