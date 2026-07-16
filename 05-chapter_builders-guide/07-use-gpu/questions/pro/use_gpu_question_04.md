# Use Gpu - Question 4

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

### Question 4: Tensor Transfer Operations
**Question Type:** Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Analyze the implications and best practices for transferring tensors between devices  
**Estimated Time:** 5 minutes  

**Question Text:**
Consider the following PyTorch code snippet:
```python
# Assume model is on GPU
x = torch.randn(1000, 1000)  # CPU tensor
y = model(x)
```

What is the most likely outcome and the recommended solution? Select exactly one answer from the options below.

**Answer Options:**
A) The code works fine; PyTorch automatically handles device transfer
B) RuntimeError occurs; move x to GPU before passing to model: `x = x.cuda()`
C) The model automatically moves to CPU to process x
D) The operation succeeds but runs very slowly due to repeated transfers

**Correct Answer:** B

**Detailed Explanation:**
This code will raise a RuntimeError because PyTorch requires tensors and model parameters to be on the same device for operations. When the model is on GPU but the input tensor `x` is on CPU, PyTorch cannot perform the forward pass. The recommended solution is to move the input tensor to the same device as the model: `x = x.cuda()` or `x = x.to(device)`. PyTorch does not automatically handle device transfers for performance and memory management reasons - such transfers are expensive operations that should be explicit and controlled by the developer.

**Related Concepts:** Device consistency, tensor-model co-location, explicit transfers, error handling

---
