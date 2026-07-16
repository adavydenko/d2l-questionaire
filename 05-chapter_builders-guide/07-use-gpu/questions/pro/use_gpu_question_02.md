# Use Gpu - Question 2

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

### Question 2: Basic Tensor Device Allocation
**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Understand basic concepts of tensor device allocation in PyTorch  
**Estimated Time:** 4 minutes  

**Question Text:**
In PyTorch, what happens when you create a tensor without specifying a device? Select exactly one answer from the options below.

**Answer Options:**
A) The tensor is automatically allocated to the GPU if available
B) The tensor is allocated to CPU memory by default
C) PyTorch raises an error requiring explicit device specification
D) The tensor is allocated to the device with the most available memory

**Correct Answer:** B

**Detailed Explanation:**
By default, PyTorch tensors are created on the CPU unless explicitly specified otherwise. This is a design choice for predictability and compatibility, as not all systems have GPUs available. To allocate tensors to GPU, you must explicitly specify the device using methods like `.to('cuda')`, `.cuda()`, or by creating tensors directly on the device using `torch.tensor(data, device='cuda')`. This default behavior ensures that PyTorch code runs on any system, with GPU usage being an explicit optimization choice.

**Related Concepts:** Tensor creation, device specification, CPU/GPU memory spaces, PyTorch defaults

---
