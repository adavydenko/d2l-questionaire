# Use Gpu - Question 6

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

### Question 6: Co-location Requirements
**Question Type:** Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Understand and apply co-location requirements for GPU operations  
**Estimated Time:** 5 minutes  

**Question Text:**
You have a model with some layers on GPU:0 and others on GPU:1. What is the most efficient approach for handling intermediate tensor transfers during forward pass, assuming the model is too large to fit on a single GPU? Select exactly one answer from the options below.

**Answer Options:**
A) Keep all intermediate tensors on CPU and route transfers through CPU memory
B) Insert synchronous `.to(device)` calls for each intermediate tensor as it crosses the GPU boundary, blocking until each transfer completes before proceeding
C) Implement pipeline parallelism with asynchronous transfers, overlapping GPU:0's computation on the next micro-batch with the transfer of the current micro-batch's output to GPU:1
D) Move the entire model to a single GPU to avoid transfers altogether

**Correct Answer:** C

**Detailed Explanation:**
Pipeline parallelism with asynchronous transfers and overlapped computation is the most efficient approach for multi-GPU models. This technique allows computation on one GPU to proceed while data transfers occur in parallel, hiding transfer latency. Options A and B would create significant overhead due to frequent synchronous transfers. Option D isn't always feasible due to memory constraints or model size. Modern deep learning frameworks support asynchronous operations that can overlap computation and communication, making pipeline parallelism the optimal solution for models that must span multiple devices.

**Related Concepts:** Pipeline parallelism, asynchronous operations, multi-GPU optimization, latency hiding

---
