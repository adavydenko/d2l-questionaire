# Use Gpu - Question 6

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

### Question 6: Co-location Requirements
**Question Type:** Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Understand and apply co-location requirements for GPU operations  
**Estimated Time:** 5 minutes  

**Question Text:**
You have a model with some layers on GPU:0 and others on GPU:1. What is the most efficient approach for handling intermediate tensor transfers during forward pass?

**Answer Options:**
A) Keep all intermediate tensors on CPU and transfer only when needed
B) Use `.to(device)` calls for each intermediate tensor as it's passed between layers
C) Implement pipeline parallelism with asynchronous transfers and overlapped computation
D) Move the entire model to a single GPU to avoid transfers

**Correct Answer:** C

**Detailed Explanation:**
Pipeline parallelism with asynchronous transfers and overlapped computation is the most efficient approach for multi-GPU models. This technique allows computation on one GPU to proceed while data transfers occur in parallel, hiding transfer latency. Options A and B would create significant overhead due to frequent synchronous transfers. Option D isn't always feasible due to memory constraints or model size. Modern deep learning frameworks support asynchronous operations that can overlap computation and communication, making pipeline parallelism the optimal solution for models that must span multiple devices.

**Related Concepts:** Pipeline parallelism, asynchronous operations, multi-GPU optimization, latency hiding

---