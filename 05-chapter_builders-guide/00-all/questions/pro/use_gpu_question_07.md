# Use Gpu - Question 7

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

### Question 7: Memory Optimization Strategies
**Question Type:** Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Evaluate different strategies for optimizing GPU memory usage  
**Estimated Time:** 6 minutes  

**Question Text:**
Your training process is running out of GPU memory. Rank the following optimization strategies from most to least effective in terms of memory savings (assume all are applicable):

1. Gradient accumulation
2. Mixed precision training (FP16)
3. Gradient checkpointing
4. Reducing batch size

**Answer Options:**
A) 4, 2, 3, 1
B) 3, 2, 1, 4
C) 2, 4, 3, 1
D) 1, 3, 2, 4

**Correct Answer:** B

**Detailed Explanation:**
The ranking from most to least memory savings is: **Gradient checkpointing (3)** can reduce memory by 50-80% by trading computation for memory, recomputing activations during backward pass. **Mixed precision (2)** typically saves 40-50% memory by using 16-bit instead of 32-bit precision. **Gradient accumulation (1)** saves moderate memory by simulating larger batches without storing all activations simultaneously. **Reducing batch size (4)** is linear but may hurt convergence and is often the least preferred option. Gradient checkpointing offers the highest memory savings but increases computational overhead, while mixed precision provides significant savings with minimal performance impact.

**Related Concepts:** Memory optimization, gradient checkpointing, mixed precision, activation memory, trade-offs

---