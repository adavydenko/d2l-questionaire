# Use Gpu - Question 7

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

### Question 7: Memory Optimization Strategies
**Question Type:** Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Evaluate different strategies for optimizing GPU memory usage  
**Estimated Time:** 6 minutes  

**Question Text:**
Your training process is running out of GPU memory. You want to recover memory while **keeping the effective batch size constant** (i.e., the number of samples whose gradients are averaged per parameter update must not change). Rank the following optimization strategies from most to least effective in terms of GPU memory savings under this constraint (assume all are applicable):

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
The ranking from most to least memory savings **when the effective batch size must remain constant** is:

**Gradient checkpointing (3)** — most savings. It discards intermediate activations during the forward pass and recomputes them on demand during the backward pass, reducing activation memory by 50–80% at the cost of roughly 33% more compute. This saving is independent of batch size.

**Mixed precision (2)** — second. Storing parameters, activations, and gradients in FP16 instead of FP32 roughly halves total memory (the FP32 master copy adds back ~25%, so net savings are ~40–50%). Applies to both activation and weight memory.

**Gradient accumulation (1)** — third, under the constant-effective-batch constraint. By splitting an effective batch of size B into N micro-batches of size B/N and accumulating gradients, only B/N samples' activations need to be in memory at once — a savings proportional to 1/N. Crucially, effective batch size is preserved, so training dynamics are unchanged.

**Reducing batch size (4)** — least preferred under this constraint, because shrinking the batch size changes the effective batch size. Smaller effective batches alter gradient noise and may require retuning the learning rate and other hyperparameters to restore convergence quality. When training dynamics cannot be compromised, this option is the last resort.

Note: if the effective batch size constraint is removed, reducing batch size and gradient accumulation save *equivalent* activation memory (both reduce the per-step sample count). The constraint in this question is what places gradient accumulation above simply reducing the batch size.

**Related Concepts:** Memory optimization, gradient checkpointing, mixed precision, activation memory, trade-offs

---
