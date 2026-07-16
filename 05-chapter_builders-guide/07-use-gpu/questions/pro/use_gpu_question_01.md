# Use Gpu - Question 1

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

### Question 1: CPU vs GPU Architecture
**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Understand the fundamental architectural differences between CPU and GPU for deep learning computations  
**Estimated Time:** 3 minutes  

**Question Text:**
Which of the following best explains why GPUs are generally preferred over CPUs for training deep neural networks? Select exactly one answer from the options below.

**Answer Options:**
A) GPUs have higher clock speeds than CPUs
B) GPUs have more cores optimized for parallel processing of simple operations
C) GPUs consume less power than CPUs
D) GPUs have larger cache memory than CPUs

**Correct Answer:** B

**Detailed Explanation:**
GPUs are preferred for deep learning because they contain thousands of smaller, simpler cores designed for parallel processing, whereas CPUs have fewer but more complex cores optimized for sequential processing. Deep learning operations like matrix multiplications can be parallelized effectively across GPU cores. While CPUs typically have higher clock speeds and larger caches per core, these advantages don't compensate for the massive parallelization benefits of GPU architecture in deep learning workloads.

**Related Concepts:** Parallel computing, SIMD operations, matrix operations, computational efficiency

---
