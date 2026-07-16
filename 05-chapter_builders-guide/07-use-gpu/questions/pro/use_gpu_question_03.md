# Use Gpu - Question 3

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

### Question 3: Memory Management Basics
**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Understand basic GPU memory management concepts  
**Estimated Time:** 3 minutes  

**Question Text:**
What is the primary limitation when working with GPU memory compared to system RAM? Select exactly one answer from the options below.

**Answer Options:**
A) GPU memory is slower than system RAM
B) GPU memory capacity is typically much smaller than system RAM
C) GPU memory cannot store floating-point numbers
D) GPU memory requires special data structures

**Correct Answer:** B

**Detailed Explanation:**
The primary limitation of GPU memory is its typically smaller capacity compared to system RAM. While modern GPUs may have 8-32GB of memory, system RAM commonly ranges from 16-128GB or more. This limitation means that large datasets, models, or batch sizes may not fit entirely in GPU memory, requiring techniques like gradient accumulation, model parallelism, or data streaming. GPU memory is actually faster than system RAM for GPU computations, but the capacity constraint is the main practical limitation developers face.

**Related Concepts:** Memory hierarchy, GPU VRAM, batch size limitations, out-of-memory errors

---

## APPLICATION QUESTIONS (Medium)
