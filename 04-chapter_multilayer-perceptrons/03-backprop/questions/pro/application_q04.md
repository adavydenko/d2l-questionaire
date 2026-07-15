# Application Question 4: Memory Footprint Analysis

**Difficulty Level:** Medium  
**Learning Objective:** Analyze memory footprint requirements for training different neural network architectures  
**Format:** Calculation Problem  
**Estimated Time:** 3 minutes

## Question

You are designing a convolutional neural network for deployment on a mobile device with limited memory. Calculate the memory requirements for storing activations during forward propagation.

**Network Architecture:**
- Input: 224×224×3 RGB images
- Conv1: 64 filters, 7×7 kernel, stride=2, padding=3 → Output: 112×112×64
- MaxPool1: 3×3 kernel, stride=2 → Output: 56×56×64  
- Conv2: 128 filters, 3×3 kernel, stride=1, padding=1 → Output: 56×56×128
- Global Average Pool → Output: 1×1×128
- Fully Connected: 128 → 10 (classification)

**Task:** Calculate the total memory required to store all intermediate activations for one forward pass of a **single image (batch size = 1)**, assuming 32-bit floating point numbers (4 bytes each).

## Answer

**Memory Calculation:**
```
Input: 224 × 224 × 3 = 150,528 values
Conv1 output: 112 × 112 × 64 = 802,816 values  
MaxPool1 output: 56 × 56 × 64 = 200,704 values
Conv2 output: 56 × 56 × 128 = 401,408 values
Global Avg Pool: 1 × 1 × 128 = 128 values
FC output: 10 values

Total values = 150,528 + 802,816 + 200,704 + 401,408 + 128 + 10 = 1,555,594
Total memory = 1,555,594 × 4 bytes = 6,222,376 bytes ≈ 6.22 MB
```

## Explanation

Memory analysis for neural networks involves:
1. **Activation Storage:** Each layer's output must be stored for backpropagation
2. **Data Type Impact:** Float32 (4 bytes) vs Float16 (2 bytes) significantly affects memory
3. **Batch Size Multiplication:** Memory scales linearly with batch size
4. **Optimization Opportunities:** Techniques like gradient checkpointing can reduce memory at the cost of computation

## Related Concepts

- Memory optimization
- Activation storage
- Batch processing
- Mobile deployment