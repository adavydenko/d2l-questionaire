# Init Param - Question 6

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type**: Multiple Choice  
**Difficulty Level**: Medium  
**Learning Objective**: Understand the mathematical principles behind Xavier and He initialization  
**Estimated Time**: 6 minutes  
**Related Concepts**: Variance preservation, fan_in, fan_out, mathematical foundations

**Question Text**: 
Consider a linear layer with 128 input features and 64 output features. What would be the standard deviation used for He normal initialization of this layer's weights?

**Answer Options**:
A) √(2/128) ≈ 0.125  
B) √(2/64) ≈ 0.177  
C) √(2/192) ≈ 0.102  
D) √(1/128) ≈ 0.088

**Correct Answer**: A

**Detailed Explanation**:
**He normal initialization** uses the formula: std = √(2/fan_in)

**Given parameters**:
- Input features (fan_in) = 128
- Output features (fan_out) = 64

**Calculation**:
- std = √(2/fan_in) = √(2/128) = √(0.015625) ≈ 0.125

**Why this formula**:
1. **Variance preservation**: He initialization aims to keep the variance of outputs roughly equal to variance of inputs
2. **ReLU consideration**: The factor of 2 compensates for ReLU activation zeroing out negative values
3. **Fan_in focus**: Uses only input dimension because it's the variance of the weighted sum that matters for forward pass

**Comparison with other methods**:
- **Xavier normal**: std = √(2/(fan_in + fan_out)) = √(2/192) ≈ 0.102
- **Basic normal**: std = √(1/fan_in) ≈ 0.088
- **He uniform**: range = [-√(6/fan_in), √(6/fan_in)]

The mathematical derivation comes from analyzing how variance propagates through linear transformations and ReLU activations.

---

#