# Init Param - Question 2

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type**: Multiple Choice  
**Difficulty Level**: Easy  
**Learning Objective**: Identify PyTorch's default initialization behavior for common layer types  
**Estimated Time**: 4 minutes  
**Related Concepts**: PyTorch layers, default initialization, uniform distribution

**Question Text**: 
What is the default weight initialization method used by PyTorch's `torch.nn.Linear` layer?

**Answer Options**:
A) Xavier normal initialization  
B) He normal initialization  
C) Uniform distribution within [-√(1/fan_in), √(1/fan_in)]  
D) Standard normal distribution (mean=0, std=1)

**Correct Answer**: C

**Detailed Explanation**:
PyTorch's `torch.nn.Linear` layer uses uniform distribution initialization by default. Specifically:
- **Weights**: Initialized from uniform distribution U(-√(1/fan_in), √(1/fan_in))
- **Biases**: Initialized from the same uniform distribution if bias=True

Where `fan_in` is the number of input features to the layer. This initialization method:
- Helps maintain reasonable variance in forward pass
- Prevents initial saturation of activation functions
- Is based on the principle of keeping the variance of outputs roughly equal to the variance of inputs

You can verify this by examining the source code or by checking the values of a newly created linear layer before training.

---

#