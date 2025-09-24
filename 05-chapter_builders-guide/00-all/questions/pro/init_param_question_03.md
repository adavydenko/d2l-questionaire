# Init Param - Question 3

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type**: True/False  
**Difficulty Level**: Easy  
**Learning Objective**: Understand the relationship between initialization and activation functions  
**Estimated Time**: 3 minutes  
**Related Concepts**: Activation functions, gradient flow, initialization strategies

**Question Text**: 
True or False: The choice of activation function should influence your parameter initialization strategy.

**Answer Options**:
A) True  
B) False

**Correct Answer**: A

**Detailed Explanation**:
**True**. The choice of activation function should definitely influence your parameter initialization strategy because different activation functions have different mathematical properties that affect gradient flow:

**ReLU and variants**: 
- He initialization (normal or uniform) is recommended
- Accounts for the fact that ReLU zeros out negative values
- Uses fan_in for variance calculation

**Tanh and Sigmoid**: 
- Xavier/Glorot initialization works well
- These functions are symmetric around zero
- Uses (fan_in + fan_out)/2 for variance calculation

**Linear activation**: 
- Xavier initialization is appropriate
- No nonlinearity to consider

The key insight is that initialization methods are designed to maintain appropriate signal variance through the network, and this depends heavily on how the activation function transforms the input distribution. Using the wrong initialization for your activation function can lead to vanishing or exploding gradients.

---

## APPLICATION QUESTIONS (Medium)

#