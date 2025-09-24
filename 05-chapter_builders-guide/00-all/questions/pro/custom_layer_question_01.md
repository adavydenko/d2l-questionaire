# Custom Layer - Question 1

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 1: Foundational (Easy)

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Understand the fundamental difference between layers with and without parameters  
**Estimated Time:** 3 minutes  
**Related Concepts:** Parameter management, trainable parameters, layer architecture

### Question Text:
Which of the following statements best describes the primary difference between layers with parameters and layers without parameters in deep learning frameworks?

**Answer Options:**
A) Layers with parameters require more computational resources during forward propagation  
B) Layers with parameters contain trainable weights that are updated during backpropagation, while layers without parameters perform transformations without learnable components  
C) Layers without parameters can only be used in the input layer of a neural network  
D) Layers with parameters always require gradient computation, while layers without parameters never do

**Correct Answer:** B

**Detailed Explanation:**
The fundamental distinction lies in whether a layer contains learnable parameters (weights and biases) that are updated during training. Layers with parameters (like Linear, Convolutional layers) contain trainable weights that are optimized through backpropagation. Examples include nn.Linear, nn.Conv2d, etc. Layers without parameters (like ReLU, MaxPool, Flatten) perform fixed mathematical operations or transformations without any learnable components. These layers may still participate in gradient computation for backpropagation, but they don't have parameters to update. Option A is incorrect as computational cost depends on the specific operation, not parameter presence. Option C is false as non-parametric layers can be used anywhere in the network. Option D is incorrect because non-parametric layers still need gradients for backpropagation through them.

---