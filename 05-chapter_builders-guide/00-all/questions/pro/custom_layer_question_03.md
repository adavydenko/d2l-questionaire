# Custom Layer - Question 3

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 3: Foundational (Easy)

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Identify the purpose and structure of the forward method in custom layers  
**Estimated Time:** 3 minutes  
**Related Concepts:** Forward propagation, method overriding, tensor operations

### Question Text:
In PyTorch custom layers, the forward() method is responsible for:

**Answer Options:**
A) Initializing the layer's parameters and setting up the computational graph  
B) Defining the forward propagation logic that transforms input tensors to output tensors  
C) Computing gradients and updating parameters during backpropagation  
D) Registering the layer with the PyTorch framework and handling device placement

**Correct Answer:** B

**Detailed Explanation:**
The forward() method in PyTorch custom layers defines the forward propagation logic—how input tensors are transformed into output tensors. This method is automatically called when you use the layer (e.g., layer(input)). It should contain all the mathematical operations that define what the layer does during the forward pass.

Option A is incorrect because parameter initialization typically occurs in the __init__() method, not forward(). Option C is wrong because gradient computation and parameter updates are handled automatically by PyTorch's autograd system and optimizers, not in the forward() method. Option D is incorrect because layer registration happens through nn.Module inheritance and parameter registration in __init__(), while device placement is handled by methods like .to() or .cuda().

The forward() method should be deterministic, depend only on the input tensors and layer parameters, and define the layer's mathematical behavior clearly.

---