# Model Construction - Question 3

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** Fill in the blank  
**Difficulty Level:** Easy (Foundational)  
**Learning Objective:** Understand basic Sequential module construction  
**Estimated Time:** 5 minutes  
**Related Concepts:** nn.Sequential, layer composition, forward propagation

**Question Text:**  
Complete the following PyTorch code to create a simple feedforward neural network using nn.Sequential that takes 784 input features, has a hidden layer with 128 neurons and ReLU activation, and outputs 10 classes:

```python
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, ____),
    nn.____(),
    nn.Linear(____, 10)
)
```

**Correct Answer:**  
```python
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)
```

**Detailed Explanation:**  
The Sequential container allows you to stack layers in a linear fashion where the output of each layer becomes the input to the next layer. In this example: the first nn.Linear(784, 128) transforms the 784-dimensional input to 128 dimensions; nn.ReLU() applies the ReLU activation function element-wise to introduce non-linearity; and the final nn.Linear(128, 10) maps the 128-dimensional hidden representation to 10 output classes. The Sequential module automatically handles the forward propagation by calling each module in order, making it ideal for simple feedforward architectures where data flows linearly from input to output.

---