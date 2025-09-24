# Question 3: Foundational (Easy)

## Question Type
**Fill-in-the-Blank**

## Difficulty Level
**Easy**

## Learning Objective
Students will identify the correct PyTorch components for implementing linear regression using high-level APIs.

## Estimated Time
**3-4 minutes**

## Question Text
Complete the following PyTorch implementation of linear regression by filling in the blanks with the appropriate high-level API components:

```python
import torch
from torch import nn

class LinearRegression(nn.Module):
    def __init__(self, lr):
        super().__init__()
        # Define the linear layer
        self.net = _____________(1)
        
    def forward(self, X):
        return self.net(X)
        
    def loss(self, y_hat, y):
        # Define the loss function
        fn = _______________()
        return fn(y_hat, y)
        
    def configure_optimizer(self, lr):
        # Define the optimizer
        return ________________(self.parameters(), lr)
```

**Blank 1:** _____________  
**Blank 2:** _____________  
**Blank 3:** _____________

## Correct Answer
**Blank 1:** `nn.LazyLinear`  
**Blank 2:** `nn.MSELoss`  
**Blank 3:** `torch.optim.SGD`

## Detailed Explanation

**Blank 1: `nn.LazyLinear`**
- This creates a linear (fully connected) layer that automatically infers input dimension
- The parameter `1` specifies the output dimension for single-value regression
- Alternative correct answer: `nn.Linear` (though it would require specifying input dimension)

**Blank 2: `nn.MSELoss`**
- Mean Squared Error loss function, standard for regression problems
- Computes the average of squared differences between predicted and actual values
- Built-in PyTorch implementation handles the averaging automatically

**Blank 3: `torch.optim.SGD`**
- Stochastic Gradient Descent optimizer
- Takes model parameters (`self.parameters()`) and learning rate as arguments
- Will update model weights during backpropagation

**Complete correct implementation:**
```python
class LinearRegression(nn.Module):
    def __init__(self, lr):
        super().__init__()
        self.net = nn.LazyLinear(1)  # Linear layer
        
    def forward(self, X):
        return self.net(X)
        
    def loss(self, y_hat, y):
        fn = nn.MSELoss()  # Mean Squared Error
        return fn(y_hat, y)
        
    def configure_optimizer(self, lr):
        return torch.optim.SGD(self.parameters(), lr)  # SGD optimizer
```

## Related Concepts
- PyTorch nn.Module inheritance
- Loss functions for regression
- Gradient-based optimization
- Model parameter management

## Reference to Material
Section 3.5.1-3.5.3 showing the complete PyTorch implementation using these exact components.
