# Question 10: MLP Implementation Debugging

## Question Details
- **Question Number:** 10
- **Type:** Coding Exercise - Debug and Fix
- **Difficulty Level:** Medium to Hard
- **Learning Objective:** Apply practical understanding of MLP implementation to identify and fix common coding errors
- **Estimated Time:** 15 minutes
- **Related Concepts:** PyTorch implementation, forward pass, parameter initialization, tensor operations, debugging skills

## Question Text

**Scenario:** A student has attempted to implement the Fashion-MNIST MLP from scratch using PyTorch, following the chapter guidelines. However, their code contains several bugs that prevent it from working correctly. 

**Your Task:** 
1. **Identify** the 4 bugs in the code below
2. **Fix** the bugs and provide the corrected code
3. **Explain** why each bug would cause problems and how your fix addresses it

**Buggy Code:**
```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Buggy MLP implementation
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.W1 = torch.randn(input_size, hidden_size) * 0.1
        self.b1 = torch.randn(hidden_size) * 0.1
        self.W2 = torch.randn(hidden_size, output_size) * 0.1
        self.b2 = torch.randn(output_size) * 0.1
    
    def forward(self, x):
        h1 = torch.matmul(x, self.W1) + self.b1
        output = torch.matmul(h1, self.W2) + self.b2
        return output

# Training setup
def train_model():
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.FashionMNIST(root='./data', train=True, 
                                         download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    
    model = MLP(28*28, 256, 10)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    
    # Training loop
    for epoch in range(2):
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            if batch_idx % 100 == 0:
                print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item()}')

if __name__ == "__main__":
    train_model()
```

**Additional Requirements:**
- Your fixed code should follow the chapter's specifications (784→256→10, ReLU activation, proper initialization)
- Include comments explaining each fix
- Ensure the code can run without errors

## Answer Key

### Identified Bugs and Fixes:

**Bug 1: Incorrect Parameter Initialization**
```python
# BUGGY - Parameters not registered with PyTorch's autograd system
self.W1 = torch.randn(input_size, hidden_size) * 0.1
self.b1 = torch.randn(hidden_size) * 0.1

# FIXED - Use nn.Parameter for gradient tracking
self.W1 = nn.Parameter(torch.randn(input_size, hidden_size) * 0.01)
self.b1 = nn.Parameter(torch.zeros(hidden_size))
```
**Problem:** Tensors not wrapped in `nn.Parameter`, so gradients won't be computed
**Impact:** No learning would occur; parameters remain unchanged

**Bug 2: Missing Data Preprocessing**
```python
# BUGGY - Input tensor has wrong shape for matrix multiplication
h1 = torch.matmul(x, self.W1) + self.b1

# FIXED - Reshape input from (batch, 28, 28) to (batch, 784)
x = x.view(x.size(0), -1)  # Flatten the input
h1 = torch.matmul(x, self.W1) + self.b1
```
**Problem:** Fashion-MNIST data has shape (batch_size, 28, 28), but linear layer expects (batch_size, 784)
**Impact:** Matrix dimension mismatch error

**Bug 3: Missing Activation Function**
```python
# BUGGY - No nonlinearity between layers
output = torch.matmul(h1, self.W2) + self.b2

# FIXED - Add ReLU activation after first layer
h1_activated = torch.relu(h1)  # Apply ReLU activation
output = torch.matmul(h1_activated, self.W2) + self.b2
```
**Problem:** Without activation, the network is equivalent to a single linear layer
**Impact:** Severely limited representational capacity

**Bug 4: Incorrect Initialization Values (wrong std for weights; random instead of zero biases)**
```python
# BUGGY - Weight std is 0.1 instead of the chapter-specified 0.01;
#         biases are random (randn * 0.1) instead of zeros
self.W1 = torch.randn(input_size, hidden_size) * 0.1   # std should be 0.01
self.b1 = torch.randn(hidden_size) * 0.1               # should be zeros
self.W2 = torch.randn(hidden_size, output_size) * 0.1  # std should be 0.01
self.b2 = torch.randn(output_size) * 0.1               # should be zeros

# FIXED - Weight std=0.01 and zero-initialized biases as per chapter specifications
self.W1 = nn.Parameter(torch.randn(input_size, hidden_size) * 0.01)
self.b1 = nn.Parameter(torch.zeros(hidden_size))
self.W2 = nn.Parameter(torch.randn(hidden_size, output_size) * 0.01)
self.b2 = nn.Parameter(torch.zeros(output_size))
```
**Problem:** The chapter specifies `sigma=0.01` for weight initialization and `zeros` for biases. Using `std=0.1` can cause unstable training (activations blow up), and random biases introduce unnecessary asymmetry at initialization.
**Impact:** Slower or unstable convergence; results will not match the chapter's expected accuracy baseline.

Note: Bug 1 (missing `nn.Parameter`) and Bug 4 (wrong initialization values) both appear in the `__init__` block. They are distinct issues: Bug 1 prevents gradients from being tracked at all; Bug 4 concerns the numerical values used even when parameters are correctly registered.

### Complete Corrected Code:

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        # FIX 1 & 4: Proper parameter initialization with nn.Parameter
        # Weights: normal distribution with std=0.01, Biases: zeros
        self.W1 = nn.Parameter(torch.randn(input_size, hidden_size) * 0.01)
        self.b1 = nn.Parameter(torch.zeros(hidden_size))
        self.W2 = nn.Parameter(torch.randn(hidden_size, output_size) * 0.01)
        self.b2 = nn.Parameter(torch.zeros(output_size))
    
    def forward(self, x):
        # FIX 2: Reshape input from (batch, 28, 28) to (batch, 784)
        x = x.view(x.size(0), -1)  # Flatten the input
        
        # First layer transformation
        h1 = torch.matmul(x, self.W1) + self.b1
        
        # FIX 3: Add ReLU activation function
        h1_activated = torch.relu(h1)
        
        # Output layer transformation
        output = torch.matmul(h1_activated, self.W2) + self.b2
        return output

def train_model():
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.FashionMNIST(root='./data', train=True, 
                                         download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    
    # Model, loss, and optimizer setup
    model = MLP(28*28, 256, 10)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    
    # Training loop
    for epoch in range(2):
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            if batch_idx % 100 == 0:
                print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item()}')

if __name__ == "__main__":
    train_model()
```

## Detailed Explanation

### Key Learning Points:

**1. Parameter Registration (`nn.Parameter`):**
- PyTorch requires parameters to be wrapped in `nn.Parameter` for automatic differentiation
- Without this, `model.parameters()` returns empty, and optimizer has nothing to update
- This is fundamental to PyTorch's computational graph system

**2. Data Shape Management:**
- Fashion-MNIST images come as (28, 28) tensors but linear layers expect flattened input
- `view(x.size(0), -1)` reshapes (batch, 28, 28) → (batch, 784)
- Shape mismatches are common source of runtime errors in deep learning

**3. Activation Functions:**
- ReLU activation is crucial for nonlinearity between layers
- Without activation, multiple linear layers collapse to single linear transformation
- This fundamentally limits the model's representational capacity

**4. Initialization Best Practices:**
- Weights: Small random values (std=0.01) to break symmetry
- Biases: Zeros are standard and sufficient
- Following chapter specifications ensures reproducible results

**5. Debugging Skills:**
- Understanding error messages (shape mismatches, missing gradients)
- Systematic checking of each component (initialization, forward pass, optimization)
- Importance of following established patterns and specifications

### Common Variations Students Might Implement:

**Alternative Fix Using `nn.Linear`:**
```python
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        
        # Custom initialization to match chapter specs
        nn.init.normal_(self.fc1.weight, mean=0, std=0.01)
        nn.init.normal_(self.fc2.weight, mean=0, std=0.01)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
    
    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x
```

This demonstrates understanding of both low-level and high-level PyTorch approaches while maintaining chapter specifications.
