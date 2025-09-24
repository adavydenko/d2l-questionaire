# Coding Question 1: Forward Propagation Implementation (Basic)

**Difficulty Level:** Basic  
**Learning Objective:** Students will be able to implement a correct forward pass through a simple neural network by debugging common implementation errors and applying fundamental linear algebra operations using PyTorch tensors  
**Format:** Fix Deliberate Mistakes  
**Estimated Time:** 8-10 minutes

## Question

The following code attempts to implement forward propagation for a 2-layer neural network, but contains several deliberate mistakes. Your task is to identify and fix all errors to make the network function correctly.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNetwork, self).__init__()
        # Error 1: Incorrect weight initialization dimensions
        self.fc1 = nn.Linear(hidden_size, input_size)  
        self.fc2 = nn.Linear(output_size, hidden_size)
        
    def forward(self, x):
        # Error 2: Missing activation function after first layer
        h1 = self.fc1(x)
        
        # Error 3: Wrong tensor operation order
        output = self.fc2(h1) + x
        
        # Error 4: Incorrect output activation for classification
        return F.softmax(output)

# Test the network
model = SimpleNetwork(784, 128, 10)
# Error 5: Incorrect input tensor shape
test_input = torch.randn(784, 32)  
output = model(test_input)
print(f"Output shape: {output.shape}")
```

**Fix all errors in the code above and explain what each error was and why your correction is necessary.**

## Answer

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNetwork, self).__init__()
        # Fix 1: Correct weight dimensions (input_size -> hidden_size)
        self.fc1 = nn.Linear(input_size, hidden_size)  
        self.fc2 = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        # Fix 2: Add ReLU activation after first layer
        h1 = F.relu(self.fc1(x))
        
        # Fix 3: Remove incorrect addition with input (dimension mismatch)
        output = self.fc2(h1)
        
        # Fix 4: Add dim parameter for softmax and return raw logits for training
        return output  # Return logits; apply softmax during inference only

# Test the network
model = SimpleNetwork(784, 128, 10)
# Fix 5: Correct batch dimension (batch_size, input_size)
test_input = torch.randn(32, 784)  
output = model(test_input)
print(f"Output shape: {output.shape}")  # Should be [32, 10]
```

## Explanation

**Error 1 - Weight Dimension Mismatch:**
- **Problem:** `nn.Linear(hidden_size, input_size)` creates weights with wrong dimensions
- **Fix:** `nn.Linear(input_size, hidden_size)` correctly maps from input to hidden layer
- **Concept:** Linear layers transform from input_features to output_features

**Error 2 - Missing Activation Function:**
- **Problem:** No non-linearity between layers makes the network equivalent to a single linear transformation
- **Fix:** Added `F.relu()` to introduce non-linearity and enable learning complex patterns
- **Concept:** Activation functions are essential for neural networks to approximate non-linear functions

**Error 3 - Tensor Dimension Mismatch:**
- **Problem:** Adding `x` (shape [32, 784]) to `self.fc2(h1)` (shape [32, 10]) causes dimension error
- **Fix:** Removed the invalid addition operation
- **Concept:** Tensor operations require compatible dimensions

**Error 4 - Premature Softmax Application:**
- **Problem:** Applying softmax in forward pass can cause numerical instability during training
- **Fix:** Return raw logits; apply softmax only during inference
- **Concept:** Use raw logits with CrossEntropyLoss for stable training

**Error 5 - Incorrect Batch Dimension:**
- **Problem:** Input shape [784, 32] treats features as batch dimension
- **Fix:** Correct shape [32, 784] where 32 is batch size, 784 is input features
- **Concept:** PyTorch expects batch-first format: [batch_size, features]

## Related Concepts

- PyTorch tensor operations and broadcasting
- Neural network layer dimensions and weight matrices
- Activation functions and non-linearity
- Batch processing in neural networks
- Numerical stability in deep learning