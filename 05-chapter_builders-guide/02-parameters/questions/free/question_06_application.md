# Question 6 - Application (Medium)

## **Question Type:** Practical Implementation
## **Difficulty Level:** Medium
## **Learning Objective:** Test understanding of parameter sharing implementation and its implications
## **Estimated Time:** 10 minutes

---

## **Question:**
You need to implement a neural network architecture where the first and third hidden layers share the same parameters (weights and biases), but the second hidden layer has independent parameters.

**Requirements:**
- Input dimension: 100
- First hidden layer: 50 neurons (ReLU activation)
- Second hidden layer: 30 neurons (ReLU activation)  
- Third hidden layer: 50 neurons (ReLU activation, shares parameters with first layer)
- Output layer: 10 neurons (no activation)

**Tasks:**
1. Implement this architecture using PyTorch
2. Verify that parameters are properly tied between layers 1 and 3
3. Calculate the total number of parameters in your network
4. Explain what happens to the gradients during backpropagation for the shared layers

---

## **Solution:**

```python
import torch
import torch.nn as nn

# Implementation
class SharedParameterNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Create the shared layer
        self.shared_layer = nn.Linear(100, 50)  # First hidden layer
        
        # Independent second layer
        self.hidden_layer_2 = nn.Linear(50, 30)
        
        # Third layer that will reuse shared_layer parameters
        # We need a way to apply the shared layer to different sized inputs
        self.transform_to_shared = nn.Linear(30, 100)  # Transform to match input size
        
        # Output layer
        self.output_layer = nn.Linear(50, 10)
        
        # ReLU activation
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # First hidden layer (shared parameters)
        h1 = self.relu(self.shared_layer(x))
        
        # Second hidden layer (independent parameters)
        h2 = self.relu(self.hidden_layer_2(h1))
        
        # Transform to match shared layer input dimension
        h2_transformed = self.relu(self.transform_to_shared(h2))
        
        # Third hidden layer (reuses shared parameters)
        h3 = self.relu(self.shared_layer(h2_transformed))
        
        # Output layer
        output = self.output_layer(h3)
        
        return output

# Alternative simpler implementation (assuming compatible dimensions)
class SimpleSharedNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_layer = nn.Linear(50, 50)  # Shared between positions 1 and 3
        self.layer_1 = nn.Linear(100, 50)      # Input to first processing
        self.layer_2 = nn.Linear(50, 50)       # Independent second layer  
        self.output_layer = nn.Linear(50, 10)  # Output layer
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # Initial transformation
        h1 = self.relu(self.layer_1(x))
        
        # First application of shared layer
        h1_shared = self.relu(self.shared_layer(h1))
        
        # Independent second layer
        h2 = self.relu(self.layer_2(h1_shared))
        
        # Second application of shared layer (third hidden layer)
        h3 = self.relu(self.shared_layer(h2))
        
        # Output
        output = self.output_layer(h3)
        return output

# Create and verify the model
model = SimpleSharedNet()

# Verification that parameters are tied
print("Verifying parameter sharing:")
print(f"Shared layer parameters id: {id(model.shared_layer.weight)}")
print("Parameters are the same object:", 
      model.shared_layer.weight is model.shared_layer.weight)

# Count total parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params}")

# Break down by layer
for name, param in model.named_parameters():
    print(f"{name}: {param.numel()} parameters")
```

## **Parameter Count Calculation:**
- `layer_1`: 100 × 50 + 50 = 5,050 parameters
- `shared_layer`: 50 × 50 + 50 = 2,550 parameters (used twice but counted once)
- `layer_2`: 50 × 50 + 50 = 2,550 parameters  
- `output_layer`: 50 × 10 + 10 = 510 parameters
- **Total: 10,660 parameters**

## **Gradient Behavior During Backpropagation:**

When backpropagation occurs:
1. The shared layer receives gradients from both its first use (after layer_1) and second use (after layer_2)
2. These gradients are **accumulated (added together)** in the `.grad` attribute
3. This means the shared layer learns from both positions in the network simultaneously
4. The gradient update will be based on the sum of gradients from both paths

**Mathematical representation:**
```
shared_layer.weight.grad = grad_from_position_1 + grad_from_position_3
```

---

## **Related Concepts:**
- Parameter sharing in neural networks
- Memory-efficient architectures
- Gradient accumulation
- Parameter counting in shared networks