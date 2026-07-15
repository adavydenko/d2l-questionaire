# Question 6 - Application (Medium)

## **Question Type:** Practical Implementation
## **Difficulty Level:** Medium
## **Learning Objective:** Test understanding of parameter sharing implementation and its implications
## **Estimated Time:** 10 minutes

---

## **Question:**
You need to implement a neural network architecture where two hidden layers share the same parameters (weights and biases), while a third hidden layer has independent parameters.

**Requirements:**
- Input dimension: 100
- Projection layer: maps 100 → 50 (ReLU activation; independent parameters)
- First shared hidden layer: 50 → 50 (ReLU activation)
- Independent hidden layer: 50 → 50 (ReLU activation; independent parameters)
- Second shared hidden layer: 50 → 50 (ReLU activation, **shares parameters with the first shared layer**)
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

class SharedParameterNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Projection layer: maps input 100 → 50 (independent)
        self.layer_1 = nn.Linear(100, 50)

        # Shared layer: 50 → 50, reused at two positions in the network
        self.shared_layer = nn.Linear(50, 50)

        # Independent hidden layer: 50 → 50
        self.layer_2 = nn.Linear(50, 50)

        # Output layer
        self.output_layer = nn.Linear(50, 10)

        self.relu = nn.ReLU()

    def forward(self, x):
        # Projection (independent)
        h1 = self.relu(self.layer_1(x))

        # First application of shared layer
        h2 = self.relu(self.shared_layer(h1))

        # Independent hidden layer
        h3 = self.relu(self.layer_2(h2))

        # Second application of shared layer (parameters tied with first use)
        h4 = self.relu(self.shared_layer(h3))

        # Output
        output = self.output_layer(h4)
        return output

# Create and verify the model
model = SharedParameterNet()

# Verification that parameters are tied
print("Verifying parameter sharing:")
print(f"Shared layer weight id: {id(model.shared_layer.weight)}")
print("Same object when accessed twice:",
      model.shared_layer.weight is model.shared_layer.weight)

# Count total parameters (shared layer counted once)
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params}")

# Break down by layer
for name, param in model.named_parameters():
    print(f"{name}: {param.numel()} parameters")
```

## **Parameter Count Calculation:**
- `layer_1` (100 → 50): 100 × 50 + 50 = 5,050 parameters
- `shared_layer` (50 → 50): 50 × 50 + 50 = 2,550 parameters (used twice but counted once)
- `layer_2` (50 → 50): 50 × 50 + 50 = 2,550 parameters
- `output_layer` (50 → 10): 50 × 10 + 10 = 510 parameters
- **Total: 10,660 parameters**

## **Gradient Behavior During Backpropagation:**

When backpropagation occurs:
1. The shared layer receives gradients from both its first use (between `layer_1` and `layer_2`) and its second use (between `layer_2` and `output_layer`)
2. These gradients are **accumulated (added together)** in the `.grad` attribute
3. This means the shared layer learns from both positions in the network simultaneously
4. The gradient update will be based on the sum of gradients from both paths

**Mathematical representation:**
```
shared_layer.weight.grad = grad_from_first_use + grad_from_second_use
```

---

## **Related Concepts:**
- Parameter sharing in neural networks
- Memory-efficient architectures
- Gradient accumulation
- Parameter counting in shared networks