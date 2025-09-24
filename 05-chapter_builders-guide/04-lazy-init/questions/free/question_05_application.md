# Question 5: Application - Debugging Scenario

## Question Details
- **Question Number:** 5
- **Question Type:** Scenario-based Problem Solving
- **Difficulty Level:** Medium
- **Learning Objective:** Diagnose and solve common issues related to lazy initialization
- **Estimated Time:** 6-8 minutes
- **Related Concepts:** Error handling, parameter access, initialization timing

## Question

A student is working on a PyTorch project and encounters the following error scenario:

```python
import torch
from torch import nn

# Student's code
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.LazyLinear(256),
            nn.ReLU(),
            nn.LazyLinear(128),
            nn.ReLU(), 
            nn.LazyLinear(10)
        )
    
    def forward(self, x):
        return self.net(x)

# Student tries to access weights immediately after creation
model = MyModel()
print(f"First layer weight shape: {model.net[0].weight.shape}")  # ERROR!

# Student also tries to save the model immediately
torch.save(model.state_dict(), 'model.pth')  # POTENTIAL ISSUE!
```

**Part A (3 points):** Identify and explain the two problems in the student's code.

**Part B (2 points):** Provide corrected code that properly handles lazy initialization.

**Part C (2 points):** Suggest a best practice for model initialization that would prevent similar issues in the future.

## Expected Answer

### Part A: Problem Identification

**Problem 1: Premature Parameter Access**
- The student tries to access `model.net[0].weight.shape` before any forward pass
- With lazy initialization, parameters don't have concrete shapes until data flows through the network
- This will raise a runtime error because the weight tensor hasn't been materialized yet

**Problem 2: Saving Uninitialized Model**
- Attempting to save the model state before initialization may save placeholder objects rather than actual parameters
- This could lead to issues when loading the model later, as the saved state might not contain properly shaped parameters

### Part B: Corrected Code

```python
import torch
from torch import nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.LazyLinear(256),
            nn.ReLU(),
            nn.LazyLinear(128),
            nn.ReLU(), 
            nn.LazyLinear(10)
        )
        self._initialized = False
    
    def forward(self, x):
        output = self.net(x)
        self._initialized = True
        return output
    
    def initialize_with_input(self, sample_input):
        """Explicitly initialize the model with a sample input"""
        with torch.no_grad():
            _ = self.forward(sample_input)
        return self

# Corrected usage
model = MyModel()

# Option 1: Initialize with dummy data
sample_input = torch.randn(1, 20)  # batch_size=1, input_dim=20
model.initialize_with_input(sample_input)
print(f"First layer weight shape: {model.net[0].weight.shape}")  # Now works!

# Option 2: Initialize during first real forward pass
# X = load_real_data()  # Get actual training data
# output = model(X)  # This triggers initialization
# print(f"First layer weight shape: {model.net[0].weight.shape}")

# Safe to save after initialization
torch.save(model.state_dict(), 'model.pth')
```

### Part C: Best Practice Recommendation

**Recommended Practice: Explicit Initialization Method**

Create a helper method that explicitly initializes the model with dummy data:

```python
@torch.no_grad()
def init_lazy_model(model, input_shape):
    """Initialize a lazy model with dummy input of specified shape"""
    dummy_input = torch.randn(*input_shape)
    model(dummy_input)
    return model

# Usage
model = MyModel()
model = init_lazy_model(model, (1, 20))  # batch_size=1, input_dim=20
# Now safe to access parameters, save model, etc.
```

**Benefits:**
1. **Predictable Initialization:** Control exactly when initialization occurs
2. **Early Error Detection:** Catch dimension mismatches before training
3. **Safe Parameter Access:** Enables inspection and debugging after initialization
4. **Reliable Model Saving:** Ensures all parameters are properly materialized

## Scoring Rubric
- **Part A (3 points):** Correctly identifies both timing issues (1.5 points each)
- **Part B (2 points):** Provides working solution with proper initialization
- **Part C (2 points):** Suggests practical best practice with clear rationale
