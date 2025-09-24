# Read Write - Question 4

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

**Question Type:** Code Analysis  
**Difficulty Level:** Medium  
**Learning Objective:** Apply proper model saving and loading practices  
**Estimated Time:** 5 minutes  

**Question Text:**
Analyze the following code and identify what's wrong with this model saving/loading approach:

```python
import torch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 1)
    
    def forward(self, x):
        return self.linear(x)

# Training code (simplified)
model = MyModel()
# ... training happens here ...

# Saving
torch.save(model, 'my_model.pt')

# Loading in a different script
loaded_model = torch.load('my_model.pt')
```

**Correct Answer:** 
The main issues are:
1. The model class `MyModel` must be available when loading
2. No device handling for GPU/CPU compatibility
3. Missing error handling
4. Not using the recommended state_dict approach

**Detailed Explanation:**
This code has several problems:

1. **Class Dependency**: When loading the model, the `MyModel` class definition must be available in the namespace, or the loading will fail.

2. **Device Compatibility**: If the model was saved on GPU but loaded on a CPU-only machine (or vice versa), it will cause errors.

3. **Best Practice Violation**: It's generally better to save only the state dictionary and reconstruct the model architecture separately.

**Better Approach:**
```python
# Saving
torch.save(model.state_dict(), 'my_model.pt')

# Loading
model = MyModel()  # Reconstruct architecture
model.load_state_dict(torch.load('my_model.pt', map_location='cpu'))
```

**Related Concepts:** state dictionary, device mapping, model reconstruction, best practices

---

#