# Parameters - Question 5

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 5: Parameter Freezing and Fine-tuning

**Question Type**: Application Problem  
**Difficulty Level**: Application (Medium)  
**Learning Objective**: Manage parameter freezing for transfer learning scenarios  
**Estimated Time**: 10 minutes  

**Question Text**:
You're fine-tuning a pre-trained ResNet model for a new classification task. You want to freeze all parameters except the final classification layer. Write code to accomplish this and explain how to verify that only the desired parameters will be updated during training.

**Correct Answer**:
```python
import torch
import torch.nn as nn
from torchvision import models

# Load pre-trained ResNet
model = models.resnet18(pretrained=True)

# Freeze all parameters
for param in model.parameters():
    param.requires_grad = False

# Replace final layer and unfreeze it
num_classes = 10  # New task has 10 classes
model.fc = nn.Linear(model.fc.in_features, num_classes)
# Note: newly created layers have requires_grad=True by default

# Verification code
print("Trainable parameters:")
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"{name}: {param.shape}")

# Alternative: Count trainable parameters
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"Trainable: {trainable_params:,} / Total: {total_params:,}")

# Setup optimizer to only update trainable parameters
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)
```

**Detailed Explanation**:
Parameter freezing is controlled by the `requires_grad` attribute. When set to `False`, the parameter won't accumulate gradients during backpropagation, effectively freezing it. The verification process is crucial to ensure that only the intended parameters (final layer) will be updated during training. Using `filter(lambda p: p.requires_grad, model.parameters())` in the optimizer ensures that only trainable parameters are registered for updates.

**Related Concepts**: Transfer learning, parameter freezing, fine-tuning, requires_grad attribute, optimizer configuration

---