# Question 7: Application (Medium)

## Question Type: Practical Problem-Solving
**Difficulty Level:** Medium  
**Learning Objective:** Apply GPU memory management and model deployment concepts

## Question Text:
You have a neural network model that was trained on CPU and now you want to deploy it on GPU for faster inference. The model is defined as:

```python
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)
```

**Scenario**: You have a batch of input data `input_tensor` that is currently on CPU. You want to perform inference on GPU.

**Tasks:**
1. Write the code to move the model to GPU
2. Write the code to move the input tensor to the same GPU
3. Explain what happens if you forget step 1 or step 2
4. How would you verify that both model and data are on the same device?

## Correct Answer:

**1. Move model to GPU:**
```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
# Alternative: model.cuda() if you're certain GPU is available
```

**2. Move input tensor to GPU:**
```python
input_tensor = input_tensor.to(device)
# Alternative: input_tensor.cuda() for direct GPU placement
```

**3. Consequences of forgetting steps:**
- **Forget step 1 (model not moved)**: Model parameters remain on CPU while input is on GPU → **RuntimeError** during forward pass due to device mismatch
- **Forget step 2 (input not moved)**: Input remains on CPU while model is on GPU → **RuntimeError** when input is fed to model

**4. Device verification:**
```python
# Check model device (check first parameter)
print(f"Model device: {next(model.parameters()).device}")

# Check input tensor device
print(f"Input device: {input_tensor.device}")

# Verify they match
assert next(model.parameters()).device == input_tensor.device
```

## Detailed Explanation:

**Model Movement**: When you call `model.to(device)`, all model parameters (weights and biases) are moved to the specified device. This is essential because the forward pass involves operations between input data and these parameters.

**Data Movement**: Input tensors must be on the same device as the model parameters. The `.to(device)` method is preferred over `.cuda()` because it's more flexible and handles the CPU fallback case.

**Device Mismatch Errors**: PyTorch strictly enforces that all tensors in an operation must be on the same device. This prevents silent performance degradation from automatic data transfers.

**Best Practices**:
- Always use `torch.cuda.is_available()` checks for robustness
- Move model once at the beginning, move data as needed
- Use the same device variable for consistency

**Complete inference example:**
```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
model.eval()

with torch.no_grad():
    input_tensor = input_tensor.to(device)
    output = model(input_tensor)
```

## Estimated Time to Answer: 12-15 minutes

## Related Concepts/Topics:
- Model deployment
- Device management
- Neural network inference
- Error handling
- GPU memory management
- PyTorch model methods
