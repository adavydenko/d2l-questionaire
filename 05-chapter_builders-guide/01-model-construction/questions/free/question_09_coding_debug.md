# Question 9: Coding Question (Debugging)

## Question Details
- **Question Number**: 9
- **Type**: Debug and Fix Code
- **Difficulty Level**: Medium
- **Learning Objective**: Test ability to identify and fix common errors in custom module implementation
- **Estimated Time**: 8 minutes

## Question

The following PyTorch code attempts to create a custom module for a simple autoencoder, but contains several bugs that prevent it from working correctly. **Identify all the errors and provide the corrected version**.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class BuggyAutoencoder(nn.Module):
    def __init__(self, input_size, encoding_size):
        # Missing super().__init__() call
        self.encoder_layers = [
            nn.Linear(input_size, 128),
            nn.Linear(128, encoding_size)
        ]
        self.decoder_layers = [
            nn.Linear(encoding_size, 128),
            nn.Linear(128, input_size)
        ]
        
    def encode(self, x):
        for layer in self.encoder_layers:
            x = F.relu(layer(x))
        return x
    
    def decode(self, x):
        for i, layer in enumerate(self.decoder_layers):
            x = layer(x)
            if i < len(self.decoder_layers) - 1:
                x = F.relu(x)
        return torch.sigmoid(x)
    
    def forward(self, x):
        encoded = self.encode(x)
        decoded = self.decode(encoded)
        return decoded

# Test the autoencoder
input_data = torch.randn(32, 784)  # Batch of 32 images, 784 features
model = BuggyAutoencoder(784, 64)

# This should work but will fail
output = model(input_data)
print(f"Output shape: {output.shape}")

# Check if parameters are registered
print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")
```

**What errors will occur when running this code? Fix all issues and explain each correction.**

## Answer

### Identified Errors:

#### **Error 1: Missing `super().__init__()` call**
```python
# ❌ Missing
def __init__(self, input_size, encoding_size):
    # super().__init__() is missing!
```
**Consequence**: Module initialization is incomplete, framework setup doesn't occur.

#### **Error 2: Improper parameter registration**
```python
# ❌ Wrong - using regular Python lists
self.encoder_layers = [
    nn.Linear(input_size, 128),
    nn.Linear(128, encoding_size)
]
```
**Consequence**: 
- Layers are not registered as module parameters
- `model.parameters()` returns empty iterator (0 parameters)
- No gradient computation
- GPU movement will fail

### Corrected Implementation:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class FixedAutoencoder(nn.Module):
    def __init__(self, input_size, encoding_size):
        super().__init__()  # ✅ Fix 1: Call parent constructor
        
        # ✅ Fix 2: Use nn.ModuleList for proper parameter registration
        self.encoder_layers = nn.ModuleList([
            nn.Linear(input_size, 128),
            nn.Linear(128, encoding_size)
        ])
        
        self.decoder_layers = nn.ModuleList([
            nn.Linear(encoding_size, 128),
            nn.Linear(128, input_size)
        ])
        
    def encode(self, x):
        for layer in self.encoder_layers:
            x = F.relu(layer(x))
        return x
    
    def decode(self, x):
        for i, layer in enumerate(self.decoder_layers):
            x = layer(x)
            if i < len(self.decoder_layers) - 1:
                x = F.relu(x)
        return torch.sigmoid(x)
    
    def forward(self, x):
        encoded = self.encode(x)
        decoded = self.decode(encoded)
        return decoded

# Test the corrected autoencoder
input_data = torch.randn(32, 784)  # Batch of 32 images, 784 features
model = FixedAutoencoder(784, 64)

# This will now work correctly
output = model(input_data)
print(f"Output shape: {output.shape}")  # Should print: torch.Size([32, 784])

# Check if parameters are registered (should be > 0 now)
num_params = sum(p.numel() for p in model.parameters())
print(f"Number of parameters: {num_params}")  # Should print actual parameter count

# Verify parameter details
for name, param in model.named_parameters():
    print(f"{name}: {param.shape}")
```

### Alternative Elegant Implementation:

```python
class ElegantAutoencoder(nn.Module):
    def __init__(self, input_size, encoding_size):
        super().__init__()
        
        # ✅ Alternative: Using nn.Sequential for cleaner code
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, encoding_size),
            nn.ReLU()
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(encoding_size, 128),
            nn.ReLU(),
            nn.Linear(128, input_size),
            nn.Sigmoid()
        )
        
    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, x):
        return self.decoder(x)
    
    def forward(self, x):
        encoded = self.encode(x)
        decoded = self.decode(encoded)
        return decoded
```

### What Would Happen Without Fixes:

#### **Runtime Error Analysis**:
1. **First Error**: `AttributeError` when calling `model(input_data)`
   - The framework can't find registered parameters
   - Forward pass fails because layers aren't properly initialized

2. **Parameter Count**: Returns 0 instead of expected ~160k parameters
   - `model.parameters()` returns empty iterator
   - Optimizer would have nothing to optimize

3. **GPU Transfer**: `model.cuda()` would succeed but layers remain on CPU
   - Device mismatch errors during forward pass

#### **Expected Parameter Count Calculation**:
```python
# Encoder layers:
# Layer 1: (784 + 1) * 128 = 100,480 parameters (weights + bias)
# Layer 2: (128 + 1) * 64 = 8,256 parameters

# Decoder layers:
# Layer 3: (64 + 1) * 128 = 8,320 parameters  
# Layer 4: (128 + 1) * 784 = 101,136 parameters

# Total: 100,480 + 8,256 + 8,320 + 101,136 = 218,192 parameters
```

### Key Learning Points:

#### **Module Initialization Checklist**:
1. ✅ Always call `super().__init__()` first
2. ✅ Use `nn.ModuleList` or `nn.Sequential` for layer collections
3. ✅ Never store layers in regular Python lists/dicts
4. ✅ Use `nn.Parameter()` for custom weight tensors
5. ✅ Test parameter registration with `model.parameters()`

#### **Debugging Techniques**:
```python
# Check parameter registration
print(list(model.named_parameters()))

# Verify forward pass shapes
print(f"Input: {input_data.shape}")
encoded = model.encode(input_data)
print(f"Encoded: {encoded.shape}")
output = model.decode(encoded)
print(f"Output: {output.shape}")

# Test gradient flow
output.sum().backward()
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name} gradient norm: {param.grad.norm().item()}")
```

## Related Concepts
- Module parameter registration mechanisms
- PyTorch module initialization patterns
- Debugging neural network implementations
- Parameter counting and verification
- Autoencoder architecture design

## Real-world Application
These debugging skills are essential for:
- **Development**: Catching common mistakes early in development
- **Code Reviews**: Identifying parameter registration issues in team code
- **Migration**: Converting research code to production-ready implementations
- **Troubleshooting**: Diagnosing training failures and parameter update issues
- **Education**: Teaching proper neural network implementation practices