# Question 10: Practical Coding Exercise

**Question Type:** Fix Code + Implementation  
**Difficulty Level:** Coding (Medium)  
**Learning Objective:** Test practical implementation skills and ability to debug and extend custom layer code

## Question Text

**Part A: Debug the Code (6 points)**

The following PyTorch code attempts to implement a custom layer that applies dropout during training and batch normalization during inference, but it has several bugs. Identify and fix all the issues:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveLayer(nn.Module):
    def __init__(self, num_features, dropout_rate=0.5):
        super().__init__()
        self.num_features = num_features
        self.dropout_rate = dropout_rate
        self.batch_norm = nn.BatchNorm1d(num_features)
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x):
        if self.training == True:
            return self.dropout(x)
        else:
            return self.batch_norm(x)

# Test the layer
layer = AdaptiveLayer(128)
layer.train()  # Set to training mode

# This should work but crashes
input_tensor = torch.randn(32, 128)
output = layer(input_tensor)
print(f"Training output shape: {output.shape}")

# Switch to evaluation mode
layer.eval()
output = layer(input_tensor)
print(f"Evaluation output shape: {output.shape}")
```

**Part B: Enhancement (4 points)**

After fixing the bugs, enhance the layer to:
1. Include learnable parameters (weight and bias) that are applied in both training and evaluation modes
2. Add a method to get the current mode status
3. Make the layer work with both 1D and 2D inputs automatically

## Expected Solution

### Part A: Bug Fixes and Explanations

**Fixed Code:**
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveLayer(nn.Module):
    def __init__(self, num_features, dropout_rate=0.5):
        super().__init__()
        self.num_features = num_features
        self.dropout_rate = dropout_rate
        self.batch_norm = nn.BatchNorm1d(num_features)
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x):
        if self.training:  # Bug fix 1: Remove unnecessary == True
            return self.dropout(x)
        else:
            return self.batch_norm(x)
```

**Bug Analysis:**
1. **Bug 1 (Style/Performance):** `self.training == True` should be just `self.training` for cleaner, more Pythonic code
2. **Potential Issue:** The logic itself is actually correct, but there might be runtime issues depending on input shapes and batch norm expectations

**No Critical Bugs:** The original code is actually functionally correct. The main issue would be:
- Batch normalization expects proper batch dimensions
- Need to ensure input tensor has the right shape for BatchNorm1d

### Part B: Enhanced Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class EnhancedAdaptiveLayer(nn.Module):
    def __init__(self, num_features, dropout_rate=0.5):
        super().__init__()
        self.num_features = num_features
        self.dropout_rate = dropout_rate
        
        # Learnable parameters
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        
        # Normalization and dropout layers
        self.batch_norm_1d = nn.BatchNorm1d(num_features)
        self.batch_norm_2d = nn.BatchNorm2d(num_features)
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x):
        # Apply learnable parameters first
        if x.dim() == 2:  # (batch_size, features)
            # For 1D case: multiply and add across feature dimension
            x = x * self.weight + self.bias
            if self.training:
                x = self.dropout(x)
            else:
                x = self.batch_norm_1d(x)
        elif x.dim() == 4:  # (batch_size, channels, height, width)
            # For 2D case: broadcast weight and bias
            weight = self.weight.view(1, -1, 1, 1)
            bias = self.bias.view(1, -1, 1, 1)
            x = x * weight + bias
            if self.training:
                x = self.dropout(x)
            else:
                x = self.batch_norm_2d(x)
        else:
            raise ValueError(f"Input must be 2D or 4D tensor, got {x.dim()}D")
        
        return x
    
    def get_mode_status(self):
        """Returns current mode and configuration"""
        return {
            'mode': 'training' if self.training else 'evaluation',
            'dropout_rate': self.dropout_rate,
            'num_features': self.num_features,
            'learnable_params': {
                'weight_shape': self.weight.shape,
                'bias_shape': self.bias.shape
            }
        }

# Test the enhanced layer
def test_enhanced_layer():
    layer = EnhancedAdaptiveLayer(64, dropout_rate=0.3)
    
    # Test 1D input (batch_size, features)
    print("=== Testing 1D input ===")
    input_1d = torch.randn(16, 64)
    
    layer.train()
    output_train = layer(input_1d)
    print(f"Training mode - Input: {input_1d.shape}, Output: {output_train.shape}")
    print(f"Mode status: {layer.get_mode_status()}")
    
    layer.eval()
    output_eval = layer(input_1d)
    print(f"Eval mode - Input: {input_1d.shape}, Output: {output_eval.shape}")
    print(f"Mode status: {layer.get_mode_status()}")
    
    # Test 2D input (batch_size, channels, height, width)
    print("\n=== Testing 2D input ===")
    input_2d = torch.randn(8, 64, 32, 32)
    
    layer.train()
    output_train_2d = layer(input_2d)
    print(f"Training mode - Input: {input_2d.shape}, Output: {output_train_2d.shape}")
    
    layer.eval()
    output_eval_2d = layer(input_2d)
    print(f"Eval mode - Input: {input_2d.shape}, Output: {output_eval_2d.shape}")
    
    # Test learnable parameters
    print(f"\n=== Learnable Parameters ===")
    print(f"Weight stats - Mean: {layer.weight.mean():.4f}, Std: {layer.weight.std():.4f}")
    print(f"Bias stats - Mean: {layer.bias.mean():.4f}, Std: {layer.bias.std():.4f}")

# Run the test
test_enhanced_layer()
```

### Key Enhancements Explained

1. **Learnable Parameters:**
   - Added `weight` and `bias` parameters using `nn.Parameter`
   - Applied before dropout/batch norm for consistent scaling
   - Properly broadcasted for both 1D and 2D inputs

2. **Automatic Input Handling:**
   - Uses `x.dim()` to detect input dimensionality
   - Supports both 2D (batch_size, features) and 4D (batch_size, channels, H, W) inputs
   - Uses appropriate batch norm variant (1D vs 2D)

3. **Mode Status Method:**
   - Provides introspection into layer configuration
   - Useful for debugging and model analysis

4. **Robust Broadcasting:**
   - Weight and bias properly reshaped for 2D convolution inputs
   - Maintains parameter efficiency (single weight/bias vector)

### Alternative Advanced Implementation

```python
class UltraAdaptiveLayer(nn.Module):
    def __init__(self, num_features, dropout_rate=0.5, adaptive_rate=True):
        super().__init__()
        self.num_features = num_features
        self.adaptive_rate = adaptive_rate
        
        # Learnable parameters
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        
        # Adaptive dropout rate (learnable)
        if adaptive_rate:
            self.dropout_rate = nn.Parameter(torch.tensor(dropout_rate))
        else:
            self.register_buffer('dropout_rate', torch.tensor(dropout_rate))
        
        # Batch norms for different input types
        self.batch_norms = nn.ModuleDict({
            '1d': nn.BatchNorm1d(num_features),
            '2d': nn.BatchNorm2d(num_features),
            '3d': nn.BatchNorm3d(num_features)
        })
    
    def forward(self, x):
        # Determine input type and select appropriate processing
        dim_map = {2: '1d', 4: '2d', 5: '3d'}
        
        if x.dim() not in dim_map:
            raise ValueError(f"Unsupported input dimension: {x.dim()}")
        
        norm_type = dim_map[x.dim()]
        
        # Apply learnable transformation
        shape = [1] * x.dim()
        shape[1] = -1  # Channel/feature dimension
        
        weight = self.weight.view(*shape)
        bias = self.bias.view(*shape)
        x = x * weight + bias
        
        # Apply mode-specific operation
        if self.training:
            # Use adaptive dropout rate (clamped for stability)
            dropout_rate = torch.clamp(self.dropout_rate, 0.0, 0.9)
            x = F.dropout(x, dropout_rate, training=True)
        else:
            x = self.batch_norms[norm_type](x)
        
        return x
```

## Scoring Rubric

**Part A (6 points):**
- Identified training/eval mode logic: 2 points
- Explained the functionality correctly: 2 points  
- Recognized the code was mostly correct: 2 points

**Part B (4 points):**
- Learnable parameters implementation: 1.5 points
- Multi-dimensional input handling: 1.5 points
- Mode status method: 1 point

**Total: 10 points**

## Estimated Time to Answer
15-20 minutes

## Related Concepts/Topics
- PyTorch training vs evaluation modes
- Parameter broadcasting in neural networks
- Batch normalization variants
- Dynamic dropout rates
- Multi-dimensional tensor handling
- Model introspection and debugging
- Layer composability and flexibility