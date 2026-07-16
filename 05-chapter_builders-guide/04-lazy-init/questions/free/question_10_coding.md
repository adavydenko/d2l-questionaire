# Question 10: Coding Exercise - Implementing Custom Lazy Layer

## Question Details
- **Question Number:** 10
- **Question Type:** Coding Implementation and Debugging
- **Difficulty Level:** Medium to Hard
- **Learning Objective:** Implement and debug lazy initialization mechanisms in PyTorch
- **Estimated Time:** 20-25 minutes
- **Related Concepts:** PyTorch modules, parameter initialization, shape inference, forward hooks

## Question

You are tasked with implementing a custom `LazyBatchNorm2d` layer that can automatically infer the number of input channels during the first forward pass. This layer should behave identically to PyTorch's standard `BatchNorm2d` but without requiring the `num_features` parameter at initialization.

### Part A: Bug Identification and Fix (6 points)

The following implementation has several bugs. Identify and fix all issues:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LazyBatchNorm2d(nn.Module):
    def __init__(self, eps=1e-5, momentum=0.1, affine=True):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.initialized = False
        
    def _initialize(self, num_features):
        """Initialize parameters once input shape is known"""
        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.weight = None
            self.bias = None
            
        # Running statistics
        self.running_mean = torch.zeros(num_features)
        self.running_var = torch.ones(num_features)
        self.num_batches_tracked = torch.tensor(0, dtype=torch.long)
        
        self.initialized = True
    
    def forward(self, x):
        if not self.initialized:
            # BUG 1: Missing dimension check
            num_features = x.shape[1]  # Assume NCHW format
            self._initialize(num_features)
            
        # BUG 2: Device mismatch not handled
        return F.batch_norm(
            x, self.running_mean, self.running_var,
            self.weight, self.bias, self.training,
            self.momentum, self.eps
        )
    
    def extra_repr(self):
        if self.initialized:
            return f'{self.weight.shape[0]}, eps={self.eps}, momentum={self.momentum}, affine={self.affine}'
        else:
            return f'uninitialized, eps={self.eps}, momentum={self.momentum}, affine={self.affine}'

# Test code
model = nn.Sequential(
    nn.Conv2d(3, 64, 3, padding=1),
    LazyBatchNorm2d(),
    nn.ReLU(),
    nn.Conv2d(64, 128, 3, padding=1),
    LazyBatchNorm2d(),
    nn.ReLU()
)

# This should work but has issues
x = torch.randn(2, 3, 32, 32)
if torch.cuda.is_available():
    model = model.cuda()
    x = x.cuda()

output = model(x)  # Should work without errors
print(f"Output shape: {output.shape}")
```

### Part B: Feature Enhancement (6 points)

Extend your corrected `LazyBatchNorm2d` implementation with the following features:

1. **Parameter Sharing Detection**: Add a method to detect if multiple `LazyBatchNorm2d` instances in a model could share parameters (same number of features).

2. **Initialization Callback**: Add support for custom initialization functions that get called after the layer is initialized.

3. **Shape Validation**: Add validation to ensure the input tensor is 4-dimensional (NCHW format).

4. **Memory Optimization**: Implement a method to convert the layer to regular `BatchNorm2d` after initialization to save memory.

### Part C: Integration Challenge (3 points)

Write a utility function that can convert any model containing `LazyBatchNorm2d` layers to use regular `BatchNorm2d` layers after initialization. The function should preserve all learned parameters and state.

## Expected Solution

### Part A: Bug Fixes

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LazyBatchNorm2d(nn.Module):
    def __init__(self, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.initialized = False
        
        # Pre-declare attributes to avoid AttributeError
        # Use register_buffer(None) so register_buffer can be called again later
        self.weight = None
        self.bias = None
        self.register_buffer('running_mean', None)
        self.register_buffer('running_var', None)
        self.register_buffer('num_batches_tracked', None)
        
    def _initialize(self, num_features, device, dtype):
        """Initialize parameters once input shape is known"""
        if self.affine:
            # FIX: Proper device and dtype handling
            self.weight = nn.Parameter(torch.ones(num_features, device=device, dtype=dtype))
            self.bias = nn.Parameter(torch.zeros(num_features, device=device, dtype=dtype))
        
        if self.track_running_stats:
            # FIX: Register as buffers, not regular tensors, with proper device
            self.register_buffer('running_mean', torch.zeros(num_features, device=device, dtype=dtype))
            self.register_buffer('running_var', torch.ones(num_features, device=device, dtype=dtype))
            self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long, device=device))
        else:
            self.register_buffer('running_mean', None)
            self.register_buffer('running_var', None)
            self.register_buffer('num_batches_tracked', None)
            
        self.initialized = True
    
    def forward(self, x):
        # FIX: Add proper input validation
        if x.dim() != 4:
            raise ValueError(f"Expected 4D input (NCHW), got {x.dim()}D")
            
        if not self.initialized:
            num_features = x.shape[1]  # Channel dimension in NCHW
            # FIX: Pass device and dtype information
            self._initialize(num_features, x.device, x.dtype)
            
        return F.batch_norm(
            x, self.running_mean, self.running_var,
            self.weight, self.bias, self.training,
            self.momentum, self.eps
        )
    
    def extra_repr(self):
        if self.initialized:
            num_features = self.weight.shape[0] if self.weight is not None else self.running_mean.shape[0]
            return f'{num_features}, eps={self.eps}, momentum={self.momentum}, affine={self.affine}'
        else:
            return f'uninitialized, eps={self.eps}, momentum={self.momentum}, affine={self.affine}'
```

**Key Bug Fixes:**
1. **Device Mismatch**: Properly handle device and dtype when creating parameters and buffers
2. **Buffer Registration**: Use `register_buffer()` for running statistics instead of regular tensors
3. **Input Validation**: Check that input is 4-dimensional
4. **Attribute Declaration**: Pre-declare attributes to avoid AttributeError during model inspection

### Part B: Enhanced Implementation

```python
class LazyBatchNorm2d(nn.Module):
    def __init__(self, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, 
                 init_callback=None):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.initialized = False
        self.init_callback = init_callback
        
        # Pre-declare attributes
        # Use register_buffer(None) so register_buffer can be called again later
        self.weight = None
        self.bias = None
        self.register_buffer('running_mean', None)
        self.register_buffer('running_var', None)
        self.register_buffer('num_batches_tracked', None)
        self.num_features = None
        
    def _initialize(self, num_features, device, dtype):
        """Initialize parameters once input shape is known"""
        self.num_features = num_features
        
        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features, device=device, dtype=dtype))
            self.bias = nn.Parameter(torch.zeros(num_features, device=device, dtype=dtype))
        
        if self.track_running_stats:
            self.register_buffer('running_mean', torch.zeros(num_features, device=device, dtype=dtype))
            self.register_buffer('running_var', torch.ones(num_features, device=device, dtype=dtype))
            self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long, device=device))
        
        self.initialized = True
        
        # Call custom initialization callback if provided
        if self.init_callback is not None:
            self.init_callback(self)
            
    def forward(self, x):
        # Shape validation
        if x.dim() != 4:
            raise ValueError(f"Expected 4D input (NCHW), got {x.dim()}D")
            
        if not self.initialized:
            num_features = x.shape[1]
            self._initialize(num_features, x.device, x.dtype)
            
        return F.batch_norm(
            x, self.running_mean, self.running_var,
            self.weight, self.bias, self.training,
            self.momentum, self.eps
        )
    
    def can_share_parameters_with(self, other):
        """Check if this layer can share parameters with another LazyBatchNorm2d"""
        if not isinstance(other, LazyBatchNorm2d):
            return False
            
        # Both must be initialized
        if not (self.initialized and other.initialized):
            return False
            
        # Same configuration
        config_match = (
            self.num_features == other.num_features and
            self.eps == other.eps and
            self.momentum == other.momentum and
            self.affine == other.affine and
            self.track_running_stats == other.track_running_stats
        )
        
        return config_match
    
    def to_regular_batchnorm(self):
        """Convert to standard BatchNorm2d after initialization"""
        if not self.initialized:
            raise RuntimeError("Cannot convert uninitialized LazyBatchNorm2d")
            
        # Create regular BatchNorm2d with same configuration
        bn = nn.BatchNorm2d(
            num_features=self.num_features,
            eps=self.eps,
            momentum=self.momentum,
            affine=self.affine,
            track_running_stats=self.track_running_stats
        )
        
        # Copy parameters and buffers
        if self.affine:
            bn.weight.data.copy_(self.weight.data)
            bn.bias.data.copy_(self.bias.data)
            
        if self.track_running_stats:
            bn.running_mean.copy_(self.running_mean)
            bn.running_var.copy_(self.running_var)
            bn.num_batches_tracked.copy_(self.num_batches_tracked)
            
        return bn
    
    def extra_repr(self):
        if self.initialized:
            return f'{self.num_features}, eps={self.eps}, momentum={self.momentum}, affine={self.affine}'
        else:
            return f'uninitialized, eps={self.eps}, momentum={self.momentum}, affine={self.affine}'

# Example initialization callback
def custom_init_callback(layer):
    """Custom initialization that sets different initial values"""
    if layer.affine:
        nn.init.constant_(layer.weight, 2.0)  # Initialize weights to 2 instead of 1
        nn.init.constant_(layer.bias, 0.1)    # Initialize bias to 0.1 instead of 0
    print(f"Initialized LazyBatchNorm2d with {layer.num_features} features")

# Usage example
lazy_bn = LazyBatchNorm2d(init_callback=custom_init_callback)
```

### Part C: Model Conversion Utility

```python
def convert_lazy_batchnorm_to_regular(model):
    """Convert all LazyBatchNorm2d layers to regular BatchNorm2d layers"""
    
    def convert_module(module):
        # Dictionary to store converted modules
        converted_modules = {}
        
        for name, child in module.named_children():
            if isinstance(child, LazyBatchNorm2d):
                if child.initialized:
                    # Convert to regular BatchNorm2d
                    converted_modules[name] = child.to_regular_batchnorm()
                    print(f"Converted {name}: LazyBatchNorm2d -> BatchNorm2d ({child.num_features} features)")
                else:
                    print(f"Warning: {name} is not initialized, skipping conversion")
                    converted_modules[name] = child
            else:
                # Recursively convert child modules
                converted_child = convert_module(child)
                converted_modules[name] = converted_child
        
        # Create new module with converted children
        if converted_modules:
            for name, converted_child in converted_modules.items():
                setattr(module, name, converted_child)
                
        return module
    
    return convert_module(model)

# Advanced version with parameter sharing optimization
def convert_with_parameter_sharing(model):
    """Convert LazyBatchNorm2d layers with parameter sharing optimization"""
    
    # First pass: collect all LazyBatchNorm2d layers
    lazy_layers = []
    
    def collect_lazy_layers(module, prefix=''):
        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, LazyBatchNorm2d):
                lazy_layers.append((full_name, child))
            else:
                collect_lazy_layers(child, full_name)
    
    collect_lazy_layers(model)
    
    # Group layers by parameter sharing potential
    sharing_groups = {}
    for name, layer in lazy_layers:
        if not layer.initialized:
            continue
            
        # Create signature for parameter sharing
        signature = (
            layer.num_features, layer.eps, layer.momentum, 
            layer.affine, layer.track_running_stats
        )
        
        if signature not in sharing_groups:
            sharing_groups[signature] = []
        sharing_groups[signature].append((name, layer))
    
    # Report sharing opportunities
    for signature, group in sharing_groups.items():
        if len(group) > 1:
            print(f"Found {len(group)} layers that could share parameters:")
            for name, _ in group:
                print(f"  - {name}")
    
    # Convert all layers
    return convert_lazy_batchnorm_to_regular(model)

# Example usage
if __name__ == "__main__":
    # Test the implementation
    model = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        LazyBatchNorm2d(init_callback=custom_init_callback),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, padding=1),
        LazyBatchNorm2d(),
        nn.ReLU()
    )
    
    # Initialize with dummy data
    x = torch.randn(2, 3, 32, 32)
    output = model(x)
    
    print("Before conversion:")
    for name, module in model.named_modules():
        if isinstance(module, LazyBatchNorm2d):
            print(f"{name}: {module}")
    
    # Convert to regular BatchNorm2d
    converted_model = convert_with_parameter_sharing(model)
    
    print("\nAfter conversion:")
    for name, module in converted_model.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            print(f"{name}: {module}")
    
    # Verify functionality is preserved
    output_converted = converted_model(x)
    print(f"\nOutputs match: {torch.allclose(output, output_converted)}")
```

## Scoring Rubric

### Part A: Bug Identification and Fix (6 points)
- **Device/dtype handling (2 points):** Correctly handles device and dtype for parameters and buffers
- **Buffer registration (2 points):** Uses `register_buffer()` for running statistics
- **Input validation (1 point):** Validates input dimensionality
- **Attribute declaration (1 point):** Pre-declares attributes to avoid AttributeError

### Part B: Feature Enhancement (6 points)
- **Parameter sharing detection (2 points):** Correctly identifies sharing opportunities
- **Initialization callback (2 points):** Properly implements and calls custom initialization
- **Shape validation (1 point):** Comprehensive input validation
- **Memory optimization (1 point):** Correct conversion to regular BatchNorm2d

### Part C: Integration Challenge (3 points)
- **Basic conversion function (1.5 points):** Correctly converts initialized layers
- **Advanced features (1.5 points):** Parameter sharing analysis and error handling

### Additional Assessment Criteria
- **Code Quality:** Clean, readable, well-documented code
- **Error Handling:** Appropriate error messages and edge case handling
- **Understanding:** Comments and implementation show deep understanding of lazy initialization
- **Testing:** Includes verification that functionality is preserved after conversion

## Learning Outcomes
Upon completing this exercise, students should be able to:
1. Implement custom lazy initialization in PyTorch
2. Handle device and dtype compatibility issues
3. Understand the relationship between lazy and eager initialization
4. Design memory-efficient parameter management strategies
5. Create utility functions for model transformation and optimization