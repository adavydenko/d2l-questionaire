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
        
        # Pre-declare attributes to avoid AttributeError\n        self.weight = None\n        self.bias = None\n        self.running_mean = None\n        self.running_var = None\n        self.num_batches_tracked = None
        
    def _initialize(self, num_features, device, dtype):\n        \"\"\"Initialize parameters once input shape is known\"\"\"\n        if self.affine:\n            # FIX: Proper device and dtype handling\n            self.weight = nn.Parameter(torch.ones(num_features, device=device, dtype=dtype))\n            self.bias = nn.Parameter(torch.zeros(num_features, device=device, dtype=dtype))\n        \n        if self.track_running_stats:\n            # FIX: Register as buffers, not regular tensors, with proper device\n            self.register_buffer('running_mean', torch.zeros(num_features, device=device, dtype=dtype))\n            self.register_buffer('running_var', torch.ones(num_features, device=device, dtype=dtype))\n            self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long, device=device))\n        else:\n            self.running_mean = None\n            self.running_var = None\n            self.num_batches_tracked = None\n            \n        self.initialized = True
    
    def forward(self, x):\n        # FIX: Add proper input validation\n        if x.dim() != 4:\n            raise ValueError(f\"Expected 4D input (NCHW), got {x.dim()}D\")\n            \n        if not self.initialized:\n            num_features = x.shape[1]  # Channel dimension in NCHW\n            # FIX: Pass device and dtype information\n            self._initialize(num_features, x.device, x.dtype)\n            \n        return F.batch_norm(\n            x, self.running_mean, self.running_var,\n            self.weight, self.bias, self.training,\n            self.momentum, self.eps\n        )
    
    def extra_repr(self):\n        if self.initialized:\n            num_features = self.weight.shape[0] if self.weight is not None else self.running_mean.shape[0]\n            return f'{num_features}, eps={self.eps}, momentum={self.momentum}, affine={self.affine}'\n        else:\n            return f'uninitialized, eps={self.eps}, momentum={self.momentum}, affine={self.affine}'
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
                 init_callback=None):\n        super().__init__()\n        self.eps = eps\n        self.momentum = momentum\n        self.affine = affine\n        self.track_running_stats = track_running_stats\n        self.initialized = False\n        self.init_callback = init_callback\n        \n        # Pre-declare attributes\n        self.weight = None\n        self.bias = None\n        self.running_mean = None\n        self.running_var = None\n        self.num_batches_tracked = None\n        self.num_features = None\n        \n    def _initialize(self, num_features, device, dtype):\n        \"\"\"Initialize parameters once input shape is known\"\"\"\n        self.num_features = num_features\n        \n        if self.affine:\n            self.weight = nn.Parameter(torch.ones(num_features, device=device, dtype=dtype))\n            self.bias = nn.Parameter(torch.zeros(num_features, device=device, dtype=dtype))\n        \n        if self.track_running_stats:\n            self.register_buffer('running_mean', torch.zeros(num_features, device=device, dtype=dtype))\n            self.register_buffer('running_var', torch.ones(num_features, device=device, dtype=dtype))\n            self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long, device=device))\n        \n        self.initialized = True\n        \n        # Call custom initialization callback if provided\n        if self.init_callback is not None:\n            self.init_callback(self)\n            \n    def forward(self, x):\n        # Shape validation\n        if x.dim() != 4:\n            raise ValueError(f\"Expected 4D input (NCHW), got {x.dim()}D\")\n            \n        if not self.initialized:\n            num_features = x.shape[1]\n            self._initialize(num_features, x.device, x.dtype)\n            \n        return F.batch_norm(\n            x, self.running_mean, self.running_var,\n            self.weight, self.bias, self.training,\n            self.momentum, self.eps\n        )\n    \n    def can_share_parameters_with(self, other):\n        \"\"\"Check if this layer can share parameters with another LazyBatchNorm2d\"\"\"\n        if not isinstance(other, LazyBatchNorm2d):\n            return False\n            \n        # Both must be initialized\n        if not (self.initialized and other.initialized):\n            return False\n            \n        # Same configuration\n        config_match = (\n            self.num_features == other.num_features and\n            self.eps == other.eps and\n            self.momentum == other.momentum and\n            self.affine == other.affine and\n            self.track_running_stats == other.track_running_stats\n        )\n        \n        return config_match\n    \n    def to_regular_batchnorm(self):\n        \"\"\"Convert to standard BatchNorm2d after initialization\"\"\"\n        if not self.initialized:\n            raise RuntimeError(\"Cannot convert uninitialized LazyBatchNorm2d\")\n            \n        # Create regular BatchNorm2d with same configuration\n        bn = nn.BatchNorm2d(\n            num_features=self.num_features,\n            eps=self.eps,\n            momentum=self.momentum,\n            affine=self.affine,\n            track_running_stats=self.track_running_stats\n        )\n        \n        # Copy parameters and buffers\n        if self.affine:\n            bn.weight.data.copy_(self.weight.data)\n            bn.bias.data.copy_(self.bias.data)\n            \n        if self.track_running_stats:\n            bn.running_mean.copy_(self.running_mean)\n            bn.running_var.copy_(self.running_var)\n            bn.num_batches_tracked.copy_(self.num_batches_tracked)\n            \n        return bn\n    \n    def extra_repr(self):\n        if self.initialized:\n            return f'{self.num_features}, eps={self.eps}, momentum={self.momentum}, affine={self.affine}'\n        else:\n            return f'uninitialized, eps={self.eps}, momentum={self.momentum}, affine={self.affine}'\n\n# Example initialization callback\ndef custom_init_callback(layer):\n    \"\"\"Custom initialization that sets different initial values\"\"\"\n    if layer.affine:\n        nn.init.constant_(layer.weight, 2.0)  # Initialize weights to 2 instead of 1\n        nn.init.constant_(layer.bias, 0.1)    # Initialize bias to 0.1 instead of 0\n    print(f\"Initialized LazyBatchNorm2d with {layer.num_features} features\")\n\n# Usage example\nlazy_bn = LazyBatchNorm2d(init_callback=custom_init_callback)\n```

### Part C: Model Conversion Utility

```python
def convert_lazy_batchnorm_to_regular(model):\n    \"\"\"Convert all LazyBatchNorm2d layers to regular BatchNorm2d layers\"\"\"\n    \n    def convert_module(module):\n        # Dictionary to store converted modules\n        converted_modules = {}\n        \n        for name, child in module.named_children():\n            if isinstance(child, LazyBatchNorm2d):\n                if child.initialized:\n                    # Convert to regular BatchNorm2d\n                    converted_modules[name] = child.to_regular_batchnorm()\n                    print(f\"Converted {name}: LazyBatchNorm2d -> BatchNorm2d ({child.num_features} features)\")\n                else:\n                    print(f\"Warning: {name} is not initialized, skipping conversion\")\n                    converted_modules[name] = child\n            else:\n                # Recursively convert child modules\n                converted_child = convert_module(child)\n                converted_modules[name] = converted_child\n        \n        # Create new module with converted children\n        if converted_modules:\n            for name, converted_child in converted_modules.items():\n                setattr(module, name, converted_child)\n                \n        return module\n    \n    return convert_module(model)\n\n# Advanced version with parameter sharing optimization\ndef convert_with_parameter_sharing(model):\n    \"\"\"Convert LazyBatchNorm2d layers with parameter sharing optimization\"\"\"\n    \n    # First pass: collect all LazyBatchNorm2d layers\n    lazy_layers = []\n    \n    def collect_lazy_layers(module, prefix=''):\n        for name, child in module.named_children():\n            full_name = f\"{prefix}.{name}\" if prefix else name\n            if isinstance(child, LazyBatchNorm2d):\n                lazy_layers.append((full_name, child))\n            else:\n                collect_lazy_layers(child, full_name)\n    \n    collect_lazy_layers(model)\n    \n    # Group layers by parameter sharing potential\n    sharing_groups = {}\n    for name, layer in lazy_layers:\n        if not layer.initialized:\n            continue\n            \n        # Create signature for parameter sharing\n        signature = (\n            layer.num_features, layer.eps, layer.momentum, \n            layer.affine, layer.track_running_stats\n        )\n        \n        if signature not in sharing_groups:\n            sharing_groups[signature] = []\n        sharing_groups[signature].append((name, layer))\n    \n    # Report sharing opportunities\n    for signature, group in sharing_groups.items():\n        if len(group) > 1:\n            print(f\"Found {len(group)} layers that could share parameters:\")\n            for name, _ in group:\n                print(f\"  - {name}\")\n    \n    # Convert all layers\n    return convert_lazy_batchnorm_to_regular(model)\n\n# Example usage\nif __name__ == \"__main__\":\n    # Test the implementation\n    model = nn.Sequential(\n        nn.Conv2d(3, 64, 3, padding=1),\n        LazyBatchNorm2d(init_callback=custom_init_callback),\n        nn.ReLU(),\n        nn.Conv2d(64, 128, 3, padding=1),\n        LazyBatchNorm2d(),\n        nn.ReLU()\n    )\n    \n    # Initialize with dummy data\n    x = torch.randn(2, 3, 32, 32)\n    output = model(x)\n    \n    print(\"Before conversion:\")\n    for name, module in model.named_modules():\n        if isinstance(module, LazyBatchNorm2d):\n            print(f\"{name}: {module}\")\n    \n    # Convert to regular BatchNorm2d\n    converted_model = convert_with_parameter_sharing(model)\n    \n    print(\"\\nAfter conversion:\")\n    for name, module in converted_model.named_modules():\n        if isinstance(module, nn.BatchNorm2d):\n            print(f\"{name}: {module}\")\n    \n    # Verify functionality is preserved\n    output_converted = converted_model(x)\n    print(f\"\\nOutputs match: {torch.allclose(output, output_converted)}\")\n```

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