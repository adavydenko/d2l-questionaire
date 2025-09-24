# Lazy Init - Question 8

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 8: Coding Exercise

**Question Type**: Programming Exercise  
**Difficulty Level**: Medium-Hard  
**Learning Objective**: Students will implement and debug lazy initialization patterns while demonstrating understanding of shape inference mechanisms.  
**Estimated Time**: 15 minutes  

### Question Text
Implement a custom lazy layer class that mimics PyTorch's LazyLinear functionality. Your implementation should:

1. Create a `CustomLazyLinear` class that inherits from `nn.Module`
2. Handle automatic input dimension inference during the first forward pass
3. Support proper parameter initialization (Xavier/Glorot uniform)
4. Include proper error handling for edge cases
5. Provide a method to check if the layer has been initialized

**Starter Code:**
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CustomLazyLinear(nn.Module):
    def __init__(self, out_features, bias=True):
        super().__init__()
        # Your implementation here
        pass
    
    def forward(self, x):
        # Your implementation here
        pass
    
    def is_initialized(self):
        # Your implementation here
        pass

# Test your implementation
model = CustomLazyLinear(10)
input_tensor = torch.randn(32, 20)  # batch_size=32, features=20
output = model(input_tensor)
print(f"Output shape: {output.shape}")
print(f"Initialized: {model.is_initialized()}")
```

**Requirements:**
- Handle multiple calls to forward() correctly
- Proper parameter initialization using Xavier uniform
- Informative error messages
- Support both with and without bias

### Correct Answer

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class CustomLazyLinear(nn.Module):
    def __init__(self, out_features, bias=True):
        super().__init__()
        self.out_features = out_features
        self.use_bias = bias
        
        # Placeholder for parameters - not initialized yet
        self.weight = None
        self.bias = None
        self._initialized = False
    
    def _initialize_parameters(self, in_features):
        """Initialize weight and bias parameters with proper shapes"""
        if self._initialized:
            return
            
        # Create weight matrix
        self.weight = nn.Parameter(torch.empty(self.out_features, in_features))
        
        # Create bias vector if requested
        if self.use_bias:
            self.bias = nn.Parameter(torch.empty(self.out_features))
        
        # Initialize parameters using Xavier uniform
        self._reset_parameters()
        self._initialized = True
    
    def _reset_parameters(self):
        """Initialize parameters using Xavier/Glorot uniform initialization"""
        # Xavier uniform for weights
        nn.init.xavier_uniform_(self.weight)
        
        # Uniform initialization for bias
        if self.bias is not None:
            bound = 1 / math.sqrt(self.weight.size(1))
            nn.init.uniform_(self.bias, -bound, bound)
    
    def forward(self, x):
        # Input validation
        if x.dim() < 2:
            raise ValueError(f"Expected input to have at least 2 dimensions, got {x.dim()}")
        
        # Get input features from last dimension
        in_features = x.size(-1)
        
        # Initialize parameters if this is the first forward pass
        if not self._initialized:
            self._initialize_parameters(in_features)
        else:
            # Validate that input size matches initialized parameters
            expected_in_features = self.weight.size(1)
            if in_features != expected_in_features:
                raise RuntimeError(
                    f"Input size mismatch: expected {expected_in_features} features, "
                    f"got {in_features}. Layer was initialized with different input size."
                )
        
        # Perform linear transformation
        return F.linear(x, self.weight, self.bias)
    
    def is_initialized(self):
        """Check if the layer parameters have been initialized"""
        return self._initialized
    
    def extra_repr(self):
        """String representation for debugging"""
        if self._initialized:
            in_features = self.weight.size(1)
            return f'in_features={in_features}, out_features={self.out_features}, bias={self.use_bias}'
        else:
            return f'in_features=<uninitialized>, out_features={self.out_features}, bias={self.use_bias}'

# Test implementation
if __name__ == "__main__":
    # Test basic functionality
    model = CustomLazyLinear(10)
    print(f"Before initialization: {model.is_initialized()}")
    print(f"Model repr: {model}")
    
    # First forward pass - should initialize
    input_tensor = torch.randn(32, 20)
    output = model(input_tensor)
    print(f"\nAfter first forward pass:")
    print(f"Output shape: {output.shape}")
    print(f"Initialized: {model.is_initialized()}")
    print(f"Model repr: {model}")
    
    # Second forward pass - should work normally
    output2 = model(input_tensor)
    print(f"\nSecond forward pass successful: {output2.shape}")
    
    # Test error handling - wrong input size
    try:
        wrong_input = torch.randn(32, 15)  # Wrong feature size
        model(wrong_input)
    except RuntimeError as e:
        print(f"\nExpected error caught: {e}")
    
    # Test without bias
    model_no_bias = CustomLazyLinear(5, bias=False)
    output_no_bias = model_no_bias(input_tensor)
    print(f"\nNo bias model output shape: {output_no_bias.shape}")
    print(f"Has bias parameter: {model_no_bias.bias is not None}")
```

### Detailed Explanation

**Key Implementation Points:**

1. **Deferred Initialization**: Parameters are `None` until the first forward pass provides input dimension information

2. **Shape Inference**: The `in_features` dimension is extracted from the last dimension of the input tensor during the first forward pass

3. **Parameter Initialization**: Uses Xavier uniform for weights and bounded uniform for bias, following PyTorch conventions

4. **Error Handling**: 
   - Validates input dimensionality
   - Checks for input size consistency after initialization
   - Provides informative error messages

5. **State Management**: Tracks initialization status and prevents re-initialization

6. **Compatibility**: Supports both bias and no-bias configurations, matches PyTorch's interface

**Learning Outcomes**: This exercise demonstrates the complexity involved in implementing lazy initialization correctly, including edge case handling, proper parameter initialization, and maintaining compatibility with existing frameworks.

**Related Concepts**: Parameter initialization, Xavier initialization, module state management, error handling, tensor operations

---

## Summary

These questions comprehensively cover lazy initialization concepts across different difficulty levels:

- **Foundational (2)**: Basic concepts and benefits
- **Application (3)**: Framework differences, troubleshooting, and practical usage
- **Synthesis/Analysis (2)**: Complex system interactions and trade-off analysis  
- **Coding Exercise (1)**: Hands-on implementation and debugging

The questions progress from theoretical understanding to practical application and critical analysis, ensuring students develop both conceptual knowledge and practical skills in lazy initialization patterns for deep learning systems.

**Total Estimated Time**: 63 minutes
**Key Learning Objectives Achieved**: Understanding deferred initialization, automatic shape inference, architectural flexibility, framework differences, and practical implementation challenges.