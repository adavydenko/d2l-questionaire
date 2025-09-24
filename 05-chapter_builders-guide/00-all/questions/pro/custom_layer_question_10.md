# Custom Layer - Question 10

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 10: Coding Exercise

**Question Type:** Practical Implementation  
**Difficulty Level:** Medium-Hard  
**Learning Objective:** Implement a complete custom layer with proper parameter management and forward propagation  
**Estimated Time:** 25 minutes  
**Related Concepts:** Custom layer implementation, parameter initialization, activation functions, gradient flow

### Question Text:
Implement a custom layer called `AdaptiveGatedLinear` that combines the following components:

**Requirements:**
1. **Linear transformation** with learnable weights and biases
2. **Gating mechanism** using a separate linear layer that outputs gate values between 0 and 1
3. **Adaptive activation** where the activation function smoothly interpolates between ReLU and Tanh based on a learnable parameter
4. **Proper parameter initialization** using Xavier/Glorot initialization for weights and zero initialization for biases
5. **Support for training/evaluation modes** and proper gradient flow

**Mathematical formulation:**
- Linear output: `linear_out = W_linear * x + b_linear`
- Gate values: `gates = sigmoid(W_gate * x + b_gate)` 
- Adaptive activation: `activated = alpha * tanh(linear_out) + (1-alpha) * relu(linear_out)` where alpha is learnable
- Final output: `output = gates * activated`

**Implementation Requirements:**
- Inherit from nn.Module properly
- Use appropriate parameter initialization
- Include comprehensive docstring
- Add input validation
- Ensure all parameters are properly registered

**Starter Code Structure:**
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveGatedLinear(nn.Module):
    def __init__(self, in_features, out_features):
        """
        Initialize the AdaptiveGatedLinear layer.
        
        Args:
            in_features (int): Number of input features
            out_features (int): Number of output features
        """
        # Your implementation here
        pass
    
    def forward(self, x):
        """
        Forward propagation through the layer.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, ..., in_features)
            
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, ..., out_features)
        """
        # Your implementation here
        pass
```

**Expected Solution:**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class AdaptiveGatedLinear(nn.Module):
    def __init__(self, in_features, out_features):
        """
        Initialize the AdaptiveGatedLinear layer.
        
        This layer combines linear transformation, gating mechanism, and adaptive
        activation function. The activation smoothly interpolates between tanh 
        and ReLU based on a learnable parameter.
        
        Args:
            in_features (int): Number of input features
            out_features (int): Number of output features
            
        Raises:
            ValueError: If in_features or out_features are not positive integers
        """
        super(AdaptiveGatedLinear, self).__init__()
        
        # Input validation
        if not isinstance(in_features, int) or in_features <= 0:
            raise ValueError(f"in_features must be a positive integer, got {in_features}")
        if not isinstance(out_features, int) or out_features <= 0:
            raise ValueError(f"out_features must be a positive integer, got {out_features}")
        
        self.in_features = in_features
        self.out_features = out_features
        
        # Linear transformation parameters
        self.linear_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.linear_bias = nn.Parameter(torch.empty(out_features))
        
        # Gating mechanism parameters  
        self.gate_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.gate_bias = nn.Parameter(torch.empty(out_features))
        
        # Adaptive activation parameter (0 = pure ReLU, 1 = pure Tanh)
        self.alpha = nn.Parameter(torch.tensor(0.5))  # Start at middle point
        
        # Initialize parameters
        self._initialize_parameters()
    
    def _initialize_parameters(self):
        """Initialize parameters using Xavier/Glorot initialization for weights."""
        # Xavier initialization for linear weights
        nn.init.xavier_uniform_(self.linear_weight, gain=nn.init.calculate_gain('linear'))
        nn.init.zeros_(self.linear_bias)
        
        # Xavier initialization for gate weights  
        nn.init.xavier_uniform_(self.gate_weight, gain=nn.init.calculate_gain('sigmoid'))
        nn.init.zeros_(self.gate_bias)
        
        # Alpha initialized to 0.5 (balanced between ReLU and Tanh)
        # No additional initialization needed as it's set in __init__
    
    def forward(self, x):
        """
        Forward propagation through the layer.
        
        Applies: gates * [alpha * tanh(Wx + b) + (1-alpha) * relu(Wx + b)]
        where gates = sigmoid(W_gate * x + b_gate)
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, ..., in_features)
            
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, ..., out_features)
            
        Raises:
            ValueError: If input tensor doesn't have correct number of features
        """
        # Input validation
        if x.size(-1) != self.in_features:
            raise ValueError(f"Expected input features {self.in_features}, got {x.size(-1)}")
        
        # Linear transformation
        linear_out = F.linear(x, self.linear_weight, self.linear_bias)
        
        # Gating mechanism
        gate_out = F.linear(x, self.gate_weight, self.gate_bias)
        gates = torch.sigmoid(gate_out)
        
        # Adaptive activation: interpolate between tanh and relu
        # Clamp alpha to [0,1] to ensure valid interpolation
        alpha_clamped = torch.clamp(self.alpha, 0.0, 1.0)
        
        tanh_component = torch.tanh(linear_out)
        relu_component = F.relu(linear_out)
        adaptive_activation = alpha_clamped * tanh_component + (1 - alpha_clamped) * relu_component
        
        # Apply gating
        output = gates * adaptive_activation
        
        return output
    
    def extra_repr(self):
        """Extra representation for printing the module."""
        return f'in_features={self.in_features}, out_features={self.out_features}, alpha={self.alpha.item():.3f}'

# Test the implementation
def test_adaptive_gated_linear():
    """Test function to verify the implementation works correctly."""
    # Create layer
    layer = AdaptiveGatedLinear(10, 5)
    
    # Test forward pass
    batch_size = 3
    x = torch.randn(batch_size, 10)
    output = layer(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Layer parameters: {sum(p.numel() for p in layer.parameters())}")
    print(f"Alpha value: {layer.alpha.item():.3f}")
    
    # Test gradient flow
    loss = output.sum()
    loss.backward()
    
    # Check that all parameters have gradients
    for name, param in layer.named_parameters():
        if param.grad is None:
            print(f"WARNING: {name} has no gradient!")
        else:
            print(f"{name} gradient norm: {param.grad.norm().item():.6f}")
    
    print("Test completed successfully!")

# Run test
if __name__ == "__main__":
    test_adaptive_gated_linear()
```

**Key Implementation Points:**

1. **Proper Inheritance**: Correctly inherits from nn.Module and calls super().__init__()

2. **Parameter Registration**: All learnable tensors wrapped with nn.Parameter()

3. **Initialization Strategy**: 
   - Xavier initialization for weights (accounts for activation functions)
   - Zero initialization for biases
   - Sensible default for alpha (0.5)

4. **Input Validation**: Checks for valid input dimensions and parameter values

5. **Gradient Flow**: No operations that break gradients (like detach())

6. **Mathematical Correctness**: Implements the specified mathematical formulation exactly

7. **Edge Case Handling**: Clamps alpha to valid range [0,1]

8. **Documentation**: Comprehensive docstrings and comments

9. **Testing**: Includes test function to verify correctness

**Common Mistakes to Avoid:**
- Forgetting to wrap tensors with nn.Parameter()
- Using detach() operations that break gradients
- Incorrect parameter initialization
- Missing input validation
- Not calling super().__init__()
- Forgetting to clamp interpolation parameters

**Extensions for Advanced Students:**
- Add batch normalization
- Support for different initialization strategies
- Implement efficient attention mechanisms
- Add regularization options
- Support for different interpolation functions beyond linear

---

## Assessment Rubric

### Scoring Guidelines:
- **Foundational Questions (1-3)**: 10 points each (30 points total)
- **Application Questions (4-7)**: 15 points each (60 points total)  
- **Synthesis Questions (8-9)**: 20 points each (40 points total)
- **Coding Exercise (10)**: 30 points

**Total: 160 points**

### Grade Distribution:
- **A (90-100%)**: 144-160 points - Demonstrates mastery of custom layer implementation
- **B (80-89%)**: 128-143 points - Shows solid understanding with minor gaps
- **C (70-79%)**: 112-127 points - Basic understanding, needs reinforcement
- **D (60-69%)**: 96-111 points - Significant gaps in understanding
- **F (<60%)**: <96 points - Major conceptual misunderstandings

### Time Allocation:
- **Total Exam Time**: 90 minutes
- **Foundational**: 10 minutes (3-4 min each)
- **Application**: 28 minutes (7 min each)
- **Synthesis**: 27 minutes (12-15 min each)  
- **Coding**: 25 minutes

---

## Learning Resources

### Required Reading:
- PyTorch Documentation: Custom nn.Module
- Deep Learning Book (Goodfellow): Chapter 6.5 on Universal Approximation
- PyTorch Tutorials: Extending PyTorch with Custom C++ Operators

### Practice Exercises:
1. Implement custom activation functions
2. Create layers with shared parameters
3. Build composite layers from primitives
4. Debug common parameter registration issues

### Additional Topics for Advanced Students:
- Custom CUDA kernels for layers
- Efficient memory management in custom layers
- Integration with PyTorch's JIT compiler
- Custom gradient computation with autograd.Function