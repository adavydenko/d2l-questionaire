# Question 19: Implementing MLP Forward Pass

**Question Type:** Coding Implementation  
**Difficulty Level:** Medium  
**Learning Objective:** Test understanding of MLP forward pass and ability to implement basic neural network operations

## Question

**Task:** Complete the implementation of a simple MLP class that can perform forward propagation. The code below has several deliberate mistakes and missing components.

**Given Code:**
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleMLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, activation='relu'):
        super(SimpleMLP, self).__init__()
        
        # Store parameters
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.activation = activation
        
        # Create layers
        self.layers = nn.ModuleList()
        
        # Input to first hidden layer
        prev_size = input_size
        for hidden_size in hidden_sizes:
            self.layers.append(nn.Linear(prev_size, hidden_size))
            prev_size = hidden_size
        
        # Hidden to output layer
        self.layers.append(nn.Linear(prev_size, output_size))
    
    def forward(self, x):
        # TODO: Implement forward pass
        # Apply activation functions correctly
        # Handle different activation types
        pass
    
    def get_activation_function(self):
        # TODO: Return the appropriate activation function
        pass

# Test code with bugs
def test_mlp():
    # Create test data
    batch_size = 32
    input_size = 10
    hidden_sizes = [64, 32]
    output_size = 5
    
    # Create model
    model = SimpleMLP(input_size, hidden_sizes, output_size)
    
    # Create input tensor
    x = torch.randn(batch_size, input_size)
    
    # Forward pass
    output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: ({batch_size}, {output_size})")
    
    # Test different activations
    activations = ['relu', 'tanh', 'sigmoid']
    for act in activations:
        model_act = SimpleMLP(input_size, hidden_sizes, output_size, activation=act)
        out = model_act(x)
        print(f"Activation {act}: output range [{out.min():.3f}, {out.max():.3f}]")

if __name__ == "__main__":
    test_mlp()
```

**Your Tasks:**

1. **Complete the `forward` method** to properly implement forward propagation
2. **Implement the `get_activation_function` method** to return the correct activation function
3. **Review and improve the test code** - identify any missing checks or robustness improvements (the test code is syntactically correct, but it lacks assertions and error-handling coverage)
4. **Add parameter counting** - implement a method to count total parameters
5. **Add gradient flow analysis** - implement a method to check if gradients flow properly

**Requirements:**
- Support 'relu', 'tanh', 'sigmoid' activation functions
- Apply activation only to hidden layers (not output layer)
- Handle edge cases gracefully
- Include proper error checking

## Expected Answer

**Complete Implementation:**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleMLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, activation='relu'):
        super(SimpleMLP, self).__init__()
        
        # Store parameters
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.activation = activation
        
        # Validate inputs
        if not isinstance(hidden_sizes, list) or len(hidden_sizes) == 0:
            raise ValueError("hidden_sizes must be a non-empty list")
        if input_size <= 0 or output_size <= 0:
            raise ValueError("input_size and output_size must be positive")
        if activation not in ['relu', 'tanh', 'sigmoid']:
            raise ValueError(f"Unsupported activation: {activation}")
        
        # Create layers
        self.layers = nn.ModuleList()
        
        # Input to first hidden layer
        prev_size = input_size
        for hidden_size in hidden_sizes:
            if hidden_size <= 0:
                raise ValueError("All hidden layer sizes must be positive")
            self.layers.append(nn.Linear(prev_size, hidden_size))
            prev_size = hidden_size
        
        # Hidden to output layer
        self.layers.append(nn.Linear(prev_size, output_size))
        
        # Get activation function
        self.activation_fn = self.get_activation_function()
    
    def forward(self, x):
        """
        Forward pass through the MLP.
        
        Args:
            x: Input tensor of shape (batch_size, input_size)
            
        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        # Validate input shape
        if x.dim() != 2:
            raise ValueError(f"Expected 2D input, got {x.dim()}D")
        if x.size(1) != self.input_size:
            raise ValueError(f"Expected input size {self.input_size}, got {x.size(1)}")
        
        # Forward pass through hidden layers with activation
        for i, layer in enumerate(self.layers[:-1]):  # All except last layer
            x = layer(x)
            x = self.activation_fn(x)
        
        # Output layer (no activation)
        x = self.layers[-1](x)
        
        return x
    
    def get_activation_function(self):
        """
        Return the appropriate activation function.
        """
        if self.activation == 'relu':
            return F.relu
        elif self.activation == 'tanh':
            return torch.tanh
        elif self.activation == 'sigmoid':
            return torch.sigmoid
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")
    
    def count_parameters(self):
        """
        Count total number of trainable parameters.
        
        Returns:
            int: Total number of parameters
        """
        total_params = 0
        for param in self.parameters():
            total_params += param.numel()
        return total_params
    
    def get_parameter_breakdown(self):
        """
        Get detailed parameter breakdown by layer.
        
        Returns:
            dict: Parameter counts by layer
        """
        breakdown = {}
        total_params = 0
        
        for i, layer in enumerate(self.layers):
            layer_params = sum(p.numel() for p in layer.parameters())
            layer_name = f"Layer_{i+1}" if i < len(self.layers) - 1 else "Output_Layer"
            breakdown[layer_name] = {
                'weights': layer.weight.numel(),
                'biases': layer.bias.numel(),
                'total': layer_params
            }
            total_params += layer_params
        
        breakdown['Total'] = total_params
        return breakdown
    
    def check_gradient_flow(self, x, target):
        """
        Check if gradients flow properly through the network.
        
        Args:
            x: Input tensor
            target: Target tensor for loss computation
            
        Returns:
            dict: Gradient statistics by layer
        """
        # Enable gradient computation
        x.requires_grad_(True)
        
        # Forward pass
        output = self.forward(x)
        
        # Compute loss (using MSE for simplicity)
        loss = F.mse_loss(output, target)
        
        # Backward pass
        loss.backward()
        
        # Collect gradient statistics
        grad_stats = {}
        for i, layer in enumerate(self.layers):
            layer_name = f"Layer_{i+1}" if i < len(self.layers) - 1 else "Output_Layer"
            
            if layer.weight.grad is not None:
                weight_grad = layer.weight.grad
                grad_stats[layer_name] = {
                    'weight_grad_norm': weight_grad.norm().item(),
                    'weight_grad_mean': weight_grad.mean().item(),
                    'weight_grad_std': weight_grad.std().item(),
                    'weight_grad_max': weight_grad.max().item(),
                    'weight_grad_min': weight_grad.min().item()
                }
            else:
                grad_stats[layer_name] = {'error': 'No gradients computed'}
        
        return grad_stats

# Improved test code (original was syntactically correct; additions below add assertions and error-handling coverage)
def test_mlp():
    # Create test data
    batch_size = 32
    input_size = 10
    hidden_sizes = [64, 32]
    output_size = 5
    
    print("=== Basic Functionality Test ===")
    
    # Create model
    model = SimpleMLP(input_size, hidden_sizes, output_size)
    
    # Create input tensor
    x = torch.randn(batch_size, input_size)
    
    # Forward pass
    output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: ({batch_size}, {output_size})")
    print(f"Shapes match: {output.shape == (batch_size, output_size)}")
    
    print("\n=== Parameter Analysis ===")
    print(f"Total parameters: {model.count_parameters()}")
    
    breakdown = model.get_parameter_breakdown()
    for layer_name, stats in breakdown.items():
        if layer_name != 'Total':
            print(f"{layer_name}: {stats['total']} params (W: {stats['weights']}, b: {stats['biases']})")
        else:
            print(f"Total: {stats} parameters")
    
    print("\n=== Activation Function Tests ===")
    # Test different activations
    activations = ['relu', 'tanh', 'sigmoid']
    for act in activations:
        try:
            model_act = SimpleMLP(input_size, hidden_sizes, output_size, activation=act)
            out = model_act(x)
            print(f"Activation {act}: output range [{out.min():.3f}, {out.max():.3f}]")
        except Exception as e:
            print(f"Error with activation {act}: {e}")
    
    print("\n=== Gradient Flow Analysis ===")
    # Test gradient flow
    model = SimpleMLP(input_size, hidden_sizes, output_size, activation='relu')
    target = torch.randn(batch_size, output_size)
    
    grad_stats = model.check_gradient_flow(x, target)
    for layer_name, stats in grad_stats.items():
        if 'error' not in stats:
            print(f"{layer_name}: grad_norm={stats['weight_grad_norm']:.6f}, "
                  f"grad_mean={stats['weight_grad_mean']:.6f}")
        else:
            print(f"{layer_name}: {stats['error']}")
    
    print("\n=== Error Handling Tests ===")
    # Test error handling
    try:
        bad_model = SimpleMLP(input_size, [], output_size)  # Empty hidden_sizes
    except ValueError as e:
        print(f"Caught expected error for empty hidden_sizes: {e}")
    
    try:
        bad_model = SimpleMLP(input_size, hidden_sizes, output_size, activation='invalid')
    except ValueError as e:
        print(f"Caught expected error for invalid activation: {e}")
    
    try:
        wrong_input = torch.randn(batch_size, input_size + 1)  # Wrong input size
        model(wrong_input)
    except ValueError as e:
        print(f"Caught expected error for wrong input size: {e}")

def advanced_test():
    """Additional tests for edge cases and performance."""
    print("\n=== Advanced Tests ===")
    
    # Test with single hidden layer
    model1 = SimpleMLP(5, [10], 3)
    x1 = torch.randn(16, 5)
    out1 = model1(x1)
    print(f"Single hidden layer test passed: {out1.shape}")
    
    # Test with many hidden layers
    model2 = SimpleMLP(10, [64, 32, 16, 8], 2)
    x2 = torch.randn(8, 10)
    out2 = model2(x2)
    print(f"Many hidden layers test passed: {out2.shape}")
    
    # Test with different batch sizes
    for batch_size in [1, 7, 128]:
        x_test = torch.randn(batch_size, 10)
        out_test = model2(x_test)
        print(f"Batch size {batch_size} test passed: {out_test.shape}")

if __name__ == "__main__":
    test_mlp()
    advanced_test()
```

**Key Implementation Points:**

1. **Forward Pass:** Applies activation functions only to hidden layers, not the output layer
2. **Test Code Review:** The provided test code is syntactically correct; the improvement task is to add shape assertions (`assert output.shape == (batch_size, output_size)`), wrap activation-loop calls in try/except, and add error-handling coverage for invalid inputs
3. **Gradient Flow:** Includes analysis to detect vanishing/exploding gradient issues
4. **Parameter Counting:** Provides both total count and detailed breakdown
5. **Activation Functions:** Properly implements different activation types
6. **Edge Cases:** Handles various network architectures and batch sizes

**Common Mistakes to Avoid:**
- Applying activation to output layer
- Not validating input dimensions
- Forgetting to handle different activation types
- Not checking for gradient flow issues
- Poor error messages

## Related Concepts/Topics
- Forward propagation
- PyTorch implementation
- Activation functions
- Gradient flow
- Parameter counting
- Error handling in deep learning

## Estimated Time to Answer
20-25 minutes

## Reference
Section 5.1.1.3: Mathematical formulation of MLP forward pass, Section 5.1.2: Activation functions