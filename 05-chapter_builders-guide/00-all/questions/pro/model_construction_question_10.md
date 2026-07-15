# Model Construction - Question 10

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science
**Author:** Course Staff

---

**Question Type:** Hands-on Implementation  
**Difficulty Level:** Coding Exercise  
**Learning Objective:** Implement a complete custom module with nested components and advanced features  
**Estimated Time:** 25 minutes  
**Related Concepts:** Complete module implementation, parameter management, forward propagation, module composition

**Question Text:**  
Implement a `DynamicMLP` class that creates a multi-layer perceptron with the following requirements:

1. **Dynamic Architecture:** Accept a list of layer sizes and create the network accordingly
2. **Configurable Activation:** Support different activation functions per layer
3. **Dropout and Batch Normalization:** Optional dropout and batch normalization after each hidden layer
4. **Skip Connections:** Add residual connections when input and output dimensions match
5. **Parameter Initialization:** Custom weight initialization using Xavier/He initialization
6. **Training/Evaluation Modes:** Proper handling of dropout and batch normalization states

**Additional Requirements:**
- Include comprehensive docstrings
- Implement `__repr__` for model inspection
- Add a method to count total parameters
- Include input validation and error handling

**Starter Code:**
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Union

class DynamicMLP(nn.Module):
    """
    A dynamic Multi-Layer Perceptron with configurable architecture and features.
    
    # Your implementation here
    """
    
    def __init__(self, 
                 layer_sizes: List[int],
                 activations: Union[str, List[str]] = 'relu',
                 use_batch_norm: bool = True,
                 dropout_rate: float = 0.1,
                 use_skip_connections: bool = True):
        # Your implementation here
        pass
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Your implementation here
        pass
    
    def count_parameters(self) -> int:
        # Your implementation here
        pass
    
    def __repr__(self) -> str:
        # Your implementation here
        pass

# Test your implementation
if __name__ == "__main__":
    # Create a model
    model = DynamicMLP([784, 512, 256, 128, 10], 
                       activations=['relu', 'relu', 'tanh', None],
                       use_batch_norm=True,
                       dropout_rate=0.2)
    
    # Test forward pass
    x = torch.randn(32, 784)
    output = model(x)
    print(f"Output shape: {output.shape}")
    print(f"Total parameters: {model.count_parameters()}")
    print(model)
```

---

> **Instructor answer key — do not distribute to students.**

**Complete Solution:**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Union

class DynamicMLP(nn.Module):
    """
    A dynamic Multi-Layer Perceptron with configurable architecture and features.
    
    Args:
        layer_sizes: List of integers specifying the size of each layer
        activations: Single activation name or list of activation names for each layer
        use_batch_norm: Whether to use batch normalization after hidden layers
        dropout_rate: Dropout probability (0.0 to disable)
        use_skip_connections: Whether to add residual connections when dimensions match
    """
    
    def __init__(self, 
                 layer_sizes: List[int],
                 activations: Union[str, List[str]] = 'relu',
                 use_batch_norm: bool = True,
                 dropout_rate: float = 0.1,
                 use_skip_connections: bool = True):
        super().__init__()
        
        # Input validation
        if len(layer_sizes) < 2:
            raise ValueError("At least 2 layer sizes required (input and output)")
        if not all(isinstance(size, int) and size > 0 for size in layer_sizes):
            raise ValueError("All layer sizes must be positive integers")
        if not 0.0 <= dropout_rate <= 1.0:
            raise ValueError("Dropout rate must be between 0.0 and 1.0")
        
        self.layer_sizes = layer_sizes
        self.use_batch_norm = use_batch_norm
        self.dropout_rate = dropout_rate
        self.use_skip_connections = use_skip_connections
        
        # Process activations
        if isinstance(activations, str):
            self.activations = [activations] * (len(layer_sizes) - 2) + [None]
        else:
            if len(activations) != len(layer_sizes) - 1:
                raise ValueError("Number of activations must match number of layers - 1")
            self.activations = activations
        
        # Build the network
        self.layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.activation_modules = nn.ModuleList()
        
        for i in range(len(layer_sizes) - 1):
            # Linear layer
            linear = nn.Linear(layer_sizes[i], layer_sizes[i + 1])
            self.layers.append(linear)
            
            # Batch normalization (only for hidden layers)
            if use_batch_norm and i < len(layer_sizes) - 2:
                self.batch_norms.append(nn.BatchNorm1d(layer_sizes[i + 1]))
            else:
                self.batch_norms.append(nn.Identity())
            
            # Dropout (only for hidden layers)
            if dropout_rate > 0.0 and i < len(layer_sizes) - 2:
                self.dropouts.append(nn.Dropout(dropout_rate))
            else:
                self.dropouts.append(nn.Identity())
            
            # Pre-construct activation modules (Identity acts as no-op for None)
            act_name = self.activations[i] if i < len(self.activations) else None
            self.activation_modules.append(self._build_activation(act_name))
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Xavier/He initialization based on activation."""
        for i, layer in enumerate(self.layers):
            activation = self.activations[i] if i < len(self.activations) else None
            
            if activation in ['relu', 'leaky_relu']:
                # He initialization for ReLU-based activations
                nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
            else:
                # Xavier initialization for other activations
                nn.init.xavier_normal_(layer.weight)
            
            # Initialize bias to small positive values
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0.01)
    
    def _build_activation(self, name: Optional[str]) -> nn.Module:
        """Build and return an activation module by name. Called once during __init__."""
        if name is None:
            return nn.Identity()
        
        activation_map = {
            'relu': nn.ReLU(),
            'leaky_relu': nn.LeakyReLU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid(),
            'gelu': nn.GELU(),
            'swish': nn.SiLU()
        }
        
        if name.lower() not in activation_map:
            raise ValueError(f"Unsupported activation: {name}")
        
        return activation_map[name.lower()]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        if x.dim() != 2:
            raise ValueError(f"Expected 2D input, got {x.dim()}D")
        if x.size(1) != self.layer_sizes[0]:
            raise ValueError(f"Expected input size {self.layer_sizes[0]}, got {x.size(1)}")
        
        for i, layer in enumerate(self.layers):
            # Store input for potential skip connection
            layer_input = x
            
            # Linear transformation
            x = layer(x)
            
            # Skip connection (if dimensions match and not the last layer)
            if (self.use_skip_connections and 
                i < len(self.layers) - 1 and 
                layer_input.size(1) == x.size(1)):
                x = x + layer_input
            
            # Batch normalization (nn.Identity() when disabled)
            x = self.batch_norms[i](x)
            
            # Activation function (nn.Identity() when activation is None)
            x = self.activation_modules[i](x)
            
            # Dropout (nn.Identity() when disabled)
            x = self.dropouts[i](x)
        
        return x
    
    def count_parameters(self) -> int:
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def __repr__(self) -> str:
        """String representation of the model."""
        lines = [f"DynamicMLP("]
        lines.append(f"  layer_sizes={self.layer_sizes},")
        lines.append(f"  activations={self.activations},")
        lines.append(f"  use_batch_norm={self.use_batch_norm},")
        lines.append(f"  dropout_rate={self.dropout_rate},")
        lines.append(f"  use_skip_connections={self.use_skip_connections},")
        lines.append(f"  total_parameters={self.count_parameters():,}")
        lines.append(")")
        return "\n".join(lines)

# Test implementation
if __name__ == "__main__":
    # Create a model
    model = DynamicMLP([784, 512, 256, 128, 10], 
                       activations=['relu', 'relu', 'tanh', None],
                       use_batch_norm=True,
                       dropout_rate=0.2)
    
    # Test forward pass
    x = torch.randn(32, 784)
    output = model(x)
    print(f"Output shape: {output.shape}")
    print(f"Total parameters: {model.count_parameters():,}")
    print(model)
    
    # Test training/eval modes
    model.train()
    train_output = model(x)
    model.eval()
    eval_output = model(x)
    
    print(f"Training mode output mean: {train_output.mean().item():.4f}")
    print(f"Evaluation mode output mean: {eval_output.mean().item():.4f}")
```

**Detailed Explanation:**  
This implementation demonstrates mastery of PyTorch module construction principles. Key features include: comprehensive input validation with meaningful error messages, flexible architecture specification with proper parameter management, correct handling of training/evaluation states for dropout and batch normalization, strategic use of skip connections to improve gradient flow, and proper weight initialization based on activation functions. Activation modules are pre-constructed once in `__init__` and stored in a `ModuleList` (`self.activation_modules`), so `forward()` simply calls the already-registered modules - this avoids creating throwaway objects on every pass and ensures activations are visible to `state_dict()`, `parameters()`, and `.to(device)`. Layers with no activation or with disabled batch norm/dropout use `nn.Identity()` as a no-op placeholder, keeping the forward loop uniform. The code showcases advanced PyTorch patterns like `ModuleList` for dynamic architectures, proper parameter registration, and state management.

---

## Summary

These questions comprehensively cover the 'Model Construction' chapter with appropriate difficulty progression:

- **Foundational (1-3):** Core concepts and basic understanding
- **Application (4-7):** Practical implementation and problem-solving
- **Synthesis/Analysis (8-9):** Advanced architectural decisions and optimization
- **Coding Exercise (10):** Complete hands-on implementation

Each question targets specific learning objectives while building upon previous concepts, ensuring students develop both theoretical understanding and practical skills in PyTorch model construction.
