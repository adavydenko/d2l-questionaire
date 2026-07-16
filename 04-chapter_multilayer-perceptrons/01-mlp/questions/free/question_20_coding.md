# Question 20: Debugging Activation Function Issues

**Question Type:** Coding Debug/Fix  
**Difficulty Level:** Medium-Hard  
**Learning Objective:** Test ability to identify and fix practical issues with activation functions in neural networks

## Question

**Scenario:** A student implemented a custom MLP class but is experiencing several issues during training. The code below contains multiple bugs and problematic design choices related to activation functions.

**Your Tasks:**
1. **Identify all bugs and issues** in the code
2. **Fix the implementation** to work correctly
3. **Add monitoring** to detect common activation function problems
4. **Optimize the implementation** for better performance

**Given Buggy Code:**

```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

class BuggyMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim):
        super(BuggyMLP, self).__init__()
        self.layers = []
        
        # Create layers
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layer = nn.Linear(prev_dim, hidden_dim)
            self.layers.append(layer)
            prev_dim = hidden_dim
        
        # Output layer
        self.output_layer = nn.Linear(prev_dim, output_dim)
        
        # Initialize weights badly
        for layer in self.layers:
            nn.init.normal_(layer.weight, mean=0, std=10)  # Too large!
            nn.init.constant_(layer.bias, 1.0)  # Non-zero bias
    
    def custom_relu(self, x):
        # Buggy ReLU implementation
        return torch.max(x, 0)  # Wrong usage of max
    
    def custom_sigmoid(self, x):
        # Numerically unstable sigmoid
        return 1 / (1 + torch.exp(-x))
    
    def forward(self, x):
        # Apply layers with wrong activation pattern
        for layer in self.layers:
            x = layer(x)
            x = self.custom_sigmoid(x)  # Always sigmoid, even for hidden layers
        
        # Output layer with activation (wrong!)
        x = self.output_layer(x)
        x = self.custom_relu(x)  # ReLU on output
        
        return x
    
    def train_model(self, X, y, epochs=100, lr=0.01):
        optimizer = torch.optim.SGD(self.parameters(), lr=lr)
        losses = []
        
        for epoch in range(epochs):
            # Forward pass
            outputs = self.forward(X)
            
            # Compute loss (wrong loss function for classification)
            loss = torch.mean((outputs - y)**2)  # MSE for classification
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            losses.append(loss.item())
            
            # Print every 20 epochs
            if epoch % 20 == 0:
                print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
        
        return losses

# Test function with issues
def test_buggy_model():
    # Create synthetic data
    torch.manual_seed(42)
    X = torch.randn(100, 10)
    y = torch.randint(0, 3, (100, 1)).float()  # Classification target
    
    # Create model
    model = BuggyMLP(input_dim=10, hidden_dims=[64, 32], output_dim=3)
    
    # Train model
    losses = model.train_model(X, y, epochs=50)
    
    # Plot losses
    plt.plot(losses)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.show()
    
    # Test forward pass
    with torch.no_grad():
        outputs = model(X)
        print(f"Output shape: {outputs.shape}")
        print(f"Output range: [{outputs.min():.3f}, {outputs.max():.3f}]")

if __name__ == "__main__":
    test_buggy_model()
```

**What would happen if you run this code? Identify specific problems and provide solutions.**

## Expected Answer

**Issues Identified:**

1. **ModuleList Bug:** `self.layers` is a regular list, not `nn.ModuleList`, so parameters won't be registered
2. **Weight Initialization:** Standard deviation of 10 is too large, causing unstable training
3. **Bias Initialization:** Non-zero bias initialization can cause issues
4. **Buggy ReLU:** `torch.max(x, 0)` should be `torch.max(x, torch.zeros_like(x))` or use `F.relu`
5. **Unstable Sigmoid:** Can cause overflow for large negative values
6. **Wrong Activation Pattern:** Using sigmoid for all hidden layers (vanishing gradients)
7. **Output Layer Activation:** Applying ReLU to output layer for classification
8. **Wrong Loss Function:** Using MSE for classification instead of CrossEntropyLoss
9. **Target Format:** Classification targets should be integers, not float
10. **No Gradient Monitoring:** No way to detect vanishing/exploding gradients

**Fixed Implementation:**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

class ImprovedMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, activation='relu', dropout_rate=0.0):
        super(ImprovedMLP, self).__init__()
        
        # Use ModuleList to properly register parameters
        self.layers = nn.ModuleList()
        self.activation_name = activation
        self.dropout_rate = dropout_rate
        
        # Create layers
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layer = nn.Linear(prev_dim, hidden_dim)
            self.layers.append(layer)
            prev_dim = hidden_dim
        
        # Output layer
        self.output_layer = nn.Linear(prev_dim, output_dim)
        
        # Proper weight initialization
        self._initialize_weights()
        
        # Get activation function
        self.activation_fn = self._get_activation_function()
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else None
        
        # Monitoring
        self.activation_stats = defaultdict(list)
        self.gradient_stats = defaultdict(list)
    
    def _initialize_weights(self):
        """Proper weight initialization based on activation function."""
        for layer in self.layers:
            if self.activation_name == 'relu':
                # He initialization for ReLU
                nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
            elif self.activation_name in ['tanh', 'sigmoid']:
                # Xavier initialization for tanh/sigmoid
                nn.init.xavier_normal_(layer.weight)
            
            # Initialize biases to zero
            nn.init.zeros_(layer.bias)
        
        # Output layer initialization
        nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)
    
    def _get_activation_function(self):
        """Get the appropriate activation function."""
        if self.activation_name == 'relu':
            return F.relu
        elif self.activation_name == 'tanh':
            return torch.tanh
        elif self.activation_name == 'sigmoid':
            return self._stable_sigmoid
        elif self.activation_name == 'leaky_relu':
            return lambda x: F.leaky_relu(x, negative_slope=0.01)
        else:
            raise ValueError(f"Unsupported activation: {self.activation_name}")
    
    def _stable_sigmoid(self, x):
        """Numerically stable sigmoid implementation."""
        # Prevent overflow by clamping input
        x_clamped = torch.clamp(x, min=-500, max=500)
        return torch.sigmoid(x_clamped)
    
    def forward(self, x, monitor_activations=False):
        """Forward pass with optional activation monitoring."""
        activations = [] if monitor_activations else None
        
        # Forward through hidden layers
        for i, layer in enumerate(self.layers):
            x = layer(x)
            
            # Monitor pre-activation if requested
            if monitor_activations:
                self._record_activation_stats(f"layer_{i}_pre", x)
            
            # Apply activation function
            x = self.activation_fn(x)
            
            # Monitor post-activation if requested
            if monitor_activations:
                self._record_activation_stats(f"layer_{i}_post", x)
                activations.append(x.clone().detach())
            
            # Apply dropout if training
            if self.dropout is not None and self.training:
                x = self.dropout(x)
        
        # Output layer (no activation for classification)
        x = self.output_layer(x)
        
        if monitor_activations:
            return x, activations
        return x
    
    def _record_activation_stats(self, layer_name, activations):
        """Record activation statistics for monitoring."""
        with torch.no_grad():
            stats = {
                'mean': activations.mean().item(),
                'std': activations.std().item(),
                'min': activations.min().item(),
                'max': activations.max().item(),
                'zero_fraction': (activations == 0).float().mean().item(),
                'saturated_positive': (activations > 0.99).float().mean().item() if self.activation_name == 'sigmoid' else 0,
                'saturated_negative': (activations < -0.99).float().mean().item() if self.activation_name == 'tanh' else 0
            }
            self.activation_stats[layer_name].append(stats)
    
    def monitor_gradients(self):
        """Monitor gradient statistics after backward pass."""
        gradient_stats = {}
        
        for i, layer in enumerate(self.layers):
            if layer.weight.grad is not None:
                grad = layer.weight.grad
                layer_name = f"layer_{i}"
                gradient_stats[layer_name] = {
                    'norm': grad.norm().item(),
                    'mean': grad.mean().item(),
                    'std': grad.std().item(),
                    'max': grad.max().item(),
                    'min': grad.min().item()
                }
                self.gradient_stats[layer_name].append(gradient_stats[layer_name])
        
        # Output layer gradients
        if self.output_layer.weight.grad is not None:
            grad = self.output_layer.weight.grad
            gradient_stats['output'] = {
                'norm': grad.norm().item(),
                'mean': grad.mean().item(),
                'std': grad.std().item()
            }
            self.gradient_stats['output'].append(gradient_stats['output'])
        
        return gradient_stats
    
    def check_for_issues(self):
        """Check for common training issues."""
        issues = []
        
        # Check for dead neurons (ReLU)
        if self.activation_name == 'relu':
            for layer_name, stats_list in self.activation_stats.items():
                if 'post' in layer_name and stats_list:
                    latest_stats = stats_list[-1]
                    if latest_stats['zero_fraction'] > 0.5:
                        issues.append(f"Dead neurons in {layer_name}: {latest_stats['zero_fraction']:.2%} zeros")
        
        # Check for vanishing gradients
        for layer_name, grad_list in self.gradient_stats.items():
            if grad_list:
                latest_grad = grad_list[-1]
                if latest_grad['norm'] < 1e-6:
                    issues.append(f"Vanishing gradients in {layer_name}: norm = {latest_grad['norm']:.2e}")
                elif latest_grad['norm'] > 100:
                    issues.append(f"Exploding gradients in {layer_name}: norm = {latest_grad['norm']:.2e}")
        
        # Check for activation saturation
        for layer_name, stats_list in self.activation_stats.items():
            if stats_list:
                latest_stats = stats_list[-1]
                if latest_stats['saturated_positive'] > 0.9:
                    issues.append(f"Activation saturation in {layer_name}: {latest_stats['saturated_positive']:.2%} saturated")
        
        return issues
    
    def train_model(self, X, y, epochs=100, lr=0.01, task_type='classification'):
        """Improved training loop with monitoring."""
        # Set up optimizer and loss function
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)  # Adam instead of SGD
        
        if task_type == 'classification':
            # Use CrossEntropyLoss for classification
            criterion = nn.CrossEntropyLoss()
            # Convert targets to long integers
            if y.dtype != torch.long:
                y = y.long().squeeze()
        else:
            criterion = nn.MSELoss()
        
        losses = []
        
        for epoch in range(epochs):
            self.train()  # Set to training mode
            
            # Forward pass with monitoring every 10 epochs
            monitor = (epoch % 10 == 0)
            forward_result = self.forward(X, monitor_activations=monitor)
            
            # Unpack tuple when monitoring is active
            if monitor:
                outputs, _ = forward_result
            else:
                outputs = forward_result
            
            # Compute loss
            loss = criterion(outputs, y)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Monitor gradients
            if monitor:
                grad_stats = self.monitor_gradients()
                
                # Check for issues
                issues = self.check_for_issues()
                if issues and epoch % 20 == 0:  # Print issues every 20 epochs
                    print(f"Epoch {epoch} - Issues detected:")
                    for issue in issues:
                        print(f"  - {issue}")
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            losses.append(loss.item())
            
            # Print progress
            if epoch % 20 == 0:
                self.eval()  # Set to evaluation mode
                with torch.no_grad():
                    eval_outputs = self.forward(X)
                    if task_type == 'classification':
                        predicted = torch.argmax(eval_outputs, dim=1)
                        accuracy = (predicted == y).float().mean().item()
                        print(f"Epoch {epoch}, Loss: {loss.item():.4f}, Accuracy: {accuracy:.3f}")
                    else:
                        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
        
        return losses
    
    def plot_training_stats(self):
        """Plot activation and gradient statistics."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Plot activation statistics
        ax1 = axes[0, 0]
        for layer_name, stats_list in self.activation_stats.items():
            if 'post' in layer_name:  # Only post-activation stats
                means = [s['mean'] for s in stats_list]
                ax1.plot(means, label=layer_name)
        ax1.set_title('Activation Means Over Time')
        ax1.set_xlabel('Monitoring Step')
        ax1.set_ylabel('Mean Activation')
        ax1.legend()
        
        # Plot zero fractions (for ReLU)
        ax2 = axes[0, 1]
        for layer_name, stats_list in self.activation_stats.items():
            if 'post' in layer_name and self.activation_name == 'relu':
                zero_fractions = [s['zero_fraction'] for s in stats_list]
                ax2.plot(zero_fractions, label=layer_name)
        ax2.set_title('Zero Fraction (Dead Neurons)')
        ax2.set_xlabel('Monitoring Step')
        ax2.set_ylabel('Fraction of Zero Activations')
        ax2.legend()
        
        # Plot gradient norms
        ax3 = axes[1, 0]
        for layer_name, grad_list in self.gradient_stats.items():
            norms = [g['norm'] for g in grad_list]
            ax3.plot(norms, label=layer_name)
        ax3.set_title('Gradient Norms Over Time')
        ax3.set_xlabel('Monitoring Step')
        ax3.set_ylabel('Gradient Norm')
        ax3.set_yscale('log')
        ax3.legend()
        
        # Plot activation ranges
        ax4 = axes[1, 1]
        for layer_name, stats_list in self.activation_stats.items():
            if 'post' in layer_name:
                ranges = [s['max'] - s['min'] for s in stats_list]
                ax4.plot(ranges, label=layer_name)
        ax4.set_title('Activation Ranges')
        ax4.set_xlabel('Monitoring Step')
        ax4.set_ylabel('Activation Range')
        ax4.legend()
        
        plt.tight_layout()
        plt.show()

# Fixed test function
def test_improved_model():
    print("=== Testing Improved Model ===")
    
    # Create synthetic classification data
    torch.manual_seed(42)
    X = torch.randn(200, 10)
    y = torch.randint(0, 3, (200,))  # Proper classification targets
    
    print("\n=== Testing Different Activations ===")
    activations = ['relu', 'tanh', 'sigmoid']
    
    for activation in activations:
        print(f"\nTesting with {activation} activation:")
        
        # Create model
        model = ImprovedMLP(input_dim=10, hidden_dims=[64, 32], 
                           output_dim=3, activation=activation)
        
        # Train model
        losses = model.train_model(X, y, epochs=100, lr=0.001)
        
        # Test final performance
        model.eval()
        with torch.no_grad():
            outputs = model(X)
            predicted = torch.argmax(outputs, dim=1)
            accuracy = (predicted == y).float().mean().item()
            print(f"Final accuracy: {accuracy:.3f}")
        
        # Check for training issues
        final_issues = model.check_for_issues()
        if final_issues:
            print("Final issues detected:")
            for issue in final_issues:
                print(f"  - {issue}")
        else:
            print("No training issues detected!")
    
    # Demonstrate monitoring capabilities
    print("\n=== Detailed Analysis with ReLU ===")
    model_relu = ImprovedMLP(input_dim=10, hidden_dims=[128, 64, 32], 
                            output_dim=3, activation='relu')
    losses = model_relu.train_model(X, y, epochs=50, lr=0.001)
    
    # Plot training statistics
    model_relu.plot_training_stats()

if __name__ == "__main__":
    test_improved_model()
```

**Key Improvements Made:**

1. **Fixed ModuleList:** Properly register parameters
2. **Proper Initialization:** He/Xavier initialization based on activation
3. **Stable Activations:** Numerically stable implementations
4. **Correct Loss Function:** CrossEntropyLoss for classification
5. **Gradient Monitoring:** Track gradient flow and detect issues
6. **Activation Monitoring:** Monitor dead neurons and saturation
7. **Better Optimizer:** Adam instead of SGD
8. **Gradient Clipping:** Prevent exploding gradients
9. **Dropout Support:** Optional regularization
10. **Comprehensive Testing:** Multiple activation functions and monitoring

**What Would Happen with Original Code:**
- Parameters wouldn't be registered (no training)
- Poor initialization would cause unstable training
- Vanishing gradients with sigmoid activations
- Wrong loss function would prevent proper classification learning
- No way to detect or debug training issues

## Related Concepts/Topics
- Debugging neural networks
- Activation function implementation
- Weight initialization
- Gradient flow monitoring
- PyTorch best practices
- Training stability

## Estimated Time to Answer
25-30 minutes

## Reference
Sections 5.1.2: Activation functions and their properties, practical implementation considerations