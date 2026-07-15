# Question 10: Practical Implementation of Initialization Methods

## Question Details
- **Question Type:** Coding Exercise
- **Difficulty Level:** Medium to Hard (Practical Implementation)
- **Learning Objective:** Test practical implementation skills and understanding of initialization effects
- **Estimated Time:** 60-90 minutes
- **Related Concepts:** PyTorch implementation, initialization methods, gradient monitoring, practical debugging

**Scope note:** Advanced synthesis question spanning three coding sub-parts (fix, monitor, compare) that draw on practical PyTorch skills and debugging knowledge beyond the scope of a single chapter. Intended as bonus/project work or a lab assignment rather than a timed exam item. Part C *(Experimental Comparison)* is marked **(optional bonus)** and may be omitted in time-limited settings; Parts A and B alone still require 40–60 minutes.

## Question Text

You are given a PyTorch implementation of a deep neural network that is experiencing training difficulties. Your task is to implement proper initialization and add monitoring capabilities to diagnose and fix the issues.

### Part A: Fix the Broken Implementation

**Given Code (Broken):**
```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

class BrokenDeepNet(nn.Module):
    def __init__(self, input_size=784, hidden_sizes=[512, 256, 128, 64], num_classes=10):
        super().__init__()
        
        # Build layers
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            linear = nn.Linear(prev_size, hidden_size)
            # BAD INITIALIZATION - all weights set to 1.0
            nn.init.constant_(linear.weight, 1.0)
            nn.init.constant_(linear.bias, 0.0)
            
            layers.append(linear)
            layers.append(nn.Sigmoid())  # Bad choice for deep networks
            prev_size = hidden_size
        
        # Output layer
        output_layer = nn.Linear(prev_size, num_classes)
        nn.init.constant_(output_layer.weight, 1.0)
        nn.init.constant_(output_layer.bias, 0.0)
        layers.append(output_layer)
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

# Training setup (also problematic)
model = BrokenDeepNet()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)  # Learning rate too high

# Sample training loop
def train_step(model, data, target):
    optimizer.zero_grad()
    output = model(data)
    loss = criterion(output, target)
    loss.backward()
    optimizer.step()
    return loss.item()
```

**Your Tasks:**

1. **Fix the initialization** using appropriate methods (Xavier for sigmoid, He for ReLU if you change activations)
2. **Choose better activation functions** and justify your choice
3. **Implement gradient monitoring** to track gradient norms during training
4. **Add gradient clipping** to prevent exploding gradients
5. **Adjust the learning rate** to a more appropriate value
6. **Create a comparison function** that shows the difference between the broken and fixed versions

### Part B: Analysis and Monitoring

Implement a monitoring system that tracks:
- Gradient norms per layer
- Weight magnitudes per layer  
- Activation statistics (mean, std, percentage of dead neurons for ReLU)
- Loss progression

### Part C: Experimental Comparison (optional bonus)

Write code to compare the training behavior of:
1. Original broken implementation
2. Your fixed implementation
3. Fixed implementation without gradient clipping
4. Fixed implementation with different initialization methods

## Correct Answer

### Part A: Fixed Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

class FixedDeepNet(nn.Module):
    def __init__(self, input_size=784, hidden_sizes=[512, 256, 128, 64], 
                 num_classes=10, activation='relu', use_batch_norm=False):
        super().__init__()
        
        self.use_batch_norm = use_batch_norm
        self.activation_name = activation
        
        # Build layers
        self.layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if use_batch_norm else None
        
        prev_size = input_size
        
        for i, hidden_size in enumerate(hidden_sizes):
            # Linear layer
            linear = nn.Linear(prev_size, hidden_size)
            
            # PROPER INITIALIZATION
            if activation == 'relu':
                # He initialization for ReLU
                nn.init.kaiming_normal_(linear.weight, mode='fan_in', nonlinearity='relu')
            elif activation == 'sigmoid' or activation == 'tanh':
                # Xavier initialization for sigmoid/tanh
                nn.init.xavier_normal_(linear.weight)
            
            # Bias initialization
            nn.init.zeros_(linear.bias)
            
            self.layers.append(linear)
            
            # Batch normalization (optional)
            if use_batch_norm:
                self.batch_norms.append(nn.BatchNorm1d(hidden_size))
            
            prev_size = hidden_size
        
        # Output layer - use Xavier initialization
        self.output_layer = nn.Linear(prev_size, num_classes)
        nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)
        
        # Activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        else:
            raise ValueError(f"Unknown activation: {activation}")
    
    def forward(self, x):
        # Hidden layers
        for i, layer in enumerate(self.layers):
            x = layer(x)
            
            if self.use_batch_norm and self.batch_norms:
                x = self.batch_norms[i](x)
            
            x = self.activation(x)
        
        # Output layer (no activation - will be handled by loss function)
        x = self.output_layer(x)
        return x

class GradientMonitor:
    def __init__(self, model):
        self.model = model
        self.grad_norms = defaultdict(list)
        self.weight_norms = defaultdict(list)
        self.activation_stats = defaultdict(list)
        
    def monitor_gradients(self):
        """Monitor gradient norms for each layer"""
        total_norm = 0
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                self.grad_norms[name].append(param_norm.item())
                total_norm += param_norm.item() ** 2
        
        total_norm = total_norm ** (1. / 2)
        self.grad_norms['total'].append(total_norm)
        return total_norm
    
    def monitor_weights(self):
        """Monitor weight magnitudes"""
        for name, param in self.model.named_parameters():
            weight_norm = param.data.norm(2)
            self.weight_norms[name].append(weight_norm.item())
    
    def monitor_activations(self, model, x):
        """Monitor activation statistics"""
        if not hasattr(self, 'hooks'):
            self.hooks = []
            self.activation_values = {}
            
            def hook_fn(name):
                def hook(module, input, output):
                    if isinstance(output, torch.Tensor):
                        self.activation_values[name] = output.detach()
                return hook
            
            # Register hooks for each layer
            for name, module in model.named_modules():
                if isinstance(module, (nn.ReLU, nn.Sigmoid, nn.Tanh)):
                    hook = module.register_forward_hook(hook_fn(name))
                    self.hooks.append(hook)
        
        # Forward pass to trigger hooks
        with torch.no_grad():
            _ = model(x)
        
        # Analyze activations
        for name, activations in self.activation_values.items():
            mean_val = activations.mean().item()
            std_val = activations.std().item()
            
            # For ReLU, calculate percentage of dead neurons
            if 'relu' in name.lower():
                dead_neurons = (activations == 0).float().mean().item()
                self.activation_stats[f'{name}_dead_ratio'].append(dead_neurons)
            
            self.activation_stats[f'{name}_mean'].append(mean_val)
            self.activation_stats[f'{name}_std'].append(std_val)
    
    def plot_monitoring_results(self):
        """Plot monitoring results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot gradient norms
        axes[0, 0].plot(self.grad_norms['total'])
        axes[0, 0].set_title('Total Gradient Norm Over Time')
        axes[0, 0].set_xlabel('Training Step')
        axes[0, 0].set_ylabel('Gradient Norm')
        axes[0, 0].set_yscale('log')
        
        # Plot individual layer gradient norms
        axes[0, 1].set_title('Layer-wise Gradient Norms')
        for name, norms in self.grad_norms.items():
            if 'weight' in name and len(norms) > 0:
                axes[0, 1].plot(norms, label=name[:20])
        axes[0, 1].set_xlabel('Training Step')
        axes[0, 1].set_ylabel('Gradient Norm')
        axes[0, 1].set_yscale('log')
        axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Plot weight norms
        axes[1, 0].set_title('Weight Magnitudes')
        for name, norms in self.weight_norms.items():
            if 'weight' in name and len(norms) > 0:
                axes[1, 0].plot(norms, label=name[:20])
        axes[1, 0].set_xlabel('Training Step')
        axes[1, 0].set_ylabel('Weight Norm')
        axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Plot activation statistics
        axes[1, 1].set_title('Dead Neuron Ratios (ReLU)')
        for name, ratios in self.activation_stats.items():
            if 'dead_ratio' in name and len(ratios) > 0:
                axes[1, 1].plot(ratios, label=name[:20])
        axes[1, 1].set_xlabel('Training Step')
        axes[1, 1].set_ylabel('Dead Neuron Ratio')
        axes[1, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        plt.show()

def train_with_monitoring(model, train_loader, epochs=5, lr=0.01, 
                         use_gradient_clipping=True, clip_value=1.0):
    """Training function with gradient monitoring"""
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # Better optimizer
    
    monitor = GradientMonitor(model)
    loss_history = []
    
    model.train()
    
    for epoch in range(epochs):
        epoch_losses = []
        
        for batch_idx, (data, target) in enumerate(train_loader):
            # Flatten the input for fully connected layers
            data = data.view(data.size(0), -1)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            
            # Monitor gradients before clipping
            grad_norm = monitor.monitor_gradients()
            monitor.monitor_weights()
            
            # Gradient clipping
            if use_gradient_clipping:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
            
            optimizer.step()
            
            epoch_losses.append(loss.item())
            
            # Monitor activations periodically
            if batch_idx % 50 == 0:
                monitor.monitor_activations(model, data)
            
            if batch_idx % 100 == 0:
                print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.6f}, '
                      f'Grad Norm: {grad_norm:.6f}')
        
        avg_loss = np.mean(epoch_losses)
        loss_history.append(avg_loss)
        print(f'Epoch {epoch} completed. Average Loss: {avg_loss:.6f}')
    
    return model, monitor, loss_history

# Example usage and comparison
def compare_implementations():
    """Compare different implementations"""
    
    # Create dummy data for testing
    batch_size = 64
    input_size = 784
    num_classes = 10
    
    dummy_data = torch.randn(batch_size, input_size)
    dummy_target = torch.randint(0, num_classes, (batch_size,))
    train_loader = [(dummy_data, dummy_target)] * 20  # Simulate mini-batches
    
    # Test different configurations
    configs = [
        {"name": "Fixed with ReLU + He Init", "activation": "relu", "use_batch_norm": False},
        {"name": "Fixed with ReLU + BatchNorm", "activation": "relu", "use_batch_norm": True},
        {"name": "Fixed with Sigmoid + Xavier", "activation": "sigmoid", "use_batch_norm": False},
    ]
    
    results = {}
    
    for config in configs:
        print(f"\n{'='*50}")
        print(f"Testing: {config['name']}")
        print(f"{'='*50}")
        
        model = FixedDeepNet(
            input_size=input_size,
            hidden_sizes=[512, 256, 128, 64],
            num_classes=num_classes,
            activation=config['activation'],
            use_batch_norm=config['use_batch_norm']
        )
        
        trained_model, monitor, loss_history = train_with_monitoring(
            model, train_loader, epochs=3, lr=0.001
        )
        
        results[config['name']] = {
            'model': trained_model,
            'monitor': monitor,
            'loss_history': loss_history
        }
    
    # Plot comparison
    plt.figure(figsize=(12, 8))
    
    # Loss comparison
    plt.subplot(2, 2, 1)
    for name, result in results.items():
        plt.plot(result['loss_history'], label=name)
    plt.title('Loss Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Gradient norm comparison
    plt.subplot(2, 2, 2)
    for name, result in results.items():
        grad_norms = result['monitor'].grad_norms['total']
        plt.plot(grad_norms[:100], label=name)  # First 100 steps
    plt.title('Gradient Norm Comparison (First 100 steps)')
    plt.xlabel('Training Step')
    plt.ylabel('Gradient Norm')
    plt.yscale('log')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    return results

if __name__ == "__main__":
    # Run the comparison
    results = compare_implementations()
    
    # Show detailed monitoring for one model
    print("\nDetailed monitoring for ReLU model:")
    relu_monitor = results["Fixed with ReLU + He Init"]['monitor']
    relu_monitor.plot_monitoring_results()
```

### Part B: Key Fixes Explained

#### 1. Initialization Fixes
- **He initialization** for ReLU: `nn.init.kaiming_normal_(linear.weight, mode='fan_in', nonlinearity='relu')`
- **Xavier initialization** for sigmoid/tanh: `nn.init.xavier_normal_(linear.weight)`
- **Zero bias initialization**: `nn.init.zeros_(linear.bias)`

#### 2. Activation Function Choice
- **ReLU preferred** over sigmoid for hidden layers to avoid vanishing gradients
- **Maintains gradient flow** through deep networks
- **Computational efficiency** compared to sigmoid

#### 3. Gradient Monitoring Implementation
- **Per-layer gradient norms** to identify problematic layers
- **Total gradient norm** to detect exploding gradients
- **Weight magnitude tracking** to monitor parameter evolution
- **Activation statistics** to detect dead neurons

#### 4. Gradient Clipping
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

#### 5. Learning Rate Adjustment
- **Reduced from 1.0 to 0.001** to prevent overshooting
- **Adam optimizer** instead of SGD for better convergence

### Part C: Expected Observations

#### With Broken Implementation:
- **Exploding gradients** due to constant initialization and high learning rate
- **Poor convergence** due to symmetry breaking problems
- **Vanishing gradients** in deeper layers due to sigmoid saturation

#### With Fixed Implementation:
- **Stable gradient norms** throughout training
- **Better convergence** with proper initialization
- **No dead neurons** (for ReLU version)
- **Faster training** with appropriate learning rate

### Learning Objectives Achieved:
1. **Practical implementation** of initialization techniques
2. **Debugging skills** for training instabilities  
3. **Monitoring and analysis** of gradient behavior
4. **Understanding trade-offs** between different approaches
5. **PyTorch proficiency** in deep learning best practices

### Expected Output:
Students should observe clear differences in training stability and convergence between the broken and fixed implementations, with monitoring plots clearly showing the improvements from proper initialization and gradient management.