# Question 10: Coding Exercise - Implementation and Analysis

**Difficulty Level:** Medium to Hard
**Question Type:** Coding Exercise with Analysis
**Learning Objective:** Implement initialization methods and analyze their effects on training dynamics
**Estimated Time:** 25 minutes

## Question

Implement and compare different initialization strategies for a multilayer perceptron. Your task involves writing code to demonstrate the practical effects of initialization on gradient flow and training stability.

### Part A: Implementation (10 points)

Complete the following PyTorch implementation:

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

class InitializationMLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, activation='relu'):
        super().__init__()
        self.layers = nn.ModuleList()
        
        # Build network
        sizes = [input_size] + hidden_sizes + [output_size]
        for i in range(len(sizes) - 1):
            self.layers.append(nn.Linear(sizes[i], sizes[i+1]))
        
        # Set activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
    
    def forward(self, x):
        activations = [x]  # Store activations for analysis
        
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:  # Don't apply activation to output layer
                x = self.activation(x)
            activations.append(x.clone())
        
        return x, activations
    
    def apply_initialization(self, method='xavier', activation_type='relu'):
        """
        Apply different initialization methods to the network.
        
        TODO: Implement the following initialization methods:
        - 'zero': All weights = 0 (to demonstrate symmetry problem)
        - 'constant': All weights = 0.5 (to demonstrate symmetry problem)
        - 'normal': Normal distribution N(0, 1)
        - 'xavier': Xavier/Glorot initialization
        - 'he': He initialization
        - 'custom': Your own improved method
        """
        # YOUR CODE HERE
        pass

def analyze_gradients(model, input_data, target):
    """
    Analyze gradient flow through the network.
    
    TODO: Implement this function to:
    1. Perform forward pass
    2. Compute loss (use MSE)
    3. Perform backward pass
    4. Extract and return gradient norms for each layer
    """
    # YOUR CODE HERE
    pass

def run_training_experiment(init_method, activation='relu', num_layers=5, epochs=100):
    """
    Run a training experiment with specific initialization.
    
    TODO: Implement this function to:
    1. Create a network with specified initialization
    2. Train for specified epochs
    3. Track loss, gradient norms, and activation statistics
    4. Return training history
    """
    # YOUR CODE HERE
    pass
```

### Part B: Analysis Questions (15 points)

After implementing the code, run experiments and answer:

1. **Symmetry Breaking (3 points):** 
   - Run experiments with 'zero' and 'constant' initialization
   - Explain what happens and why this demonstrates the symmetry problem
   - Show that gradient norms are identical for symmetric neurons

2. **Vanishing Gradients (4 points):**
   - Compare 'normal' initialization with 'xavier' for a 10-layer sigmoid network
   - Plot gradient norms for each layer
   - Explain the difference and why Xavier helps

3. **Exploding Gradients (4 points):**
   - Demonstrate exploding gradients with inappropriate initialization
   - Show how gradient clipping can help
   - Implement and test gradient clipping

4. **Activation Function Impact (4 points):**
   - Compare He vs Xavier initialization for ReLU networks
   - Test both methods with sigmoid and ReLU activations
   - Explain why He initialization works better for ReLU

## Expected Implementation

### Part A: Code Implementation (10 points)

```python
def apply_initialization(self, method='xavier', activation_type='relu'):
    for layer in self.layers:
        if isinstance(layer, nn.Linear):
            if method == 'zero':
                nn.init.constant_(layer.weight, 0.0)
                nn.init.constant_(layer.bias, 0.0)
                
            elif method == 'constant':
                nn.init.constant_(layer.weight, 0.5)
                nn.init.constant_(layer.bias, 0.0)
                
            elif method == 'normal':
                nn.init.normal_(layer.weight, mean=0.0, std=1.0)
                nn.init.constant_(layer.bias, 0.0)
                
            elif method == 'xavier':
                nn.init.xavier_normal_(layer.weight)
                nn.init.constant_(layer.bias, 0.0)
                
            elif method == 'he':
                nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity=activation_type)
                nn.init.constant_(layer.bias, 0.0)
                
            elif method == 'custom':
                # Adaptive initialization based on layer position
                n_in = layer.weight.size(1)
                n_out = layer.weight.size(0)
                
                # Calculate layer depth factor
                layer_idx = list(self.layers).index(layer)
                depth_factor = np.sqrt(len(self.layers) / (len(self.layers) - layer_idx))
                
                # Adaptive variance
                if activation_type == 'relu':
                    variance = (2.0 / n_in) * depth_factor * 0.9  # Conservative scaling
                else:
                    variance = (2.0 / (n_in + n_out)) * depth_factor * 0.8
                
                std = np.sqrt(variance)
                nn.init.normal_(layer.weight, mean=0.0, std=std)
                nn.init.constant_(layer.bias, 0.0)

def analyze_gradients(model, input_data, target):
    model.zero_grad()
    
    # Forward pass
    output, activations = model(input_data)
    
    # Compute loss
    loss = nn.MSELoss()(output, target)
    
    # Backward pass
    loss.backward()
    
    # Extract gradient norms
    gradient_norms = []
    for layer in model.layers:
        if layer.weight.grad is not None:
            grad_norm = layer.weight.grad.norm().item()
            gradient_norms.append(grad_norm)
        else:
            gradient_norms.append(0.0)
    
    # Extract activation statistics
    activation_stats = []
    for act in activations:
        stats = {
            'mean': act.mean().item(),
            'std': act.std().item(),
            'max': act.max().item(),
            'min': act.min().item()
        }
        activation_stats.append(stats)
    
    return {
        'loss': loss.item(),
        'gradient_norms': gradient_norms,
        'activation_stats': activation_stats
    }

def run_training_experiment(init_method, activation='relu', num_layers=5, epochs=100):
    # Create network
    hidden_sizes = [128] * num_layers
    model = InitializationMLP(100, hidden_sizes, 10, activation)
    model.apply_initialization(init_method, activation)
    
    # Create dummy data
    batch_size = 32
    input_data = torch.randn(batch_size, 100)
    target = torch.randn(batch_size, 10)
    
    # Optimizer
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    
    # Training history
    history = {
        'losses': [],
        'gradient_norms': [],
        'activation_means': [],
        'activation_stds': []
    }
    
    for epoch in range(epochs):
        # Training step: zero gradients, forward pass, compute loss, backward pass
        optimizer.zero_grad()
        output, _ = model(input_data)
        loss = nn.MSELoss()(output, target)
        loss.backward()
        
        # Optional: Gradient clipping
        # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Analyze gradients computed by this backward pass (before optimizer updates weights)
        analysis = analyze_gradients(model, input_data, target)
        
        optimizer.step()
        
        # Store metrics
        history['losses'].append(analysis['loss'])
        history['gradient_norms'].append(analysis['gradient_norms'])
        
        # Extract activation statistics
        means = [stat['mean'] for stat in analysis['activation_stats']]
        stds = [stat['std'] for stat in analysis['activation_stats']]
        history['activation_means'].append(means)
        history['activation_stds'].append(stds)
    
    return history
```

### Part B: Expected Analysis Results (15 points)

**1. Symmetry Breaking (3 points):**

```python
# Demonstrate symmetry problem
model_zero = InitializationMLP(10, [5, 5], 1, 'relu')
model_zero.apply_initialization('zero')

# Show that all neurons in a layer have identical gradients
analysis = analyze_gradients(model_zero, torch.randn(1, 10), torch.randn(1, 1))
print(f"All gradient norms are identical: {analysis['gradient_norms']}")
# Expected: Gradients will be zero or identical, preventing learning
```

**Expected explanation:** With zero or constant initialization, all neurons in a layer start with identical parameters and receive identical gradients, preventing them from specializing and reducing effective network capacity.

**2. Vanishing Gradients (4 points):**

```python
# Compare normal vs Xavier for deep sigmoid network
history_normal = run_training_experiment('normal', 'sigmoid', num_layers=10)
history_xavier = run_training_experiment('xavier', 'sigmoid', num_layers=10)

# Plot gradient norms by layer
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history_normal['gradient_norms'][-1], label='Normal Init')
plt.plot(history_xavier['gradient_norms'][-1], label='Xavier Init')
plt.xlabel('Layer')
plt.ylabel('Gradient Norm')
plt.yscale('log')
plt.legend()
plt.title('Gradient Norms by Layer (Final Epoch)')
```

**Expected result:** With normal initialization (std=1.0) in a deep sigmoid network, large weights cause activation saturation that can keep gradient norms relatively uniform across layers. Xavier initialization, being properly scaled for balanced forward-pass variance, may show exponentially decaying gradients (vanishing) toward early layers in very deep sigmoid networks. In either case, the key practical takeaway is that both approaches struggle at depth with sigmoid, and Xavier generally provides a better starting point for optimization than a naively large std.

**3. Exploding Gradients (4 points):**

```python
# Demonstrate exploding gradients with large initialization
class ExplodingInit(InitializationMLP):
    def apply_exploding_init(self):
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=2.0)  # Too large

model_exploding = ExplodingInit(100, [128, 128, 128], 10)
model_exploding.apply_exploding_init()

# Show gradient explosion
for epoch in range(10):
    analysis = analyze_gradients(model_exploding, torch.randn(32, 100), torch.randn(32, 10))
    max_grad = max(analysis['gradient_norms'])
    print(f"Epoch {epoch}: Max gradient norm = {max_grad:.2e}")
    if max_grad > 1e6:
        print("Gradient explosion detected!")
        break
```

**4. Activation Function Impact (4 points):**

```python
# Compare He vs Xavier for ReLU
history_he_relu = run_training_experiment('he', 'relu', num_layers=8)
history_xavier_relu = run_training_experiment('xavier', 'relu', num_layers=8)

# Show final losses
print(f"He + ReLU final loss: {history_he_relu['losses'][-1]:.4f}")
print(f"Xavier + ReLU final loss: {history_xavier_relu['losses'][-1]:.4f}")

# Expected: He initialization converges faster with ReLU
```

**Expected explanation:** He initialization accounts for ReLU cutting off negative activations, maintaining proper variance with factor 2/n_in instead of Xavier's 2/(n_in + n_out).

## Scoring Rubric

**Part A Implementation (10 points):**
- Correct zero/constant initialization (1 point)
- Correct normal initialization (1 point)
- Correct Xavier implementation (2 points)
- Correct He implementation (2 points)
- Creative custom method (2 points)
- Gradient analysis function (2 points)

**Part B Analysis (15 points):**
- Symmetry demonstration (3 points)
- Vanishing gradient analysis (4 points)
- Exploding gradient demonstration (4 points)
- Activation function comparison (4 points)

**Related Concepts:**
- PyTorch initialization functions
- Gradient computation and analysis
- Training dynamics visualization
- Practical debugging of neural networks

**Reference:** This exercise directly implements concepts from all sections of Chapter 5.4, providing hands-on experience with the theoretical material.