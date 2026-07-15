# Question 12: Coding - Advanced Automatic Differentiation with PyTorch

**Question Type:** Advanced Programming Exercise  
**Difficulty Level:** Hard  
**Learning Objective:** Implement and understand automatic differentiation in complex scenarios  
**Estimated Time:** 35 minutes

## Question:
Implement a custom neural network layer and demonstrate how PyTorch's automatic differentiation works with complex composite functions.

**Scenario:** Create a custom "Polynomial Activation Layer" that applies the function:
$$f(x) = ax^3 + bx^2 + cx + d$$

where a, b, c, d are learnable parameters.

### Part A: Custom Layer Implementation (10 points)

```python
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

class PolynomialLayer(nn.Module):
    def __init__(self, input_size):
        super(PolynomialLayer, self).__init__()
        # TODO: Initialize learnable parameters a, b, c, d
        # Use nn.Parameter to make them trainable
        # Initialize with small random values
        pass
    
    def forward(self, x):
        # TODO: Implement the polynomial function
        # f(x) = ax^3 + bx^2 + cx + d
        # Apply element-wise to the input tensor
        pass
    
    def analytical_gradient(self, x):
        # TODO: Implement analytical derivative
        # f'(x) = 3ax^2 + 2bx + c
        # This is for comparison/verification purposes
        pass
```

### Part B: Training Setup (8 points)

```python
def create_synthetic_data(n_samples=1000):
    """
    Create synthetic regression data
    y = sin(2*pi*x) + noise, where x in [0, 1]
    """
    # TODO: Generate synthetic data
    # x should be uniformly distributed in [0, 1]
    # y should be sin(2*pi*x) with small amount of noise
    pass

def create_model():
    """
    Create a neural network with the custom polynomial layer
    Architecture: Linear -> PolynomialLayer -> Linear
    """
    # TODO: Create a model that uses the PolynomialLayer
    # Input: 1D
    # Hidden layer: 10 units with polynomial activation
    # Output: 1D
    pass

def train_model(model, x_train, y_train, epochs=1000):
    """
    Train the model and track gradients
    """
    # TODO: Implement training loop
    # Use MSE loss
    # Use Adam optimizer with lr=0.01
    # Track loss history
    # Every 100 epochs, print loss and check gradients
    pass
```

### Part C: Gradient Analysis (7 points)

```python
def analyze_gradients(model, x_sample, y_sample):
    """
    Analyze gradients computed by PyTorch's autodiff
    vs manual analytical computation
    """
    # TODO: Compute gradients using PyTorch's autograd (MSE loss)
    # Compare with analytical gradients from PolynomialLayer
    # Print comparison and compute relative error
    pass

def visualize_results(loss_history, model, x_train, y_train, x_test, y_test):
    """
    Visualize the learned function and gradients
    """
    # TODO: Create plots showing:
    # 1. Training data and learned function
    # 2. Loss history during training
    # 3. Parameter distributions of the polynomial layer
    # 4. Learned polynomial activation shapes
    pass
```

## Complete Implementation:

### Part A Solution:
```python
class PolynomialLayer(nn.Module):
    def __init__(self, input_size):
        super(PolynomialLayer, self).__init__()
        # Initialize parameters with small random values
        self.a = nn.Parameter(torch.randn(input_size) * 0.1)
        self.b = nn.Parameter(torch.randn(input_size) * 0.1)
        self.c = nn.Parameter(torch.randn(input_size) * 0.1)
        self.d = nn.Parameter(torch.randn(input_size) * 0.1)
    
    def forward(self, x):
        # Apply polynomial transformation element-wise
        return self.a * x**3 + self.b * x**2 + self.c * x + self.d
    
    def analytical_gradient(self, x):
        # Derivative of polynomial with respect to x
        with torch.no_grad():
            return 3 * self.a * x**2 + 2 * self.b * x + self.c
```

### Part B Solution:
```python
def create_synthetic_data(n_samples=1000):
    torch.manual_seed(42)
    x = torch.linspace(0, 1, n_samples).unsqueeze(1)
    y = torch.sin(2 * np.pi * x) + 0.1 * torch.randn_like(x)
    return x, y

def create_model():
    return nn.Sequential(
        nn.Linear(1, 10),
        PolynomialLayer(10),
        nn.Linear(10, 1)
    )

def train_model(model, x_train, y_train, epochs=1000):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    loss_history = []
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Forward pass
        y_pred = model(x_train)
        loss = criterion(y_pred, y_train)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        loss_history.append(loss.item())
        
        if (epoch + 1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}')
            
            # Check gradient norms
            total_norm = 0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** (1. / 2)
            print(f'Gradient norm: {total_norm:.6f}')
    
    return loss_history
```

### Part C Solution:
```python
def analyze_gradients(model, x_sample, y_sample):
    # Get the polynomial layer (index 1) and output layer (index 2)
    poly_layer = model[1]
    
    # Enable gradient computation on input
    x_sample = x_sample.detach().requires_grad_(True)
    
    # Forward pass through entire model using MSE loss (same as training)
    criterion = nn.MSELoss()
    y_pred = model(x_sample)
    loss = criterion(y_pred, y_sample)
    
    # PyTorch autograd gradient of loss w.r.t. x_sample
    loss.backward()
    pytorch_grad = x_sample.grad.clone()
    
    # Analytical gradient via full chain rule:
    # hidden = W1 @ x + b1         (shape: [N, 10])
    # poly   = poly_layer(hidden)   (element-wise, shape: [N, 10])
    # out    = W2 @ poly + b2       (shape: [N, 1])
    # L      = MSE(out, y)
    #
    # dL/dx = (dL/d_out) * W2 * f'(hidden) * W1
    #       = (2/N * (out - y)) broadcasted through W2, f'(hidden), W1
    with torch.no_grad():
        hidden = model[0](x_sample)
        poly_out = poly_layer(hidden)
        out = model[2](poly_out)
        N = x_sample.shape[0]

        # dL/d_out: shape [N, 1]
        dl_dout = 2.0 / N * (out - y_sample)

        # dout/d_poly = W2 (output linear weight), shape [1, 10]
        W2 = model[2].weight           # [1, 10]
        # dL/d_poly: shape [N, 10]
        dl_dpoly = dl_dout * W2        # broadcast: [N, 1] * [1, 10] -> [N, 10]

        # dpoly/d_hidden = f'(hidden) (element-wise), shape [N, 10]
        fprime = poly_layer.analytical_gradient(hidden)   # [N, 10]
        dl_dhidden = dl_dpoly * fprime  # [N, 10]

        # dhidden/dx = W1, shape [10, 1]
        W1 = model[0].weight           # [10, 1]
        # dL/dx: shape [N, 1]
        analytical_total = dl_dhidden @ W1   # [N, 10] @ [10, 1] -> [N, 1]

    print(f"PyTorch gradient shape: {pytorch_grad.shape}")
    print(f"PyTorch gradient (first 5): {pytorch_grad[:5].flatten()}")
    print(f"Analytical gradient shape: {analytical_total.shape}")
    print(f"Analytical gradient (first 5): {analytical_total[:5].flatten()}")
    
    # Compute relative error
    rel_error = torch.abs(pytorch_grad - analytical_total) / (torch.abs(analytical_total) + 1e-8)
    print(f"Max relative error: {rel_error.max().item():.2e}")
    print(f"Mean relative error: {rel_error.mean().item():.2e}")

def visualize_results(loss_history, model, x_train, y_train, x_test, y_test):
    model.eval()
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Training data and learned function
    with torch.no_grad():
        y_pred_train = model(x_train)
        y_pred_test = model(x_test)
    
    axes[0,0].scatter(x_train.numpy(), y_train.numpy(), alpha=0.3, label='Training data')
    axes[0,0].plot(x_test.numpy(), y_pred_test.numpy(), 'r-', label='Learned function')
    axes[0,0].plot(x_test.numpy(), y_test.numpy(), 'g--', label='True function')
    axes[0,0].set_title('Model Fit')
    axes[0,0].legend()
    
    # Plot 2: Loss history
    axes[0,1].plot(loss_history)
    axes[0,1].set_title('Training Loss')
    axes[0,1].set_xlabel('Epoch')
    axes[0,1].set_ylabel('MSE Loss')
    axes[0,1].set_yscale('log')
    
    # Plot 3: Polynomial parameters
    poly_layer = model[1]
    params = ['a', 'b', 'c', 'd']
    param_values = [poly_layer.a.detach().numpy(), 
                   poly_layer.b.detach().numpy(),
                   poly_layer.c.detach().numpy(), 
                   poly_layer.d.detach().numpy()]
    
    for i, (param, values) in enumerate(zip(params, param_values)):
        axes[1,0].hist(values, alpha=0.7, label=f'Parameter {param}')
    axes[1,0].set_title('Parameter Distributions')
    axes[1,0].legend()
    
    # Plot 4: Activation function shapes
    x_range = torch.linspace(-2, 2, 100)
    with torch.no_grad():
        # Sample a few neurons from polynomial layer
        sample_neurons = [0, 1, 2] if poly_layer.a.shape[0] >= 3 else [0]
        for i in sample_neurons:
            y_poly = (poly_layer.a[i] * x_range**3 + 
                     poly_layer.b[i] * x_range**2 + 
                     poly_layer.c[i] * x_range + 
                     poly_layer.d[i])
            axes[1,1].plot(x_range.numpy(), y_poly.numpy(), label=f'Neuron {i}')
    
    axes[1,1].set_title('Learned Polynomial Activations')
    axes[1,1].legend()
    axes[1,1].grid(True)
    
    plt.tight_layout()
    plt.savefig('polynomial_layer_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
```

### Complete Training Script:
```python
def main():
    # Generate data
    x_train, y_train = create_synthetic_data(1000)
    x_test, y_test = create_synthetic_data(200)
    
    # Create and train model
    model = create_model()
    print("Model architecture:")
    print(model)
    
    print("\nTraining model...")
    loss_history = train_model(model, x_train, y_train, epochs=1000)
    
    # Analyze gradients
    print("\nAnalyzing gradients...")
    analyze_gradients(model, x_test[:10], y_test[:10])
    
    # Visualize results
    print("\nCreating visualizations...")
    visualize_results(loss_history, model, x_train, y_train, x_test, y_test)
    
    # Final performance
    model.eval()
    with torch.no_grad():
        test_loss = nn.MSELoss()(model(x_test), y_test)
        print(f"\nFinal test loss: {test_loss.item():.6f}")

if __name__ == "__main__":
    main()
```

## Expected Learning Outcomes:

### Understanding Automatic Differentiation (5 points)
- **Chain Rule Application:** How PyTorch automatically applies the chain rule through computational graphs
- **Parameter Gradients:** How gradients flow to custom parameters
- **Computational Efficiency:** Automatic differentiation vs manual implementation

### Custom Layer Development (3 points)
- **Parameter Registration:** Using `nn.Parameter` for learnable parameters
- **Forward Pass Implementation:** Custom mathematical operations
- **Integration:** How custom layers work within PyTorch's ecosystem

### Practical Insights (2 points)
- **Debugging:** Comparing automatic vs analytical gradients
- **Optimization:** Understanding gradient flow and convergence
- **Visualization:** Interpreting learned parameters and functions

## Related Concepts:
- Computational graphs
- Reverse-mode automatic differentiation
- Custom PyTorch modules
- Polynomial approximation
- Activation function design

## Reference Material:
This exercise demonstrates how the calculus concepts from the chapter (particularly the chain rule) are automatically handled by modern deep learning frameworks, while still requiring understanding of the underlying mathematical principles.