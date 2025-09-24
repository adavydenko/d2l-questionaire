# Question 27: Linear Regression Implementation from Scratch

**Question Type**: Coding Implementation  
**Difficulty Level**: Medium  
**Learning Objective**: Implement linear regression using PyTorch, demonstrating understanding of core concepts  
**Estimated Time**: 20 minutes  
**Related Concepts**: PyTorch Implementation, Gradient Descent, Loss Functions, Model Training

## Question:

Implement a complete linear regression model from scratch using PyTorch. Your implementation should include:

1. **Model Class**: A PyTorch nn.Module that implements linear regression
2. **Training Loop**: Complete training procedure with gradient descent
3. **Evaluation**: Methods to compute predictions and evaluate performance
4. **Demonstration**: Train on synthetic data and visualize results

**Requirements:**
- Use PyTorch tensors and automatic differentiation
- Implement minibatch SGD with customizable batch size
- Include proper loss computation (MSE)
- Add learning rate scheduling
- Demonstrate on a 2D dataset (1 feature + bias) with visualization

**Starter Code Structure:**
```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

class LinearRegression(nn.Module):
    def __init__(self, input_dim):
        # TODO: Initialize the model
        pass
    
    def forward(self, x):
        # TODO: Implement forward pass
        pass

def train_model(model, dataloader, epochs, learning_rate):
    # TODO: Implement training loop
    pass

def evaluate_model(model, X, y):
    # TODO: Implement evaluation
    pass

# TODO: Generate synthetic data, train model, and visualize results
```

**Expected Output:**
- Trained model with learned weights and bias
- Training loss curve showing convergence
- Scatter plot with data points and fitted line
- Performance metrics (MSE, R²)

## Correct Answer:

```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import r2_score

class LinearRegression(nn.Module):
    """
    Linear regression model implemented as PyTorch nn.Module
    """
    def __init__(self, input_dim):
        super(LinearRegression, self).__init__()
        # Initialize linear layer (includes both weights and bias)
        self.linear = nn.Linear(input_dim, 1)
        
        # Initialize weights and bias with reasonable values
        nn.init.normal_(self.linear.weight, mean=0.0, std=0.1)
        nn.init.zeros_(self.linear.bias)
    
    def forward(self, x):
        """
        Forward pass: compute predictions
        Args:
            x: Input tensor of shape (batch_size, input_dim)
        Returns:
            predictions: Output tensor of shape (batch_size, 1)
        """
        return self.linear(x)
    
    def get_parameters(self):
        """
        Get model parameters for inspection
        Returns:
            weight: Model weight tensor
            bias: Model bias tensor
        """
        return self.linear.weight.data, self.linear.bias.data

def train_model(model, dataloader, epochs, learning_rate, scheduler_step=None):
    """
    Train the linear regression model
    
    Args:
        model: LinearRegression model
        dataloader: PyTorch DataLoader with training data
        epochs: Number of training epochs
        learning_rate: Initial learning rate
        scheduler_step: Step size for learning rate decay (optional)
    
    Returns:
        loss_history: List of training losses
    """
    # Initialize optimizer and loss function
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    # Learning rate scheduler (optional)
    if scheduler_step:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=scheduler_step, gamma=0.5)
    
    # Track training progress
    loss_history = []
    
    # Training loop
    model.train()  # Set model to training mode
    for epoch in range(epochs):
        epoch_losses = []
        
        for batch_X, batch_y in dataloader:
            # Zero gradients from previous iteration
            optimizer.zero_grad()
            
            # Forward pass
            predictions = model(batch_X)
            
            # Compute loss
            loss = criterion(predictions, batch_y)
            
            # Backward pass
            loss.backward()
            
            # Update parameters
            optimizer.step()
            
            # Track loss
            epoch_losses.append(loss.item())
        
        # Average loss for this epoch
        avg_loss = np.mean(epoch_losses)
        loss_history.append(avg_loss)
        
        # Update learning rate
        if scheduler_step and (epoch + 1) % scheduler_step == 0:
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1}: Learning rate updated to {current_lr:.6f}")
        
        # Print progress
        if (epoch + 1) % (epochs // 10) == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")
    
    return loss_history

def evaluate_model(model, X, y):
    """
    Evaluate model performance
    
    Args:
        model: Trained LinearRegression model
        X: Input features tensor
        y: True targets tensor
    
    Returns:
        metrics: Dictionary with evaluation metrics
    """
    model.eval()  # Set model to evaluation mode
    
    with torch.no_grad():
        predictions = model(X)
        
        # Compute MSE
        mse_loss = nn.MSELoss()
        mse = mse_loss(predictions, y).item()
        
        # Compute RMSE
        rmse = np.sqrt(mse)
        
        # Compute R² score
        y_true = y.numpy().flatten()
        y_pred = predictions.numpy().flatten()
        r2 = r2_score(y_true, y_pred)
        
        # Compute MAE
        mae = torch.mean(torch.abs(predictions - y)).item()
    
    metrics = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2
    }
    
    return metrics, predictions

def generate_synthetic_data(n_samples=1000, noise_std=0.1, random_seed=42):
    """
    Generate synthetic linear data
    
    Args:
        n_samples: Number of data points
        noise_std: Standard deviation of noise
        random_seed: Random seed for reproducibility
    
    Returns:
        X, y: Feature and target tensors
    """
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    
    # Generate features (1D for visualization)
    X = torch.randn(n_samples, 1) * 2  # Scale for better visualization
    
    # True relationship: y = 3*x + 2 + noise
    true_weight = 3.0
    true_bias = 2.0
    noise = torch.randn(n_samples, 1) * noise_std
    
    y = true_weight * X + true_bias + noise
    
    print(f"True parameters: weight={true_weight}, bias={true_bias}")
    print(f"Generated {n_samples} samples with noise std={noise_std}")
    
    return X, y, true_weight, true_bias

def visualize_results(X, y, model, loss_history, true_weight, true_bias):
    """
    Create comprehensive visualization of results
    """
    # Get model parameters
    learned_weight, learned_bias = model.get_parameters()
    
    # Create predictions for plotting
    model.eval()
    with torch.no_grad():
        X_sorted, indices = torch.sort(X, dim=0)
        y_pred_sorted = model(X_sorted)
    
    # Create subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Data and fitted line
    ax1.scatter(X.numpy(), y.numpy(), alpha=0.6, label='Data points', s=20)
    ax1.plot(X_sorted.numpy(), y_pred_sorted.numpy(), 'r-', linewidth=2, label='Fitted line')
    ax1.set_xlabel('Feature (X)')
    ax1.set_ylabel('Target (y)')
    ax1.set_title('Linear Regression Fit')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Training loss curve
    ax2.plot(loss_history, 'b-', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Training Loss (MSE)')
    ax2.set_title('Training Loss Curve')
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')  # Log scale for better visualization
    
    # Plot 3: Residuals
    with torch.no_grad():
        residuals = y - model(X)
    ax3.scatter(model(X).detach().numpy(), residuals.numpy(), alpha=0.6, s=20)
    ax3.axhline(y=0, color='r', linestyle='--', alpha=0.7)
    ax3.set_xlabel('Predicted Values')
    ax3.set_ylabel('Residuals')
    ax3.set_title('Residual Plot')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Parameter comparison
    categories = ['Weight', 'Bias']
    true_values = [true_weight, true_bias]
    learned_values = [learned_weight.item(), learned_bias.item()]
    
    x_pos = np.arange(len(categories))
    width = 0.35
    
    ax4.bar(x_pos - width/2, true_values, width, label='True', alpha=0.7)
    ax4.bar(x_pos + width/2, learned_values, width, label='Learned', alpha=0.7)
    ax4.set_xlabel('Parameters')
    ax4.set_ylabel('Values')
    ax4.set_title('True vs Learned Parameters')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(categories)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Add parameter values as text
    for i, (true_val, learned_val) in enumerate(zip(true_values, learned_values)):
        ax4.text(i - width/2, true_val + 0.1, f'{true_val:.2f}', 
                ha='center', va='bottom', fontweight='bold')
        ax4.text(i + width/2, learned_val + 0.1, f'{learned_val:.2f}', 
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    # Print parameter comparison
    print("\nParameter Comparison:")
    print(f"Weight: True={true_weight:.4f}, Learned={learned_weight.item():.4f}, Error={abs(true_weight - learned_weight.item()):.4f}")
    print(f"Bias: True={true_bias:.4f}, Learned={learned_bias.item():.4f}, Error={abs(true_bias - learned_bias.item()):.4f}")

# Main execution
if __name__ == "__main__":
    print("=== Linear Regression Implementation Demo ===")
    
    # Generate synthetic data
    print("\n1. Generating synthetic data...")
    X, y, true_weight, true_bias = generate_synthetic_data(n_samples=1000, noise_std=0.2)
    
    # Create dataset and dataloader
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Initialize model
    print("\n2. Initializing model...")
    model = LinearRegression(input_dim=1)
    print(f"Initial parameters: weight={model.linear.weight.data.item():.4f}, bias={model.linear.bias.data.item():.4f}")
    
    # Train model
    print("\n3. Training model...")
    loss_history = train_model(
        model=model,
        dataloader=dataloader,
        epochs=100,
        learning_rate=0.01,
        scheduler_step=30
    )
    
    # Evaluate model
    print("\n4. Evaluating model...")
    metrics, predictions = evaluate_model(model, X, y)
    
    print("\nFinal Performance Metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}")
    
    # Visualize results
    print("\n5. Creating visualizations...")
    visualize_results(X, y, model, loss_history, true_weight, true_bias)
    
    print("\n=== Demo Complete ===")
```

## Explanation:

**Key Implementation Details:**

1. **Model Architecture**: 
   - Uses `nn.Linear` for built-in weight and bias parameters
   - Proper initialization to avoid convergence issues
   - Clean separation of forward pass logic

2. **Training Loop**:
   - Standard PyTorch training pattern: zero_grad → forward → loss → backward → step
   - Minibatch processing with DataLoader
   - Learning rate scheduling for better convergence
   - Progress tracking and logging

3. **Evaluation**:
   - Multiple metrics (MSE, RMSE, MAE, R²) for comprehensive assessment
   - Proper model.eval() and torch.no_grad() usage
   - Conversion between PyTorch and NumPy for compatibility

4. **Visualization**:
   - Comprehensive 4-panel plot showing different aspects
   - Residual analysis for assumption checking
   - Parameter comparison for validation

**Learning Objectives Demonstrated:**
- PyTorch module creation and usage
- Automatic differentiation and gradient computation
- Proper training loop implementation
- Model evaluation and metrics computation
- Data visualization and interpretation

**Best Practices Included:**
- Reproducible random seeds
- Proper train/eval mode switching
- Comprehensive error handling
- Clear documentation and comments
- Modular, reusable code structure

**Expected Output Analysis:**
- Training loss should decrease smoothly
- R² should be close to 1.0 (depending on noise level)
- Learned parameters should closely match true parameters
- Residuals should appear random with no clear patterns
