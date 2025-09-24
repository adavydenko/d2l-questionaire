# Question 16: Advanced Coding - Neural Network Uncertainty with PyTorch

**Difficulty Level:** Hard  
**Question Type:** Advanced Coding Exercise  
**Learning Objective:** Implement uncertainty quantification techniques in neural networks  
**Estimated Time:** 25 minutes  

## Question

Implement a neural network system that can quantify both aleatoric and epistemic uncertainty for regression tasks. You'll create a Bayesian-inspired approach using Monte Carlo Dropout and predictive uncertainty estimation.

### Part A: Uncertainty-Aware Neural Network (12 points)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

class UncertaintyNet(nn.Module):
    \"\"\"
    Neural network that can estimate both aleatoric and epistemic uncertainty.
    
    Aleatoric uncertainty: Inherent noise in the data (heteroscedastic)
    Epistemic uncertainty: Model uncertainty (via MC Dropout)
    \"\"\"
    
    def __init__(self, input_dim, hidden_dims, dropout_rate=0.1):
        super(UncertaintyNet, self).__init__()
        
        # TODO: Implement the network architecture
        # - Multiple hidden layers with dropout
        # - Two output heads: mean prediction and log-variance (for aleatoric uncertainty)
        # - Use appropriate activations
        
        self.dropout_rate = dropout_rate
        
        pass
    
    def forward(self, x, training=True):
        \"\"\"
        Forward pass with dropout for uncertainty estimation.
        
        Args:
            x: Input tensor
            training: Whether to apply dropout (for MC sampling)
            
        Returns:
            mean: Predicted mean
            log_var: Predicted log-variance (for aleatoric uncertainty)
        \"\"\"
        # TODO: Implement forward pass
        # - Apply dropout even during evaluation when training=True (for MC Dropout)
        # - Return both mean and log-variance predictions
        
        pass
    
    def predict_with_uncertainty(self, x, n_samples=100):
        \"\"\"
        Generate predictions with uncertainty quantification.
        
        Args:
            x: Input tensor
            n_samples: Number of MC samples for epistemic uncertainty
            
        Returns:
            mean_prediction: Average prediction across samples
            aleatoric_uncertainty: Data-dependent uncertainty
            epistemic_uncertainty: Model uncertainty
            total_uncertainty: Combined uncertainty
        \"\"\"
        # TODO: Implement MC Dropout sampling
        # - Sample n_samples predictions with dropout active
        # - Separate aleatoric and epistemic uncertainty
        # - Combine uncertainties appropriately
        
        pass

def generate_noisy_data(n_samples=1000, noise_type='heteroscedastic'):
    \"\"\"
    Generate synthetic regression data with different noise patterns.
    
    Args:
        n_samples: Number of data points
        noise_type: 'homoscedastic' or 'heteroscedastic'
        
    Returns:
        X, y: Input features and noisy targets
        true_function: Clean function values (without noise)
    \"\"\"
    # TODO: Generate synthetic data
    # - Create a non-linear function (e.g., sine wave with polynomial)
    # - Add noise that depends on input (heteroscedastic) or constant (homoscedastic)
    # - Return both noisy and clean versions
    
    pass
```

### Part B: Training and Evaluation (8 points)

```python
def train_uncertainty_net(model, train_loader, n_epochs=200, lr=0.001):
    \"\"\"
    Train the uncertainty-aware neural network.
    
    Uses a custom loss function that accounts for predicted uncertainty.
    \"\"\"
    # TODO: Implement training loop
    # - Use a loss function that incorporates predicted variance
    # - Loss = 0.5 * (log(var) + (y-mean)^2/var) + constant
    # - Track training progress
    
    pass

def evaluate_uncertainty_quality(model, test_loader, n_samples=100):
    \"\"\"
    Evaluate the quality of uncertainty estimates.
    
    Returns:
        Dictionary with various uncertainty quality metrics
    \"\"\"
    # TODO: Implement uncertainty evaluation
    # - Calculate calibration: do 68% of true values fall within 1-sigma predictions?
    # - Compute prediction intervals and their coverage
    # - Measure correlation between uncertainty and actual errors
    
    pass

def plot_predictions_with_uncertainty(model, X_test, y_test, title=\"Predictions with Uncertainty\"):
    \"\"\"
    Visualize predictions along with uncertainty estimates.
    \"\"\"
    # TODO: Create uncertainty visualization
    # - Plot true function, predictions, and uncertainty bands
    # - Show both aleatoric and epistemic uncertainty
    # - Use different colors/shading for different uncertainty types
    
    pass
```

### Part C: Analysis Questions (5 points)

Answer these questions based on your implementation:

1. **Uncertainty Decomposition:** How do aleatoric and epistemic uncertainties behave differently in regions with sparse data vs. dense data?

2. **Training Data Size:** How does the amount of training data affect each type of uncertainty?

3. **Model Architecture:** How does the dropout rate affect uncertainty estimates? What happens with very high or very low dropout rates?

## Model Solution

### Part A: Network Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

class UncertaintyNet(nn.Module):
    def __init__(self, input_dim, hidden_dims=[128, 64, 32], dropout_rate=0.1):
        super(UncertaintyNet, self).__init__()
        
        self.dropout_rate = dropout_rate
        
        # Build hidden layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        self.hidden_layers = nn.Sequential(*layers)
        
        # Output heads for mean and log-variance
        self.mean_head = nn.Linear(prev_dim, 1)
        self.log_var_head = nn.Linear(prev_dim, 1)
    
    def forward(self, x, training=True):
        # Apply hidden layers with dropout
        if training:
            self.train()  # Ensure dropout is active
        else:
            self.eval()
            
        hidden = self.hidden_layers(x)
        
        # Predict mean and log-variance
        mean = self.mean_head(hidden)
        log_var = self.log_var_head(hidden)
        
        # Ensure log-variance is not too negative (numerical stability)
        log_var = torch.clamp(log_var, min=-10, max=10)
        
        return mean, log_var
    
    def predict_with_uncertainty(self, x, n_samples=100):
        self.train()  # Enable dropout for MC sampling
        
        mean_samples = []
        var_samples = []
        
        with torch.no_grad():
            for _ in range(n_samples):
                mean_pred, log_var_pred = self.forward(x, training=True)
                mean_samples.append(mean_pred)
                var_samples.append(torch.exp(log_var_pred))
        
        # Stack samples
        mean_samples = torch.stack(mean_samples, dim=0)  # [n_samples, batch_size, 1]
        var_samples = torch.stack(var_samples, dim=0)
        
        # Calculate epistemic uncertainty (uncertainty in predictions)
        mean_prediction = torch.mean(mean_samples, dim=0)
        epistemic_uncertainty = torch.var(mean_samples, dim=0)
        
        # Calculate aleatoric uncertainty (average predicted variance)
        aleatoric_uncertainty = torch.mean(var_samples, dim=0)
        
        # Total uncertainty (law of total variance)
        total_uncertainty = epistemic_uncertainty + aleatoric_uncertainty
        
        return mean_prediction, aleatoric_uncertainty, epistemic_uncertainty, total_uncertainty

def generate_noisy_data(n_samples=1000, noise_type='heteroscedastic', seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Generate input data
    X = torch.linspace(-3, 3, n_samples).unsqueeze(1)
    
    # True function: combination of sine and polynomial
    true_function = torch.sin(2 * X) + 0.3 * X**2 - 0.1 * X**3
    
    if noise_type == 'heteroscedastic':
        # Noise that depends on input magnitude
        noise_std = 0.1 + 0.3 * torch.abs(X)
        noise = noise_std * torch.randn_like(X)
    else:  # homoscedastic
        # Constant noise
        noise = 0.2 * torch.randn_like(X)
    
    y = true_function + noise
    
    return X, y, true_function
```

### Part B: Training and Evaluation

```python
def train_uncertainty_net(model, train_loader, n_epochs=200, lr=0.001):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    
    model.train()
    
    for epoch in range(n_epochs):
        epoch_loss = 0.0
        
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            
            mean_pred, log_var_pred = model(batch_x, training=True)
            
            # Negative log-likelihood loss for Gaussian with predicted variance
            # L = 0.5 * (log(2π) + log_var + (y - mean)^2 / var)
            var_pred = torch.exp(log_var_pred)
            
            loss = 0.5 * (log_var_pred + (batch_y - mean_pred)**2 / var_pred)
            loss = torch.mean(loss)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        losses.append(epoch_loss / len(train_loader))
        
        if (epoch + 1) % 50 == 0:
            print(f'Epoch {epoch+1}/{n_epochs}, Loss: {losses[-1]:.4f}')
    
    return losses

def evaluate_uncertainty_quality(model, X_test, y_test, n_samples=100):
    model.eval()
    
    mean_pred, aleatoric_unc, epistemic_unc, total_unc = model.predict_with_uncertainty(
        X_test, n_samples=n_samples)
    
    # Flatten for easier computation
    mean_pred = mean_pred.squeeze()
    y_test = y_test.squeeze()
    total_std = torch.sqrt(total_unc).squeeze()
    aleatoric_std = torch.sqrt(aleatoric_unc).squeeze()
    epistemic_std = torch.sqrt(epistemic_unc).squeeze()
    
    # Prediction errors
    errors = torch.abs(y_test - mean_pred)
    
    # Calibration: what fraction of true values fall within predicted intervals?
    within_1_sigma = torch.sum(errors <= total_std) / len(errors)
    within_2_sigma = torch.sum(errors <= 2 * total_std) / len(errors)
    
    # Correlation between uncertainty and errors
    correlation_total = torch.corrcoef(torch.stack([errors, total_std]))[0, 1]
    correlation_aleatoric = torch.corrcoef(torch.stack([errors, aleatoric_std]))[0, 1]
    correlation_epistemic = torch.corrcoef(torch.stack([errors, epistemic_std]))[0, 1]
    
    # Mean absolute error
    mae = torch.mean(errors)
    
    # Root mean square error  
    rmse = torch.sqrt(torch.mean((y_test - mean_pred)**2))
    
    metrics = {
        'mae': mae.item(),
        'rmse': rmse.item(),
        'calibration_1_sigma': within_1_sigma.item(),
        'calibration_2_sigma': within_2_sigma.item(),
        'correlation_total_uncertainty': correlation_total.item(),
        'correlation_aleatoric': correlation_aleatoric.item(), 
        'correlation_epistemic': correlation_epistemic.item(),
        'mean_aleatoric_uncertainty': torch.mean(aleatoric_std).item(),
        'mean_epistemic_uncertainty': torch.mean(epistemic_std).item()
    }
    
    return metrics

def plot_predictions_with_uncertainty(model, X_test, y_test, true_function, title=\"Predictions with Uncertainty\"):
    # Sort data for plotting
    sort_idx = torch.argsort(X_test.squeeze())
    X_sorted = X_test[sort_idx]
    y_sorted = y_test[sort_idx]
    true_sorted = true_function[sort_idx]
    
    # Get predictions with uncertainty
    mean_pred, aleatoric_unc, epistemic_unc, total_unc = model.predict_with_uncertainty(X_sorted)
    
    mean_pred = mean_pred.squeeze()
    aleatoric_std = torch.sqrt(aleatoric_unc).squeeze()
    epistemic_std = torch.sqrt(epistemic_unc).squeeze()
    total_std = torch.sqrt(total_unc).squeeze()
    
    X_plot = X_sorted.squeeze().numpy()
    
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Overall predictions with total uncertainty
    plt.subplot(2, 2, 1)
    plt.scatter(X_plot, y_sorted.squeeze().numpy(), alpha=0.3, s=20, label='Noisy Data', color='lightblue')
    plt.plot(X_plot, true_sorted.squeeze().numpy(), 'g-', linewidth=2, label='True Function')
    plt.plot(X_plot, mean_pred.numpy(), 'r-', linewidth=2, label='Predicted Mean')
    plt.fill_between(X_plot, 
                     (mean_pred - 2*total_std).numpy(),
                     (mean_pred + 2*total_std).numpy(),
                     alpha=0.3, color='red', label='±2σ Total Uncertainty')
    plt.xlabel('Input (x)')
    plt.ylabel('Output (y)')
    plt.title('Predictions with Total Uncertainty')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Aleatoric vs Epistemic uncertainty
    plt.subplot(2, 2, 2)
    plt.plot(X_plot, aleatoric_std.numpy(), 'b-', linewidth=2, label='Aleatoric (Data) Uncertainty')
    plt.plot(X_plot, epistemic_std.numpy(), 'orange', linewidth=2, label='Epistemic (Model) Uncertainty')  
    plt.plot(X_plot, total_std.numpy(), 'r--', linewidth=2, label='Total Uncertainty')
    plt.xlabel('Input (x)')
    plt.ylabel('Standard Deviation')
    plt.title('Uncertainty Decomposition')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Uncertainty vs prediction errors
    plt.subplot(2, 2, 3)
    errors = torch.abs(y_sorted.squeeze() - mean_pred)
    plt.scatter(total_std.numpy(), errors.numpy(), alpha=0.6)
    plt.xlabel('Predicted Uncertainty (σ)')
    plt.ylabel('Absolute Prediction Error')
    plt.title('Uncertainty vs Actual Errors')
    plt.grid(True, alpha=0.3)
    
    # Add correlation coefficient
    correlation = torch.corrcoef(torch.stack([errors, total_std]))[0, 1]
    plt.text(0.05, 0.95, f'Correlation: {correlation:.3f}', 
             transform=plt.gca().transAxes, bbox=dict(boxstyle='round', facecolor='white'))
    
    # Plot 4: Calibration plot
    plt.subplot(2, 2, 4)
    n_bins = 20
    bin_boundaries = torch.linspace(0, torch.max(total_std), n_bins + 1)
    bin_centers = (bin_boundaries[1:] + bin_boundaries[:-1]) / 2
    
    empirical_coverage = []
    predicted_coverage = []
    
    for i in range(n_bins):
        mask = (total_std >= bin_boundaries[i]) & (total_std < bin_boundaries[i+1])
        if torch.sum(mask) > 0:
            bin_errors = errors[mask]
            bin_uncertainties = total_std[mask]
            
            # Empirical coverage (fraction within 1 sigma)
            coverage = torch.mean((bin_errors <= bin_uncertainties).float())
            empirical_coverage.append(coverage.item())
            
            # Predicted coverage (should be ~0.68 for 1-sigma)
            predicted_coverage.append(0.68)
        else:
            empirical_coverage.append(0)
            predicted_coverage.append(0.68)
    
    plt.plot(bin_centers.numpy(), empirical_coverage, 'bo-', label='Empirical Coverage')
    plt.axhline(y=0.68, color='red', linestyle='--', label='Ideal Coverage (68%)')
    plt.xlabel('Predicted Uncertainty Level')  
    plt.ylabel('Empirical Coverage')
    plt.title('Calibration Plot')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
```

### Complete Example Usage

```python
# Example usage
if __name__ == \"__main__\":\n    # Generate data\n    print(\"Generating synthetic data...\")\n    X_train, y_train, true_train = generate_noisy_data(800, noise_type='heteroscedastic')  X_test, y_test, true_test = generate_noisy_data(200, noise_type='heteroscedastic', seed=123)    # Create data loaders\n    train_dataset = TensorDataset(X_train, y_train)\n    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)    # Initialize model\n    model = UncertaintyNet(input_dim=1, hidden_dims=[128, 64, 32], dropout_rate=0.1)\n    print(f\"Model architecture: {model}\")\n    \n    # Train model\n    print(\"\\nTraining model...\")    training_losses = train_uncertainty_net(model, train_loader, n_epochs=300, lr=0.001)\n    \n    # Evaluate\n    print(\"\\nEvaluating model...\")    metrics = evaluate_uncertainty_quality(model, X_test, y_test, n_samples=100)\n    \n    print(\"\\nUncertainty Quality Metrics:\")\n    for key, value in metrics.items():\n        print(f\"{key}: {value:.4f}\")\n    \n    # Plot results\n    plot_predictions_with_uncertainty(model, X_test, y_test, true_test)
```

### Part C: Analysis Answers

#### 1. Uncertainty Decomposition Behavior:

**Sparse Data Regions:**
- **Epistemic uncertainty increases** due to lack of training examples - the model is unsure about the underlying function
- **Aleatoric uncertainty** may remain relatively constant if it's truly data-dependent noise

**Dense Data Regions:**  
- **Epistemic uncertainty decreases** as the model becomes more confident about the learned function
- **Aleatoric uncertainty** reflects the true noise level in the data

#### 2. Training Data Size Effects:

**More Training Data:**
- **Epistemic uncertainty decreases** globally as model becomes more certain
- **Aleatoric uncertainty** should remain approximately constant (represents irreducible noise)
- Better calibration overall

**Less Training Data:**
- **Epistemic uncertainty increases** everywhere
- Model may overfit, leading to poor uncertainty estimates
- Risk of conflating epistemic and aleatoric uncertainty

#### 3. Dropout Rate Effects:

**Very Low Dropout (< 0.05):**
- Epistemic uncertainty may be underestimated
- Model becomes overly confident
- Poor calibration

**Optimal Dropout (0.1-0.3):**
- Good balance between prediction accuracy and uncertainty quantification
- Better calibrated uncertainty estimates

**Very High Dropout (> 0.5):**
- May hurt prediction accuracy
- Epistemic uncertainty may be overestimated
- Training becomes unstable

## Assessment Criteria

**Code Quality (40%):**
- Correct implementation of uncertainty quantification
- Proper PyTorch usage and tensor operations
- Clean, readable code with appropriate comments

**Understanding (35%):**
- Correct separation of aleatoric and epistemic uncertainty
- Proper loss function implementation
- Understanding of Monte Carlo Dropout

**Analysis (25%):**
- Insightful answers to conceptual questions
- Understanding of uncertainty behavior
- Recognition of practical implications

## Learning Outcomes

Upon completing this exercise, students should understand:
- How to implement uncertainty quantification in neural networks
- The difference between aleatoric and epistemic uncertainty
- Monte Carlo Dropout as an approximation to Bayesian inference
- How to evaluate and visualize uncertainty estimates
- Practical considerations in uncertainty-aware deep learning