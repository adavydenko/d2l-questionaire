# Question 19: Code Debug and Implementation

**Question Type**: Code Debugging and Implementation  
**Difficulty Level**: Medium to Hard  
**Learning Objective**: Test practical implementation skills and debugging of weight decay code

## Question Text

You're reviewing a colleague's implementation of weight decay for a linear regression model. The code has several bugs and issues that need to be fixed.

**Part A: Bug Identification**

Identify all the bugs in this weight decay implementation:

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class LinearRegressionWithDecay:
    def __init__(self, input_size, learning_rate=0.01, weight_decay=0.01):
        self.model = nn.Linear(input_size, 1)
        self.lr = learning_rate
        self.weight_decay = weight_decay
        self.optimizer = optim.SGD(self.model.parameters(), lr=self.lr)
    
    def l2_penalty(self, weights):
        return (weights ** 2).sum()
    
    def train_step(self, X, y):
        # Forward pass
        predictions = self.model(X)
        
        # Compute main loss
        mse_loss = nn.MSELoss()(predictions, y)
        
        # Add L2 penalty
        penalty = self.weight_decay * self.l2_penalty(self.model.weight)
        total_loss = mse_loss + penalty
        
        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        
        return total_loss.item()
    
    def predict(self, X):
        with torch.no_grad():
            return self.model(X)

# Training loop
def train_model(model, X_train, y_train, epochs=100):
    X_train = torch.FloatTensor(X_train)
    y_train = torch.FloatTensor(y_train)
    
    losses = []
    for epoch in range(epochs):
        loss = model.train_step(X_train, y_train)
        losses.append(loss)
        
        if epoch % 20 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")
    
    return losses

# Generate synthetic data
np.random.seed(42)
X = np.random.randn(100, 5)
y = np.random.randn(100)

# Train model
model = LinearRegressionWithDecay(input_size=5, weight_decay=0.01)
losses = train_model(model, X, y, epochs=200)
```

**Part B: Code Correction**

Provide the corrected version of the code.

**Part C: Implementation Extension**

Extend the corrected code to:
1. Add validation set evaluation
2. Implement different regularization for weights vs bias
3. Add learning rate scheduling
4. Include proper data normalization

**Part D: Performance Analysis**

Write code to:
1. Compare performance with and without weight decay
2. Plot the effect of different weight decay values
3. Analyze the learned weights

## Complete Answer

**Part A: Bug Identification**

**Bugs identified**:

1. **Missing weight decay in optimizer**: The optimizer doesn't include weight_decay parameter
2. **Incorrect L2 penalty calculation**: Should divide by 2 for mathematical correctness
3. **Missing bias regularization consideration**: Code doesn't handle whether to regularize bias
4. **Shape mismatch in target**: y should be reshaped to match prediction dimensions
5. **Manual regularization + optimizer weight decay**: Using both manual penalty and optimizer weight decay would double the regularization
6. **No data normalization**: Input features aren't normalized
7. **No validation set**: Can't monitor overfitting
8. **Fixed random seed without model initialization**: Model weights have random initialization that's not controlled

**Part B: Code Correction**

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class LinearRegressionWithDecay:
    def __init__(self, input_size, learning_rate=0.01, weight_decay=0.01, 
                 regularize_bias=False, device='cpu'):
        self.device = device
        self.model = nn.Linear(input_size, 1).to(device)
        self.lr = learning_rate
        self.weight_decay = weight_decay
        self.regularize_bias = regularize_bias
        
        # Initialize weights properly
        nn.init.normal_(self.model.weight, mean=0, std=0.01)
        nn.init.constant_(self.model.bias, 0)
        
        # Configure optimizer with weight decay
        if regularize_bias:
            # Apply weight decay to all parameters
            self.optimizer = optim.SGD(
                self.model.parameters(), 
                lr=self.lr, 
                weight_decay=self.weight_decay
            )
        else:
            # Apply weight decay only to weights, not bias
            self.optimizer = optim.SGD([
                {'params': self.model.weight, 'weight_decay': self.weight_decay},
                {'params': self.model.bias, 'weight_decay': 0}
            ], lr=self.lr)
    
    def forward(self, X):
        return self.model(X)
    
    def train_step(self, X, y):
        # Ensure X and y are on correct device
        X = X.to(self.device)
        y = y.to(self.device)
        
        # Forward pass
        predictions = self.forward(X)
        
        # Compute loss (MSE)
        loss = nn.MSELoss()(predictions, y)
        
        # Backward pass (optimizer handles weight decay automatically)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def evaluate(self, X, y):
        """Evaluate model without updating parameters"""
        self.model.eval()
        with torch.no_grad():
            X = X.to(self.device)
            y = y.to(self.device)
            predictions = self.forward(X)
            loss = nn.MSELoss()(predictions, y)
        self.model.train()
        return loss.item()
    
    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            X = X.to(self.device)
            predictions = self.forward(X)
        self.model.train()
        return predictions.cpu()
    
    def get_weight_norm(self):
        """Get L2 norm of weights for monitoring"""
        return torch.norm(self.model.weight).item()

class LRScheduler:
    """Simple learning rate scheduler"""
    def __init__(self, optimizer, factor=0.5, patience=10):
        self.optimizer = optimizer
        self.factor = factor
        self.patience = patience
        self.best_loss = float('inf')
        self.wait = 0
    
    def step(self, val_loss):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.wait = 0
        else:
            self.wait += 1
            
        if self.wait >= self.patience:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] *= self.factor
            self.wait = 0
            return True  # Learning rate was reduced
        return False

def prepare_data(X, y, test_size=0.2, random_state=42):
    """Prepare and normalize data"""
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Normalize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert to tensors with proper shapes
    X_train_tensor = torch.FloatTensor(X_train_scaled)
    X_test_tensor = torch.FloatTensor(X_test_scaled)
    y_train_tensor = torch.FloatTensor(y_train.reshape(-1, 1))
    y_test_tensor = torch.FloatTensor(y_test.reshape(-1, 1))
    
    return X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor, scaler
```

**Part C: Implementation Extension**

```python
def train_model_extended(model, X_train, y_train, X_val, y_val, 
                        epochs=200, early_stopping_patience=20):
    """Extended training with validation and learning rate scheduling"""
    
    # Initialize scheduler
    scheduler = LRScheduler(model.optimizer, factor=0.8, patience=10)
    
    # Track metrics
    train_losses = []
    val_losses = []
    weight_norms = []
    learning_rates = []
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training step
        train_loss = model.train_step(X_train, y_train)
        train_losses.append(train_loss)
        
        # Validation step
        val_loss = model.evaluate(X_val, y_val)
        val_losses.append(val_loss)
        
        # Track weight norms
        weight_norms.append(model.get_weight_norm())
        
        # Track learning rate
        current_lr = model.optimizer.param_groups[0]['lr']
        learning_rates.append(current_lr)
        
        # Learning rate scheduling
        lr_reduced = scheduler.step(val_loss)
        if lr_reduced:
            print(f"Learning rate reduced to {current_lr:.6f} at epoch {epoch}")
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model state
            best_model_state = model.model.state_dict().copy()
        else:
            patience_counter += 1
            
        if patience_counter >= early_stopping_patience:
            print(f"Early stopping at epoch {epoch}")
            # Restore best model
            model.model.load_state_dict(best_model_state)
            break
        
        # Logging
        if epoch % 20 == 0:
            print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Weight Norm: {weight_norms[-1]:.4f} | "
                  f"LR: {current_lr:.6f}")
    
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'weight_norms': weight_norms,
        'learning_rates': learning_rates
    }

def create_synthetic_data(n_samples=1000, n_features=10, noise_level=0.1, random_state=42):
    """Create synthetic regression data with known ground truth"""
    np.random.seed(random_state)
    
    # Generate features
    X = np.random.randn(n_samples, n_features)
    
    # Generate true weights (sparse for interesting regularization effects)
    true_weights = np.random.randn(n_features)
    true_weights[n_features//2:] = 0  # Make half the weights zero
    true_bias = 0.5
    
    # Generate targets
    y = X @ true_weights + true_bias + noise_level * np.random.randn(n_samples)
    
    return X, y, true_weights, true_bias
```

**Part D: Performance Analysis**

```python
def compare_regularization_effects(X, y, weight_decay_values, n_runs=5):
    """Compare different weight decay values"""
    results = {}
    
    for wd in weight_decay_values:
        print(f"\nTesting weight decay = {wd}")
        
        run_results = {
            'train_losses': [],
            'val_losses': [],
            'final_train_loss': [],
            'final_val_loss': [],
            'final_weight_norm': []
        }
        
        for run in range(n_runs):
            # Prepare data
            X_train, X_test, y_train, y_test, scaler = prepare_data(X, y, random_state=run)
            
            # Create model
            model = LinearRegressionWithDecay(
                input_size=X.shape[1], 
                learning_rate=0.01,
                weight_decay=wd,
                regularize_bias=False
            )
            
            # Train model
            history = train_model_extended(
                model, X_train, y_train, X_test, y_test, 
                epochs=150, early_stopping_patience=15
            )
            
            # Store results
            run_results['train_losses'].append(history['train_losses'])
            run_results['val_losses'].append(history['val_losses'])
            run_results['final_train_loss'].append(history['train_losses'][-1])
            run_results['final_val_loss'].append(history['val_losses'][-1])
            run_results['final_weight_norm'].append(history['weight_norms'][-1])
        
        results[wd] = run_results
    
    return results

def plot_regularization_analysis(results, true_weights):
    """Plot comprehensive analysis of regularization effects"""
    plt.figure(figsize=(15, 12))
    
    weight_decays = list(results.keys())
    
    # Plot 1: Final losses vs weight decay
    plt.subplot(2, 3, 1)
    train_means = [np.mean(results[wd]['final_train_loss']) for wd in weight_decays]
    train_stds = [np.std(results[wd]['final_train_loss']) for wd in weight_decays]
    val_means = [np.mean(results[wd]['final_val_loss']) for wd in weight_decays]
    val_stds = [np.std(results[wd]['final_val_loss']) for wd in weight_decays]
    
    plt.errorbar(weight_decays, train_means, yerr=train_stds, label='Train Loss', marker='o')
    plt.errorbar(weight_decays, val_means, yerr=val_stds, label='Val Loss', marker='s')
    plt.xlabel('Weight Decay')
    plt.ylabel('Final Loss')
    plt.title('Final Loss vs Weight Decay')
    plt.legend()
    plt.xscale('log')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Weight norms vs weight decay
    plt.subplot(2, 3, 2)
    norm_means = [np.mean(results[wd]['final_weight_norm']) for wd in weight_decays]
    norm_stds = [np.std(results[wd]['final_weight_norm']) for wd in weight_decays]
    
    plt.errorbar(weight_decays, norm_means, yerr=norm_stds, marker='o', color='red')
    plt.xlabel('Weight Decay')
    plt.ylabel('Final Weight Norm')
    plt.title('Weight Norm vs Weight Decay')
    plt.xscale('log')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Overfitting gap (val_loss - train_loss)
    plt.subplot(2, 3, 3)
    gaps = [np.array(results[wd]['final_val_loss']) - np.array(results[wd]['final_train_loss']) 
            for wd in weight_decays]
    gap_means = [np.mean(gap) for gap in gaps]
    gap_stds = [np.std(gap) for gap in gaps]
    
    plt.errorbar(weight_decays, gap_means, yerr=gap_stds, marker='o', color='green')
    plt.xlabel('Weight Decay')
    plt.ylabel('Overfitting Gap')
    plt.title('Overfitting Gap vs Weight Decay')
    plt.xscale('log')
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Learning curves for different weight decays
    plt.subplot(2, 3, 4)
    for i, wd in enumerate(weight_decays[:4]):  # Show only first 4 to avoid clutter
        # Average learning curves across runs
        train_curves = np.array(results[wd]['train_losses'])
        val_curves = np.array(results[wd]['val_losses'])
        
        train_mean = np.mean(train_curves, axis=0)
        val_mean = np.mean(val_curves, axis=0)
        
        epochs = range(len(train_mean))
        plt.plot(epochs, train_mean, '--', alpha=0.7, label=f'Train WD={wd}')
        plt.plot(epochs, val_mean, '-', alpha=0.7, label=f'Val WD={wd}')
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Learning Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 5: Weight decay vs generalization performance
    plt.subplot(2, 3, 5)
    generalization_scores = [val_means[i] for i in range(len(weight_decays))]
    plt.semilogx(weight_decays, generalization_scores, 'o-', color='purple')
    plt.xlabel('Weight Decay')
    plt.ylabel('Validation Loss')
    plt.title('Generalization Performance')
    plt.grid(True, alpha=0.3)
    
    # Plot 6: Bias-Variance Analysis (if we have true weights)
    plt.subplot(2, 3, 6)
    if true_weights is not None:
        # This would require multiple dataset samples to compute properly
        # For now, show weight recovery quality
        plt.text(0.5, 0.5, 'Weight Recovery Analysis\n(Would compare learned\nweights to true weights)', 
                ha='center', va='center', transform=plt.gca().transAxes,
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    plt.tight_layout()
    plt.show()

# Main execution code
if __name__ == "__main__":
    # Generate synthetic data
    X, y, true_weights, true_bias = create_synthetic_data(
        n_samples=1000, n_features=10, noise_level=0.1
    )
    
    print("Generated synthetic data:")
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"True weights (first 5): {true_weights[:5]}")
    print(f"True bias: {true_bias}")
    
    # Test different weight decay values
    weight_decay_values = [0.0, 0.001, 0.01, 0.1, 1.0]
    
    print("\nRunning regularization comparison...")
    results = compare_regularization_effects(X, y, weight_decay_values, n_runs=3)
    
    # Plot results
    plot_regularization_analysis(results, true_weights)
    
    # Print summary statistics
    print("\n" + "="*50)
    print("REGULARIZATION ANALYSIS SUMMARY")
    print("="*50)
    
    for wd in weight_decay_values:
        train_loss = np.mean(results[wd]['final_train_loss'])
        val_loss = np.mean(results[wd]['final_val_loss'])
        weight_norm = np.mean(results[wd]['final_weight_norm'])
        overfitting_gap = val_loss - train_loss
        
        print(f"Weight Decay {wd:6.3f}: "
              f"Train={train_loss:.4f}, Val={val_loss:.4f}, "
              f"Gap={overfitting_gap:.4f}, Norm={weight_norm:.4f}")
    
    # Find optimal weight decay
    best_wd = min(weight_decay_values, 
                  key=lambda wd: np.mean(results[wd]['final_val_loss']))
    print(f"\nOptimal weight decay: {best_wd}")
```

**Expected Output Analysis:**

1. **Without weight decay (λ=0)**: Higher weight norms, potential overfitting
2. **With moderate weight decay (λ=0.01)**: Better generalization, controlled weight magnitudes
3. **With high weight decay (λ=1.0)**: Possible underfitting, very small weights

The corrected code addresses all identified bugs and provides a comprehensive framework for analyzing weight decay effects.

## Estimated Time
35-45 minutes

## Related Concepts
- PyTorch implementation
- Optimizer configuration
- Data preprocessing
- Model validation
- Learning rate scheduling
- Early stopping
- Performance analysis
- Statistical evaluation