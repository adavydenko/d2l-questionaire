# Question 10: Coding Exercise (Medium to Hard)

## Question Type
**Practical Coding Implementation**

## Difficulty Level
**Medium to Hard**

## Learning Objective
Students will demonstrate the ability to implement, debug, and extend linear regression using PyTorch's high-level APIs, while handling real-world data challenges.

## Estimated Time
**25-30 minutes**

## Question Text
You are given a partially implemented linear regression model for predicting house prices. The implementation has several bugs and missing components that you need to fix and complete.

**Starter Code:**
```python
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

class HousePriceRegression(nn.Module):
    def __init__(self, input_features, learning_rate=0.01):
        super().__init__()
        self.lr = learning_rate
        
        # TODO: Implement the network layer
        self.net = None
        
        # TODO: Initialize weights properly
        
    def forward(self, X):
        # TODO: Implement forward pass
        pass
        
    def compute_loss(self, y_pred, y_true):
        # TODO: Implement loss computation
        pass
    
    def configure_optimizer(self):
        # TODO: Configure optimizer
        pass

def train_model(model, train_loader, num_epochs=10):
    optimizer = model.configure_optimizer()
    
    for epoch in range(num_epochs):
        total_loss = 0
        for batch_X, batch_y in train_loader:
            
            # TODO: Complete training loop
            # - Forward pass
            # - Loss computation  
            # - Backward pass
            # - Parameter update
            
            pass
            
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(train_loader):.4f}")

# Sample data generation (DO NOT MODIFY)
def generate_house_data(n_samples=1000):
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Features: [size_sqft, bedrooms, bathrooms, age_years]
    X = np.random.randn(n_samples, 4)
    X[:, 0] = X[:, 0] * 500 + 2000  # size: 1000-3000 sqft
    X[:, 1] = np.random.randint(1, 6, n_samples)  # bedrooms: 1-5
    X[:, 2] = np.random.randint(1, 4, n_samples)  # bathrooms: 1-3  
    X[:, 3] = np.random.randint(1, 50, n_samples)  # age: 1-50 years
    
    # True relationship (DO NOT MODIFY)
    true_weights = np.array([150, 5000, 3000, -1000])  # price per sqft, bedroom, bathroom, age
    true_bias = 50000
    
    y = X @ true_weights + true_bias + np.random.normal(0, 10000, n_samples)
    
    return torch.FloatTensor(X), torch.FloatTensor(y).unsqueeze(1)
```

**Part A (8 points):** Complete the implementation by filling in all TODO sections. Your implementation should:
1. Use appropriate PyTorch layers and initialization
2. Implement MSE loss
3. Use SGD optimizer with the specified learning rate
4. Complete the training loop with proper gradient handling

**Part B (4 points):** After training, add a method to the class that:
1. Compares the learned parameters with the true parameters
2. Computes and returns the percentage error for each parameter
3. Prints a formatted comparison table

**Part C (3 points):** The model isn't converging well. Debug the issue by:
1. Identifying the likely cause of poor convergence
2. Implementing a solution (feature scaling or learning rate adjustment)
3. Explaining why your solution works

## Expected Answer

### Part A (8 points)

**Complete Implementation:**

```python
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

class HousePriceRegression(nn.Module):
    def __init__(self, input_features, learning_rate=0.01):
        super().__init__()
        self.lr = learning_rate
        
        # Network layer - LazyLinear automatically infers input dimension
        self.net = nn.LazyLinear(1)
        
        # Proper weight initialization
        self.init_weights()
        
    def init_weights(self):
        """Initialize weights with small random values"""
        # Note: For LazyLinear, we'll initialize after first forward pass
        # or we can do it in a hook, but simpler approach:
        def init_lazy_weights(m):
            if isinstance(m, nn.LazyLinear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.bias)
        
        # This will be called after first forward pass for LazyLinear
        self.apply(init_lazy_weights)
        
    def forward(self, X):
        """Forward pass through the network"""
        return self.net(X)
        
    def compute_loss(self, y_pred, y_true):
        """Compute Mean Squared Error loss"""
        loss_fn = nn.MSELoss()
        return loss_fn(y_pred, y_true)
    
    def configure_optimizer(self):
        """Configure SGD optimizer"""
        return torch.optim.SGD(self.parameters(), lr=self.lr)

def train_model(model, train_loader, num_epochs=10):
    optimizer = model.configure_optimizer()
    
    for epoch in range(num_epochs):
        total_loss = 0
        num_batches = 0
        
        for batch_X, batch_y in train_loader:
            
            # Forward pass
            y_pred = model(batch_X)
            
            # Loss computation
            loss = model.compute_loss(y_pred, batch_y)
            
            # Backward pass
            optimizer.zero_grad()  # Clear previous gradients
            loss.backward()        # Compute gradients
            
            # Parameter update
            optimizer.step()       # Update parameters
            
            total_loss += loss.item()
            num_batches += 1
            
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

# Usage example:
X, y = generate_house_data(1000)
dataset = TensorDataset(X, y)
train_loader = DataLoader(dataset, batch_size=64, shuffle=True)

model = HousePriceRegression(input_features=4, learning_rate=0.01)
train_model(model, train_loader, num_epochs=20)
```

### Part B (4 points)

**Parameter Comparison Method:**

```python
def compare_parameters(self, true_weights, true_bias):
    """
    Compare learned parameters with true parameters
    
    Args:
        true_weights: numpy array of true weights
        true_bias: float, true bias value
        
    Returns:
        dict: Dictionary with parameter errors and comparison data
    """
    
    # Get learned parameters
    learned_weights = self.net.weight.data.numpy().flatten()
    learned_bias = self.net.bias.data.numpy()[0]
    
    # Convert true parameters to numpy arrays for easier handling
    true_weights = np.array(true_weights)
    
    # Compute percentage errors
    weight_errors = np.abs((learned_weights - true_weights) / true_weights) * 100
    bias_error = abs((learned_bias - true_bias) / true_bias) * 100
    
    # Create comparison table
    print("\n" + "="*60)
    print("PARAMETER COMPARISON")
    print("="*60)
    print(f"{'Parameter':<15} {'True Value':<12} {'Learned Value':<15} {'Error %':<10}")
    print("-"*60)
    
    feature_names = ['Size (sqft)', 'Bedrooms', 'Bathrooms', 'Age (years)']
    for i, name in enumerate(feature_names):
        print(f"{name:<15} {true_weights[i]:<12.2f} {learned_weights[i]:<15.2f} {weight_errors[i]:<10.2f}%")
    
    print(f"{'Bias':<15} {true_bias:<12.2f} {learned_bias:<15.2f} {bias_error:<10.2f}%")
    print("="*60)
    
    # Return detailed results
    results = {
        'weight_errors': weight_errors,
        'bias_error': bias_error,
        'learned_weights': learned_weights,
        'learned_bias': learned_bias,
        'mean_weight_error': np.mean(weight_errors),
        'max_weight_error': np.max(weight_errors)
    }
    
    return results

# Add method to the class
HousePriceRegression.compare_parameters = compare_parameters

# Usage after training:
X, y = generate_house_data(1000)
true_weights = np.array([150, 5000, 3000, -1000])
true_bias = 50000

# Train model and compare
results = model.compare_parameters(true_weights, true_bias)
print(f"\nAverage parameter error: {results['mean_weight_error']:.2f}%")
```

### Part C (3 points)

**Debugging and Solution:**

**1. Identifying the Issue:**

The likely cause of poor convergence is **feature scaling problems**:

```python
# Analyze the feature scales
X, y = generate_house_data(1000)
print("Feature statistics:")
print(f"Size (sqft): mean={X[:, 0].mean():.2f}, std={X[:, 0].std():.2f}")
print(f"Bedrooms: mean={X[:, 1].mean():.2f}, std={X[:, 1].std():.2f}") 
print(f"Bathrooms: mean={X[:, 2].mean():.2f}, std={X[:, 2].std():.2f}")
print(f"Age: mean={X[:, 3].mean():.2f}, std={X[:, 3].std():.2f}")

# Output shows:
# Size (sqft): mean=2000.00, std=500.00  (large scale)
# Bedrooms: mean=3.00, std=1.41          (small scale)
# Bathrooms: mean=2.00, std=0.82         (small scale) 
# Age: mean=25.50, std=14.43             (medium scale)
```

**Problem:** Features have vastly different scales (sqft ~2000, bedrooms ~3), causing:
- Gradient dominated by large-scale features
- Slow convergence for small-scale features
- Unstable training dynamics

**2. Implementing the Solution:**

```python
from sklearn.preprocessing import StandardScaler

def train_model_improved(model, X, y, num_epochs=20, batch_size=64):
    """
    Improved training with feature scaling
    """
    
    # Solution 1: Feature scaling
    scaler = StandardScaler()
    X_scaled = torch.FloatTensor(scaler.fit_transform(X.numpy()))
    
    # Create data loader with scaled features
    dataset = TensorDataset(X_scaled, y)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Solution 2: Adjusted learning rate for scaled features
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)  # Higher LR for scaled data
    
    print("Training with feature scaling...")
    
    for epoch in range(num_epochs):
        total_loss = 0
        num_batches = 0
        
        for batch_X, batch_y in train_loader:
            # Forward pass
            y_pred = model(batch_X)
            loss = model.compute_loss(y_pred, batch_y)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")
        
        # Early convergence check
        if avg_loss < 1000:  # Good convergence for scaled data
            print(f"Converged early at epoch {epoch+1}")
            break
    
    return scaler  # Return scaler for inverse transform if needed

# Usage:
model_improved = HousePriceRegression(input_features=4, learning_rate=0.1)
scaler = train_model_improved(model_improved, X, y)
```

**3. Why the Solution Works:**

**Feature Scaling Benefits:**
- **Uniform gradients:** All features contribute equally to gradient computation
- **Faster convergence:** Optimizer can use larger learning rates safely
- **Numerical stability:** Prevents overflow/underflow in computations
- **Better parameter initialization:** Weights start in appropriate ranges

**Mathematical Explanation:**
```
Before scaling:
gradient_w1 ∝ X_size * error     (X_size ~ 2000)
gradient_w2 ∝ X_bedrooms * error (X_bedrooms ~ 3)

After scaling:
gradient_w1 ∝ X_size_scaled * error     (X_size_scaled ~ 0)
gradient_w2 ∝ X_bedrooms_scaled * error (X_bedrooms_scaled ~ 0)
```

**Expected Improvement:**
- Training loss decreases smoothly each epoch
- Parameter estimates much closer to true values
- Faster convergence (typically 10-20 epochs vs 100+ without scaling)
- More stable training across different random initializations

## Grading Rubric

**Part A (8 points):**
- 2 points: Correct network layer implementation with LazyLinear
- 1 point: Proper weight initialization
- 1 point: Correct forward pass
- 2 points: Proper loss computation using MSELoss
- 1 point: Correct optimizer configuration
- 1 point: Complete training loop with gradient handling

**Part B (4 points):**
- 2 points: Correct parameter extraction and comparison logic
- 1 point: Proper percentage error calculation
- 1 point: Clear, well-formatted output display

**Part C (3 points):**
- 1 point: Correct identification of convergence issue (feature scaling)
- 1 point: Proper implementation of solution (StandardScaler)
- 1 point: Clear explanation of why solution works

**Bonus Points:**
- Additional optimizations (learning rate scheduling, early stopping)
- Enhanced error analysis and visualization
- Robust handling of edge cases

## Related Concepts
- PyTorch model implementation
- Feature scaling and normalization
- Gradient descent optimization
- Training loop implementation
- Parameter initialization strategies
- Debugging ML training issues
- Performance optimization

## Reference to Material
Directly implements the PyTorch linear regression concepts from section 3.5.1, with practical extensions for real-world data challenges and debugging scenarios.