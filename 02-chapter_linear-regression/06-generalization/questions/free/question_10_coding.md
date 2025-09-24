# Question 10: Cross-Validation Implementation

**Question Type:** Coding Exercise  
**Difficulty Level:** Medium-Hard  
**Learning Objective:** Implement and apply cross-validation to compare model complexities
**Estimated Time:** 15-20 minutes

## Question:
Complete the following Python code to implement K-fold cross-validation for polynomial regression. The code should compare different polynomial degrees and identify the best degree based on validation performance.

```python
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

# Generate synthetic data
np.random.seed(42)
n_samples = 200
X = np.random.uniform(-2, 2, n_samples)
y = 2 * X**2 + 0.5 * X + 1 + np.random.normal(0, 0.3, n_samples)

class PolynomialRegression(nn.Module):
    def __init__(self, degree):
        super().__init__()
        self.degree = degree
        self.linear = nn.Linear(degree + 1, 1, bias=False)
    
    def forward(self, x):
        # TODO: Create polynomial features [1, x, x^2, ..., x^degree]
        # Hint: Use torch.pow() and torch.cat()
        features = []
        for i in range(self.degree + 1):
            # YOUR CODE HERE
            pass
        poly_features = torch.cat(features, dim=1)
        return self.linear(poly_features)

def train_model(model, X_train, y_train, epochs=1000, lr=0.01):
    """Train polynomial regression model"""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    X_tensor = torch.FloatTensor(X_train).reshape(-1, 1)
    y_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
    
    for epoch in range(epochs):
        # TODO: Implement training loop
        # YOUR CODE HERE
        pass
    
    return model

def evaluate_model(model, X_val, y_val):
    """Evaluate model and return MSE loss"""
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_val).reshape(-1, 1)
        y_tensor = torch.FloatTensor(y_val).reshape(-1, 1)
        # TODO: Calculate and return validation loss
        # YOUR CODE HERE
        pass

def k_fold_cv(X, y, degrees, k=5):
    """Perform k-fold cross-validation for different polynomial degrees"""
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    results = {}
    
    for degree in degrees:
        fold_errors = []
        
        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # TODO: Create, train, and evaluate model
            # YOUR CODE HERE
            pass
            
        results[degree] = {
            'mean_error': np.mean(fold_errors),
            'std_error': np.std(fold_errors)
        }
    
    return results

# Test the implementation
degrees = [1, 2, 3, 5, 8, 10]
results = k_fold_cv(X, y, degrees)

# TODO: Print results and identify best degree
# YOUR CODE HERE
```

**Tasks:**
1. Complete the `forward` method in `PolynomialRegression`
2. Implement the training loop in `train_model`
3. Complete the evaluation function
4. Fill in the cross-validation logic
5. Add code to print results and identify the best polynomial degree

## Correct Answer:

```python
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

# Generate synthetic data
np.random.seed(42)
n_samples = 200
X = np.random.uniform(-2, 2, n_samples)
y = 2 * X**2 + 0.5 * X + 1 + np.random.normal(0, 0.3, n_samples)

class PolynomialRegression(nn.Module):
    def __init__(self, degree):
        super().__init__()
        self.degree = degree
        self.linear = nn.Linear(degree + 1, 1, bias=False)
    
    def forward(self, x):
        # Create polynomial features [1, x, x^2, ..., x^degree]
        features = []
        for i in range(self.degree + 1):
            features.append(torch.pow(x, i))
        poly_features = torch.cat(features, dim=1)
        return self.linear(poly_features)

def train_model(model, X_train, y_train, epochs=1000, lr=0.01):
    """Train polynomial regression model"""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    X_tensor = torch.FloatTensor(X_train).reshape(-1, 1)
    y_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        predictions = model(X_tensor)
        loss = criterion(predictions, y_tensor)
        loss.backward()
        optimizer.step()
    
    return model

def evaluate_model(model, X_val, y_val):
    """Evaluate model and return MSE loss"""
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_val).reshape(-1, 1)
        y_tensor = torch.FloatTensor(y_val).reshape(-1, 1)
        predictions = model(X_tensor)
        mse_loss = nn.MSELoss()(predictions, y_tensor)
        return mse_loss.item()

def k_fold_cv(X, y, degrees, k=5):
    """Perform k-fold cross-validation for different polynomial degrees"""
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    results = {}
    
    for degree in degrees:
        fold_errors = []
        
        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Create, train, and evaluate model
            model = PolynomialRegression(degree)
            model = train_model(model, X_train, y_train)
            val_error = evaluate_model(model, X_val, y_val)
            fold_errors.append(val_error)
            
        results[degree] = {
            'mean_error': np.mean(fold_errors),
            'std_error': np.std(fold_errors)
        }
    
    return results

# Test the implementation
degrees = [1, 2, 3, 5, 8, 10]
results = k_fold_cv(X, y, degrees)

# Print results and identify best degree
print("Cross-Validation Results:")
print("Degree | Mean Error ± Std")
print("-" * 25)

best_degree = None
best_error = float('inf')

for degree in degrees:
    mean_err = results[degree]['mean_error']
    std_err = results[degree]['std_error']
    print(f"{degree:6} | {mean_err:.4f} ± {std_err:.4f}")
    
    if mean_err < best_error:
        best_error = mean_err
        best_degree = degree

print(f"\nBest degree: {best_degree} (Error: {best_error:.4f})")

# Expected output shows degree 2 performs best (since true function is quadratic)
```

## Detailed Explanation:

### Key Implementation Points:

1. **Polynomial Features:** The `forward` method creates polynomial features using `torch.pow(x, i)` for powers 0 to degree.

2. **Training Loop:** Standard PyTorch training with gradient descent: zero gradients, forward pass, loss calculation, backward pass, parameter update.

3. **Model Evaluation:** Uses `model.eval()` and `torch.no_grad()` for proper evaluation mode.

4. **Cross-Validation:** Splits data into k folds, trains on k-1 folds, validates on remaining fold, repeats k times.

### Expected Results:
- **Degree 2** should have lowest error (matches true quadratic function)
- **Degree 1** should have higher error (underfitting)
- **Degrees > 2** should have increasing error due to overfitting with limited data

### Learning Outcomes:
- Practical implementation of bias-variance tradeoff
- Understanding cross-validation methodology
- Experience with model selection in practice
- Connecting theory (polynomial complexity) to implementation

## Related Concepts:
- K-fold cross-validation
- PyTorch model implementation
- Polynomial regression
- Model selection via validation