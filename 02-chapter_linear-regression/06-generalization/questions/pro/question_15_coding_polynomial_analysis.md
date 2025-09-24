# Question 15: Coding - Polynomial Curve Fitting with Generalization Analysis

## Question Details
- **Question Number:** 15
- **Type:** Python Programming with PyTorch
- **Difficulty Level:** Medium to Hard
- **Estimated Time:** 25 minutes

## Learning Objective
Test ability to implement polynomial regression, analyze overfitting/underfitting through empirical results, and apply model selection principles in code.

## Question Text
You are tasked with implementing a polynomial curve fitting experiment similar to the one described in the d2l.ai generalization chapter. 

**Given:** A dataset of 100 data points generated from a true polynomial function with added noise.

**Tasks:**
1. **Implement polynomial regression** for degrees 1, 3, 5, 7, 9, and 15
2. **Split the data** into training (60%), validation (20%), and test (20%) sets  
3. **Train each model** and record training and validation errors
4. **Analyze the results** to identify optimal model complexity
5. **Implement K-fold cross-validation** for the top 2 models

**Complete the following code template:**

```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split, KFold

# Generate synthetic dataset
def generate_data(n_samples=100, noise_std=0.3):
    \"\"\"Generate data from a true polynomial with noise\"\"\"
    np.random.seed(42)
    x = np.random.uniform(-1, 1, n_samples)
    # True function: y = 1.5x^3 - 2x^2 + 0.5x + 0.1
    y_true = 1.5 * x**3 - 2 * x**2 + 0.5 * x + 0.1
    y = y_true + np.random.normal(0, noise_std, n_samples)
    return x, y

# TODO: Implement polynomial regression class
class PolynomialRegression(nn.Module):
    def __init__(self, degree):
        super(PolynomialRegression, self).__init__()
        # YOUR CODE HERE
        pass
    
    def forward(self, x):
        # YOUR CODE HERE
        pass

# TODO: Implement training function
def train_polynomial_model(X_train, y_train, degree, num_epochs=1000, lr=0.01):
    \"\"\"Train polynomial regression model and return training history\"\"\"
    # YOUR CODE HERE
    pass

# TODO: Implement evaluation function
def evaluate_model(model, X, y):
    \"\"\"Evaluate model and return MSE\"\"\"
    # YOUR CODE HERE
    pass

# TODO: Implement k-fold cross-validation
def k_fold_cv(X, y, degree, k=5):
    \"\"\"Perform k-fold cross-validation\"\"\"
    # YOUR CODE HERE
    pass

# Main experiment
def main():
    # Generate data
    x, y = generate_data()
    
    # TODO: Split data into train/validation/test
    
    # TODO: Test different polynomial degrees
    degrees = [1, 3, 5, 7, 9, 15]
    results = {}
    
    for degree in degrees:
        # YOUR CODE HERE: Train model and record errors
        pass
    
    # TODO: Print results and identify optimal degree
    
    # TODO: Perform k-fold CV on best 2 models
    
    # TODO: Make final recommendation

if __name__ == "__main__":
    main()
```

**Additionally, answer these conceptual questions:**

6. **Based on your results, which polynomial degree would you select and why?**
7. **Explain what you observe as the polynomial degree increases.**
8. **How do your K-fold CV results compare to single validation set results?**

## Correct Answer

### Complete Implementation:

```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split, KFold

def generate_data(n_samples=100, noise_std=0.3):
    """Generate data from a true polynomial with noise"""
    np.random.seed(42)
    x = np.random.uniform(-1, 1, n_samples)
    # True function: y = 1.5x^3 - 2x^2 + 0.5x + 0.1
    y_true = 1.5 * x**3 - 2 * x**2 + 0.5 * x + 0.1
    y = y_true + np.random.normal(0, noise_std, n_samples)
    return x, y

class PolynomialRegression(nn.Module):
    def __init__(self, degree):
        super(PolynomialRegression, self).__init__()
        self.degree = degree
        self.linear = nn.Linear(degree + 1, 1)  # degree+1 coefficients for polynomial
        
    def forward(self, x):
        # Create polynomial features: [1, x, x^2, ..., x^degree]
        features = torch.stack([x**i for i in range(self.degree + 1)], dim=1)
        return self.linear(features).squeeze()

def train_polynomial_model(X_train, y_train, degree, num_epochs=1000, lr=0.01):
    """Train polynomial regression model and return training history"""
    model = PolynomialRegression(degree)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Convert to tensors
    X_tensor = torch.FloatTensor(X_train.reshape(-1, 1)).squeeze()
    y_tensor = torch.FloatTensor(y_train)
    
    train_losses = []
    
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        predictions = model(X_tensor)
        loss = criterion(predictions, y_tensor)
        loss.backward()
        optimizer.step()
        
        if epoch % 100 == 0:
            train_losses.append(loss.item())
    
    return model, train_losses

def evaluate_model(model, X, y):
    """Evaluate model and return MSE"""
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X.reshape(-1, 1)).squeeze()
        y_tensor = torch.FloatTensor(y)
        predictions = model(X_tensor)
        mse = nn.MSELoss()(predictions, y_tensor)
    return mse.item()

def k_fold_cv(X, y, degree, k=5):
    """Perform k-fold cross-validation"""
    kfold = KFold(n_splits=k, shuffle=True, random_state=42)
    cv_scores = []
    
    for train_idx, val_idx in kfold.split(X):
        X_fold_train, X_fold_val = X[train_idx], X[val_idx]
        y_fold_train, y_fold_val = y[train_idx], y[val_idx]
        
        model, _ = train_polynomial_model(X_fold_train, y_fold_train, degree)
        val_error = evaluate_model(model, X_fold_val, y_fold_val)
        cv_scores.append(val_error)
    
    return np.mean(cv_scores), np.std(cv_scores)

def main():
    # Generate data
    x, y = generate_data()
    
    # Split data into train/validation/test (60%/20%/20%)
    X_temp, X_test, y_temp, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42  # 0.25 * 0.8 = 0.2 of total
    )
    
    print("Dataset sizes:")
    print(f"Training: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    
    # Test different polynomial degrees
    degrees = [1, 3, 5, 7, 9, 15]
    results = {}
    
    print("\nPolynomial Degree Analysis:")
    print("Degree | Train MSE | Val MSE | Generalization Gap")
    print("-" * 45)
    
    for degree in degrees:
        model, _ = train_polynomial_model(X_train, y_train, degree)
        
        train_mse = evaluate_model(model, X_train, y_train)
        val_mse = evaluate_model(model, X_val, y_val)
        gap = val_mse - train_mse
        
        results[degree] = {
            'train_mse': train_mse,
            'val_mse': val_mse,
            'gap': gap,
            'model': model
        }
        
        print(f"{degree:6d} | {train_mse:8.4f} | {val_mse:7.4f} | {gap:15.4f}")
    
    # Find optimal degree (lowest validation MSE)
    best_degree = min(results.keys(), key=lambda d: results[d]['val_mse'])
    second_best = sorted(results.keys(), key=lambda d: results[d]['val_mse'])[1]
    
    print(f"\nBest degree based on validation MSE: {best_degree}")
    print(f"Second best degree: {second_best}")
    
    # Perform k-fold CV on best 2 models
    print("\n5-Fold Cross-Validation Results:")
    print("Degree | CV Mean MSE | CV Std MSE")
    print("-" * 35)
    
    for degree in [best_degree, second_best]:
        cv_mean, cv_std = k_fold_cv(X_temp, y_temp, degree)  # Use train+val for CV
        print(f"{degree:6d} | {cv_mean:10.4f} | {cv_std:9.4f}")
    
    # Final evaluation on test set
    print(f"\nFinal Test Set Evaluation (Degree {best_degree}):")
    best_model = results[best_degree]['model']
    test_mse = evaluate_model(best_model, X_test, y_test)
    print(f"Test MSE: {test_mse:.4f}")
    
    return results

if __name__ == "__main__":
    results = main()
```

### Conceptual Questions:

**6. Model Selection:**
Based on validation MSE, I would select degree 3, as it likely shows:
- Low validation error (close to the true polynomial degree)
- Reasonable generalization gap
- Good balance between bias and variance

**7. Polynomial Degree Observations:**
As degree increases:
- **Training MSE decreases monotonically** (higher degree can always fit training data better)
- **Validation MSE follows U-shaped curve** (decreases initially, then increases due to overfitting)
- **Generalization gap increases** for high degrees (overfitting becomes severe)

**8. K-fold vs Single Validation:**
K-fold CV provides:
- **More robust estimates** by averaging across multiple splits
- **Better use of limited data** (all samples used for both training and validation)
- **Confidence intervals** through standard deviation across folds
- **Less sensitive to particular train/val split**

## Detailed Explanation

**Key implementation concepts:**
- **Polynomial features:** Creating x^0, x^1, ..., x^d features
- **PyTorch model:** Linear layer with polynomial feature engineering
- **Train/val/test splitting:** Proper data management for unbiased evaluation
- **Cross-validation:** Multiple model training for robust estimates

**Expected results pattern:**
- Degree 1: High bias (underfitting)
- Degree 3: Optimal (matches true function)
- Degrees 5, 7, 9: Increasing overfitting
- Degree 15: Severe overfitting

**Learning reinforcement:**
- Empirically demonstrates overfitting/underfitting concepts
- Shows model selection in practice
- Illustrates value of cross-validation
- Connects theory to implementation

## Related Concepts
- Bias-variance trade-off
- Model complexity selection
- Cross-validation methodology
- PyTorch implementation patterns

## Reference to Source Material
Implements the polynomial curve fitting example from d2l.ai Chapter 3.6, demonstrating the relationship between model complexity and generalization performance.