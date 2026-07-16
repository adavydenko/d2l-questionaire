# Question 13: Polynomial Overfitting Implementation (Coding)

**Question Type:** Programming Exercise  
**Difficulty Level:** Medium  
**Learning Objective:** Implement and observe overfitting behavior in polynomial regression  
**Estimated Time:** 15 minutes

## Question:
Implement a polynomial regression experiment to demonstrate the relationship between model complexity and overfitting. Your task is to complete the missing code and analyze the results.

```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Generate synthetic data
np.random.seed(42)
n_samples = 50
X = np.linspace(0, 1, n_samples).reshape(-1, 1)
# True function: y = sin(2πx) + noise
y = np.sin(2 * np.pi * X.flatten()) + 0.3 * np.random.normal(size=n_samples)

# Split data
train_size = int(0.7 * n_samples)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# TODO: Complete this function
def train_polynomial_model(X_train, y_train, degree):
    """
    Train a polynomial regression model of given degree.
    
    Args:
        X_train: Training features
        y_train: Training targets
        degree: Polynomial degree
    
    Returns:
        Trained model (sklearn Pipeline)
    """
    # Your code here
    pass

# TODO: Complete this function
def evaluate_model(model, X, y):
    """
    Evaluate model and return MSE.
    
    Args:
        model: Trained model
        X: Features
        y: True targets
    
    Returns:
        Mean squared error
    """
    # Your code here
    pass

# TODO: Complete the experiment
def overfitting_experiment():
    """
    Run polynomial overfitting experiment.
    Test degrees 1, 3, 9, 15 and plot training vs validation error.
    """
    degrees = [1, 3, 9, 15]
    train_errors = []
    test_errors = []
    
    for degree in degrees:
        # Your code here - train model and compute errors
        pass
    
    # Plot results
    plt.figure(figsize=(10, 6))
    plt.plot(degrees, train_errors, 'o-', label='Training Error', color='blue')
    plt.plot(degrees, test_errors, 'o-', label='Test Error', color='red')
    plt.xlabel('Polynomial Degree')
    plt.ylabel('Mean Squared Error')
    plt.title('Training vs Test Error by Model Complexity')
    plt.legend()
    plt.yscale('log')
    plt.show()
    
    return train_errors, test_errors

# TODO: Answer these questions based on your results
"""
Based on your implementation and results:

1. At what polynomial degree do you observe overfitting starting to occur?
2. What happens to the training error as degree increases?
3. What happens to the test error as degree increases?
4. Which degree would you choose for deployment and why?
"""
```

## Model Solution:

```python
def train_polynomial_model(X_train, y_train, degree):
    """
    Train a polynomial regression model of given degree.
    """
    model = Pipeline([
        ('poly', PolynomialFeatures(degree=degree)),
        ('linear', LinearRegression())
    ])
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X, y):
    """
    Evaluate model and return MSE.
    """
    y_pred = model.predict(X)
    return mean_squared_error(y, y_pred)

def overfitting_experiment():
    """
    Run polynomial overfitting experiment.
    """
    degrees = [1, 3, 9, 15]
    train_errors = []
    test_errors = []
    
    for degree in degrees:
        # Train model
        model = train_polynomial_model(X_train, y_train, degree)
        
        # Compute errors
        train_error = evaluate_model(model, X_train, y_train)
        test_error = evaluate_model(model, X_test, y_test)
        
        train_errors.append(train_error)
        test_errors.append(test_error)
        
        print(f"Degree {degree}: Train MSE = {train_error:.4f}, Test MSE = {test_error:.4f}")
    
    # Plot results (same as provided)
    plt.figure(figsize=(10, 6))
    plt.plot(degrees, train_errors, 'o-', label='Training Error', color='blue')
    plt.plot(degrees, test_errors, 'o-', label='Test Error', color='red')
    plt.xlabel('Polynomial Degree')
    plt.ylabel('Mean Squared Error')
    plt.title('Training vs Test Error by Model Complexity')
    plt.legend()
    plt.yscale('log')
    plt.show()
    
    return train_errors, test_errors
```

## Expected Results and Analysis:

**Typical Output:**
```
Degree 1: Train MSE = 0.1775, Test MSE = 0.3884
Degree 3: Train MSE = 0.0604, Test MSE = 0.0937
Degree 9: Train MSE = 0.0549, Test MSE = 53889.9773
Degree 15: Train MSE = 0.0494, Test MSE = 49368583.3887
```

**Analysis Questions Answers:**

1. **Overfitting starts around degree 9**: Test error begins increasing while training error continues decreasing

2. **Training error consistently decreases**: Higher degree polynomials can fit training data more precisely

3. **Test error follows U-shape**: Decreases initially (degree 1→3), then increases sharply (degree 9+)

4. **Choose degree 3**: Best balance between training fit and generalization, lowest test error

**Connection to Chapter Concepts:**
- Demonstrates "higher-order polynomial functions should always achieve lower training error"
- Shows "generalization gap" growing with model complexity
- Illustrates classic overfitting vs. underfitting tradeoff
- Validates "when we work with more complex models... we expect the training error to go down but the generalization gap to grow"

## Related Concepts:
- Polynomial regression
- Model complexity
- Training vs. validation curves
- Bias-variance tradeoff