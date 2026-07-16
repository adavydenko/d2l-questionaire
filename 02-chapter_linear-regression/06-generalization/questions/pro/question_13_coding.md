# Question 13: Coding Exercise

## Question Type: Python/PyTorch Implementation
## Difficulty Level: Medium-Hard
## Learning Objective: Implement and analyze overfitting detection and regularization techniques
## Estimated Time: 20-25 minutes

---

## Question:

**Practical Implementation Challenge:**

You are given a PyTorch implementation of a polynomial regression model that is overfitting. Your task is to:

1. **Analyze the provided code** and identify why overfitting occurs
2. **Implement three different solutions** to reduce overfitting
3. **Create a visualization** comparing the solutions
4. **Answer conceptual questions** based on your results

### Provided Code (Buggy/Overfitting Version):

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split

# Generate synthetic dataset
torch.manual_seed(42)
np.random.seed(42)

def generate_data(n_samples=200, noise=0.3):
    X = np.linspace(-2, 2, n_samples).reshape(-1, 1)
    y = 1.5 * X.ravel() - 0.5 * X.ravel()**2 + 0.3 * X.ravel()**3 + np.random.normal(0, noise, n_samples)
    return X, y

X, y = generate_data(n_samples=30, noise=0.3)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create polynomial features (degree 15 - too high!)
poly_features = PolynomialFeatures(degree=15, include_bias=False)
X_train_poly = poly_features.fit_transform(X_train)
X_test_poly = poly_features.transform(X_test)

# Convert to PyTorch tensors
X_train_tensor = torch.FloatTensor(X_train_poly)
X_test_tensor = torch.FloatTensor(X_test_poly)
y_train_tensor = torch.FloatTensor(y_train)
y_test_tensor = torch.FloatTensor(y_test)

class PolynomialModel(nn.Module):
    def __init__(self, input_dim):
        super(PolynomialModel, self).__init__()
        self.linear = nn.Linear(input_dim, 1)
    
    def forward(self, x):
        return self.linear(x)

# Train the overfitting model
model = PolynomialModel(X_train_tensor.shape[1])
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training loop (no validation, too many epochs)
train_losses = []
for epoch in range(2000):  # Too many epochs!
    optimizer.zero_grad()
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor.unsqueeze(1))
    loss.backward()
    optimizer.step()
    train_losses.append(loss.item())

print(f"Final training loss: {train_losses[-1]:.6f}")

# Evaluate on test set
with torch.no_grad():
    test_outputs = model(X_test_tensor)
    test_loss = criterion(test_outputs, y_test_tensor.unsqueeze(1))
    print(f"Test loss: {test_loss.item():.6f}")
    print(f"Generalization gap: {test_loss.item() - train_losses[-1]:.6f}")
```

---

## Your Tasks:

### Task 1: Code Analysis (5 points)
Identify **three specific issues** in the provided code that lead to overfitting. Explain each issue and its impact on generalization.

### Task 2: Implementation (15 points)
Implement **three different solutions** to reduce overfitting:

**Solution A: Early Stopping**
- Split training data into train/validation sets
- Implement early stopping based on validation loss
- Track both training and validation losses

**Solution B: L2 Regularization (Weight Decay)**
- Add L2 regularization to the optimizer
- Experiment with different regularization strengths
- Compare results with different weight decay values

**Solution C: Reduced Model Complexity**
- Reduce polynomial degree to a more appropriate level
- Compare performance with the original high-degree model
- Justify your choice of polynomial degree

### Task 3: Visualization (5 points)
Create a comprehensive visualization that shows:
- Training and validation loss curves for all three solutions
- Final model predictions vs. true function for each solution
- Comparison of generalization gaps

### Task 4: Analysis Questions (5 points)
Answer the following based on your implementations:

1. Which solution achieved the best generalization performance? Why?
2. How do the bias-variance trade-offs differ between your three solutions?
3. In what scenarios would you prefer each solution?
4. What additional techniques could further improve generalization?

---

## Solution Template:

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split

# [Previous data generation code here]

# Task 1: Analysis of overfitting issues
print("=== TASK 1: OVERFITTING ANALYSIS ===")
"""
Issue 1: _______________
Explanation: ___________

Issue 2: _______________
Explanation: ___________

Issue 3: _______________
Explanation: ___________
"""

# Task 2A: Early Stopping Solution
print("\n=== TASK 2A: EARLY STOPPING ===")

def train_with_early_stopping(X_train, y_train, patience=50):
    # X_train is the polynomial-featured matrix (shape [21, 15]).
    # Split train into train/validation
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    # TODO: Implement early stopping training (up to 2000 epochs; may terminate earlier).
    # Your code here
    
    return model, train_losses, val_losses

# Task 2B: L2 Regularization Solution
print("\n=== TASK 2B: L2 REGULARIZATION ===")

def train_with_regularization(X_train, y_train, weight_decay=0.01):
    # X_train is the polynomial-featured matrix (shape [21, 15]).
    # TODO: Implement L2 regularization (train for 2000 epochs).
    # Your code here
    
    return model, train_losses

# Task 2C: Reduced Complexity Solution
print("\n=== TASK 2C: REDUCED COMPLEXITY ===")

def train_with_reduced_complexity(X_train, y_train, degree=5):
    # X_train is the original 1D feature array (shape [21, 1]); this function applies PolynomialFeatures internally.
    # TODO: Implement with lower polynomial degree (train for 2000 epochs).
    # Your code here
    
    return model, train_losses

# Task 3: Visualization
print("\n=== TASK 3: VISUALIZATION ===")

def create_comparison_plot(models_results):
    # TODO: Create comprehensive visualization
    # Your code here
    pass

# Task 4: Analysis Questions
print("\n=== TASK 4: ANALYSIS ===")
"""
1. Best generalization performance: ___________
   Reason: ___________

2. Bias-variance trade-offs:
   - Early stopping: ___________
   - L2 regularization: ___________
   - Reduced complexity: ___________

3. Scenario preferences:
   - Early stopping: ___________
   - L2 regularization: ___________
   - Reduced complexity: ___________

4. Additional techniques: ___________
"""
```

---

## Expected Solution (Instructor Reference):

### Task 1: Overfitting Issues Identification

**Issue 1: Excessive Model Complexity**
- Polynomial degree 15 with only 21 training samples (after train/test split)
- Creates 15 features for only 21 training samples — more parameters than can be reliably estimated
- Model has near as many free parameters as data points, making it trivial to memorize noise

**Issue 2: No Validation Set or Early Stopping**
- Training for fixed 2000 epochs without monitoring generalization
- No mechanism to detect when model starts overfitting
- Training continues even after optimal generalization point

**Issue 3: No Regularization**
- No weight decay or other regularization techniques
- Allows weights to grow arbitrarily large
- No constraint on model complexity during training

### Task 2: Implementation Solutions

```python
# Solution A: Early Stopping
def train_with_early_stopping(X_train, y_train, patience=50):
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    # Convert to tensors
    X_tr_tensor = torch.FloatTensor(X_tr)
    X_val_tensor = torch.FloatTensor(X_val)
    y_tr_tensor = torch.FloatTensor(y_tr)
    y_val_tensor = torch.FloatTensor(y_val)
    
    model = PolynomialModel(X_tr_tensor.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(2000):
        # Training
        model.train()
        optimizer.zero_grad()
        outputs = model(X_tr_tensor)
        train_loss = criterion(outputs, y_tr_tensor.unsqueeze(1))
        train_loss.backward()
        optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor.unsqueeze(1))
        
        train_losses.append(train_loss.item())
        val_losses.append(val_loss.item())
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            model.load_state_dict(best_model_state)
            break
    
    return model, train_losses, val_losses

# Solution B: L2 Regularization
# X_train is the polynomial-featured matrix (shape [21, 15]).
def train_with_regularization(X_train, y_train, weight_decay=0.01):
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)
    
    model = PolynomialModel(X_train_tensor.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=weight_decay)
    
    train_losses = []
    for epoch in range(2000):
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor.unsqueeze(1))
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())
    
    return model, train_losses

# Solution C: Reduced Complexity
# X_train is the original 1D feature array (shape [21, 1]); PolynomialFeatures is applied internally.
def train_with_reduced_complexity(X_train, y_train, degree=5):
    poly_features = PolynomialFeatures(degree=degree, include_bias=False)
    X_train_poly = poly_features.fit_transform(X_train)
    X_train_tensor = torch.FloatTensor(X_train_poly)
    y_train_tensor = torch.FloatTensor(y_train)
    
    model = PolynomialModel(X_train_tensor.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    train_losses = []
    for epoch in range(2000):
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor.unsqueeze(1))
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())
    
    return model, train_losses, poly_features

# Note: All three solutions train for up to 2000 epochs. Early stopping (Solution A) may
# terminate earlier when validation loss stops improving; L2 regularization (Solution B)
# and reduced complexity (Solution C) always run to completion.
```

### Task 4: Expected Analysis

**1. Best Generalization:** Early stopping typically performs best as it directly optimizes for generalization performance by monitoring validation loss.

**2. Bias-Variance Trade-offs:**
- Early stopping: Reduces variance by preventing overfitting, slight increase in bias
- L2 regularization: Smoothly increases bias while reducing variance
- Reduced complexity: Significantly increases bias but greatly reduces variance

**3. Scenario Preferences:**
- Early stopping: When you have sufficient data for train/val split
- L2 regularization: When you want to keep model complexity but add smoothness
- Reduced complexity: When you understand the problem well and can choose appropriate complexity

**4. Additional Techniques:** Dropout, data augmentation, cross-validation, ensemble methods, batch normalization

---

## Grading Rubric:

**Task 1 (5 points):** 
- Correct identification of overfitting causes (1.5 points each)
- Clear explanations (0.5 points)

**Task 2 (15 points):**
- Working early stopping implementation (5 points)
- Working regularization implementation (5 points)  
- Working complexity reduction implementation (5 points)

**Task 3 (5 points):**
- Clear, informative visualizations (3 points)
- Proper comparison of solutions (2 points)

**Task 4 (5 points):**
- Thoughtful analysis of results (2 points)
- Understanding of bias-variance trade-offs (2 points)
- Practical recommendations (1 point)

---

## Related Concepts:
- Overfitting detection and prevention
- Bias-variance tradeoff
- Regularization techniques
- Model selection and validation
- PyTorch implementation patterns

---

## Real-world Application:
This exercise mirrors common challenges in deep learning projects where practitioners must balance model capacity with generalization performance, implement robust validation procedures, and choose appropriate regularization strategies based on data characteristics and business constraints.