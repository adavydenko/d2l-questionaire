# Question 7: Application (Medium)

## Question Type
**Debugging and Optimization Problem**

## Difficulty Level
**Medium**

## Learning Objective
Students will be able to diagnose training issues and optimize model performance through systematic problem-solving approaches.

## Estimated Time
**10-12 minutes**

## Question Text
A student is trying to implement linear regression using PyTorch but encountering several issues. Analyze their code and training results, then provide solutions.

**Student's Implementation:**
```python
import torch
from torch import nn

class LinearRegression(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(3, 1)  # 3 input features, 1 output
        
    def forward(self, X):
        return self.net(X)
        
# Training setup
model = LinearRegression()
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)

# Sample training data (1000 samples, 3 features)
X_train = torch.randn(1000, 3) * 100  # Large feature values
y_train = torch.randn(1000, 1) * 10   # Target values

# Training loop
for epoch in range(5):
    y_pred = model(X_train)
    loss = criterion(y_pred, y_train)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"Epoch {epoch+1}: Loss = {loss.item():.4f}")
```

**Training Output:**
```
Epoch 1: Loss = 15847.2341
Epoch 2: Loss = nan
Epoch 3: Loss = nan
Epoch 4: Loss = nan
Epoch 5: Loss = nan
```

**Part A (4 points):** Identify the primary cause of the "nan" losses and explain why this happens mathematically.

**Part B (3 points):** Provide a corrected version of the problematic code sections with explanations.

**Part C (3 points):** The student mentions their model takes much longer to train than expected. Suggest two optimizations that could improve training speed without changing the model architecture.

## Expected Answer

### Part A (4 points)

**Primary Cause: Exploding Gradients due to High Learning Rate and Large Input Values**

**Mathematical Explanation:**

1. **Large Input Scale:**
   - Input features: `X_train = torch.randn(1000, 3) * 100`
   - This creates features with values roughly in range [-300, 300]
   - Standard deviation ≈ 100 for each feature

2. **Learning Rate Too High:**
   - Learning rate = 1.0 is extremely high for this scale
   - Typical learning rates range from 0.001 to 0.1

3. **Gradient Explosion Sequence:**
   - Large inputs → Large activations → Large gradients
   - High learning rate × Large gradients = Massive parameter updates
   - Updated parameters become extremely large → Loss becomes NaN

4. **Mathematical Chain:**
   ```
   gradient = ∂Loss/∂w ∝ X^T(y_pred - y_true)
   parameter_update = lr × gradient
   new_weight = old_weight - parameter_update
   ```
   - When `X` values are ~100 and `lr=1.0`, parameter updates can be enormous
   - This leads to weights → ±∞ → predictions → ±∞ → loss → NaN

### Part B (3 points)

**Corrected Implementation:**

```python
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
import numpy as np

class LinearRegression(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(3, 1)
        # Add proper initialization
        nn.init.normal_(self.net.weight, mean=0, std=0.01)
        nn.init.zeros_(self.net.bias)
        
    def forward(self, X):
        return self.net(X)

# Fix 1: Normalize input features
X_raw = torch.randn(1000, 3) * 100
scaler = StandardScaler()
X_normalized = scaler.fit_transform(X_raw.numpy())
X_train = torch.FloatTensor(X_normalized)  # Now mean=0, std=1

y_train = torch.randn(1000, 1) * 10

model = LinearRegression()
criterion = nn.MSELoss()
# Fix 2: Reduce learning rate dramatically
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)  # Was 1.0

# Training loop (unchanged)
for epoch in range(5):
    y_pred = model(X_train)
    loss = criterion(y_pred, y_train)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"Epoch {epoch+1}: Loss = {loss.item():.4f}")
```

**Key Fixes Explained:**
1. **Feature Normalization:** StandardScaler transforms features to mean=0, std=1
2. **Learning Rate:** Reduced from 1.0 to 0.01 (100× smaller)
3. **Weight Initialization:** Proper small random initialization

### Part C (3 points)

**Two Speed Optimization Strategies:**

**1. Batch Processing with DataLoader:**
```python
from torch.utils.data import DataLoader, TensorDataset

# Create dataset and dataloader
dataset = TensorDataset(X_train, y_train)
dataloader = DataLoader(dataset, batch_size=128, shuffle=True)

# Modified training loop
for epoch in range(5):
    for batch_X, batch_y in dataloader:
        y_pred = model(batch_X)
        loss = criterion(y_pred, batch_y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

**Benefits:**
- **Memory efficiency:** Processes smaller chunks instead of entire dataset
- **Faster convergence:** More frequent parameter updates
- **Better generalization:** Noise in mini-batches acts as regularization
- **GPU utilization:** Better memory management for large datasets

**2. Optimized Optimizer and Learning Rate Scheduling:**
```python
# Use Adam instead of SGD
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Add learning rate scheduler
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

# In training loop
for epoch in range(5):
    # ... training code ...
    scheduler.step()  # Adjust learning rate
```

**Benefits:**
- **Adam optimizer:** Adaptive learning rates, faster convergence than SGD
- **Learning rate scheduling:** Larger steps early, fine-tuning later
- **Momentum effects:** Adam includes momentum and adaptive scaling

**Additional optimizations (bonus):**
- Enable GPU training: `model.cuda()`, `X_train.cuda()`
- Use mixed precision training for larger models
- Implement early stopping based on validation loss

## Grading Rubric

**Part A (4 points):**
- 2 points: Correct identification of exploding gradients
- 2 points: Mathematical explanation of the cause

**Part B (3 points):**
- 1 point: Feature normalization solution
- 1 point: Learning rate correction
- 1 point: Proper explanation of fixes

**Part C (3 points):**
- 1.5 points each for two distinct, valid optimization strategies
- Bonus for additional creative solutions

## Related Concepts
- Gradient explosion and vanishing gradients
- Feature scaling and normalization
- Learning rate tuning
- Batch processing and DataLoaders
- Optimizer comparison (SGD vs Adam)
- Learning rate scheduling

## Reference to Material
Based on the PyTorch implementation and parameter initialization techniques shown in section 3.5.1, plus common debugging scenarios in deep learning.
