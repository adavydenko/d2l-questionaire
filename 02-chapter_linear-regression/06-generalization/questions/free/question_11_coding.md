# Question 11: Debugging Overfitting in Practice

**Question Type:** Debug and Fix Code  
**Difficulty Level:** Medium  
**Learning Objective:** Identify and resolve overfitting issues using generalization principles
**Estimated Time:** 10-12 minutes

## Question:
A student implemented a neural network for a small dataset but is experiencing severe overfitting. The training error drops to near zero, but validation error remains high. Examine the code below and identify **at least 4 issues** that contribute to overfitting. Then provide the corrected version.

```python
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

# Small dataset: only 500 training examples
X_train = torch.randn(500, 20)  # 20 features
y_train = torch.randn(500, 1)
X_val = torch.randn(100, 20)
y_val = torch.randn(100, 1)

# Create datasets
train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)
train_loader = DataLoader(train_dataset, batch_size=500, shuffle=True)  # Issue 1?
val_loader = DataLoader(val_dataset, batch_size=100, shuffle=False)

class OverfittingNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Very large network for small dataset
        self.network = nn.Sequential(
            nn.Linear(20, 1000),  # Issue 2?
            nn.ReLU(),
            nn.Linear(1000, 500),
            nn.ReLU(), 
            nn.Linear(500, 200),
            nn.ReLU(),
            nn.Linear(200, 100),
            nn.ReLU(),
            nn.Linear(100, 1)
        )
    
    def forward(self, x):
        return self.network(x)

model = OverfittingNet()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)  # Issue 3?

# Training loop
num_epochs = 5000  # Issue 4?
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()  # Issue 5?
        total_loss += loss.item()
    
    # No validation monitoring during training
    if epoch % 1000 == 0:
        print(f'Epoch {epoch}, Training Loss: {total_loss:.6f}')
        
# Only evaluate at the end
model.eval()
with torch.no_grad():
    val_outputs = model(X_val)
    val_loss = criterion(val_outputs, y_val)
    print(f'Final Validation Loss: {val_loss.item():.6f}')
```

**Tasks:**
1. Identify at least 4 issues that contribute to overfitting
2. Explain why each issue causes overfitting
3. Provide corrected code with explanations
4. What would you expect to see in terms of training vs validation loss curves?

## Correct Answer:

### Issues Identified:

#### Issue 1: **Excessive Model Complexity**
**Problem:** Network has ~642,000 parameters for only 500 training examples (~1284:1 parameter-to-data ratio)
**Why it causes overfitting:** Model has far more capacity than needed, can easily memorize training data

#### Issue 2: **Large Batch Size** 
**Problem:** Batch size = 500 (entire training set)
**Why it causes overfitting:** No stochastic regularization effect, deterministic training, poor generalization

#### Issue 3: **No Regularization Techniques**
**Problem:** No dropout, weight decay, or other regularization
**Why it causes overfitting:** Nothing prevents model from fitting noise in training data

#### Issue 4: **Excessive Training Epochs**
**Problem:** 5000 epochs without early stopping
**Why it causes overfitting:** Model continues learning training data idiosyncrasies long after optimal generalization

#### Issue 5: **No Validation Monitoring**
**Problem:** No early stopping or validation-based training control
**Why it causes overfitting:** Cannot detect when validation performance starts degrading

#### Issue 6: **No Learning Rate Scheduling**
**Problem:** Fixed high learning rate throughout training
**Why it causes overfitting:** May overshoot optimal parameters and fit noise

### Corrected Code:

```python
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# Small dataset: only 500 training examples
X_train = torch.randn(500, 20)
y_train = torch.randn(500, 1)
X_val = torch.randn(100, 20)
y_val = torch.randn(100, 1)

# Create datasets with appropriate batch size
train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)  # Fix 1: Smaller batches
val_loader = DataLoader(val_dataset, batch_size=100, shuffle=False)

class RegularizedNet(nn.Module):
    def __init__(self, dropout_rate=0.3):  # Fix 2: Add dropout
        super().__init__()
        # Much smaller network appropriate for data size
        self.network = nn.Sequential(
            nn.Linear(20, 64),     # Fix 3: Reduced complexity
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
    
    def forward(self, x):
        return self.network(x)

model = RegularizedNet(dropout_rate=0.3)
criterion = nn.MSELoss()
# Fix 4: Add weight decay (L2 regularization)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

# Fix 5: Add learning rate scheduler
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20, factor=0.5)

# Training with early stopping
num_epochs = 1000  # Fix 6: Reasonable epoch limit
best_val_loss = float('inf')
patience_counter = 0
patience_limit = 50  # Fix 7: Early stopping

train_losses = []
val_losses = []

for epoch in range(num_epochs):
    # Training phase
    model.train()
    total_train_loss = 0
    
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_train_loss += loss.item()
    
    avg_train_loss = total_train_loss / len(train_loader)
    
    # Validation phase - Fix 8: Regular validation monitoring
    model.eval()
    total_val_loss = 0
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            total_val_loss += loss.item()
    
    avg_val_loss = total_val_loss / len(val_loader)
    
    # Store losses for plotting
    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    
    # Learning rate scheduling
    scheduler.step(avg_val_loss)
    
    # Early stopping logic
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0
        # Save best model
        torch.save(model.state_dict(), 'best_model.pth')
    else:
        patience_counter += 1
    
    if epoch % 100 == 0:
        print(f'Epoch {epoch}: Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}')
    
    # Early stopping
    if patience_counter >= patience_limit:
        print(f'Early stopping at epoch {epoch}')
        break

# Load best model
model.load_state_dict(torch.load('best_model.pth'))

print(f'\nBest Validation Loss: {best_val_loss:.6f}')

# Plot training curves - Fix 9: Visualize generalization gap
plt.figure(figsize=(10, 6))
plt.plot(train_losses, label='Training Loss', alpha=0.8)
plt.plot(val_losses, label='Validation Loss', alpha=0.8)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training vs Validation Loss')
plt.grid(True, alpha=0.3)
plt.show()
```

### Key Improvements:

1. **Reduced Model Complexity:** ~3,969 parameters vs 641,901 (better data-to-parameter ratio)
2. **Dropout Regularization:** Prevents co-adaptation of neurons
3. **Weight Decay:** L2 regularization on parameters
4. **Smaller Batch Size:** Provides stochastic regularization
5. **Early Stopping:** Prevents overtraining
6. **Learning Rate Scheduling:** Adaptive learning rate
7. **Validation Monitoring:** Track generalization gap
8. **Model Checkpointing:** Save best model based on validation

### Expected Loss Curves:

**Original Code:**
- Training loss: Rapidly decreases to near zero
- Validation loss: Decreases initially, then increases (overfitting)
- Large generalization gap

**Corrected Code:**
- Training loss: Decreases more gradually
- Validation loss: Tracks training loss more closely
- Smaller generalization gap
- Early stopping prevents deterioration

## Related Concepts:
- Regularization techniques
- Early stopping
- Model complexity vs. data size
- Generalization gap monitoring
- Hyperparameter tuning for generalization