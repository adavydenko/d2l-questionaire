# Question 9: Coding - K-Fold Cross Validation Implementation

## Question Details
- **Question Number**: 9
- **Question Type**: Code Implementation
- **Difficulty Level**: Medium
- **Learning Objective**: Implement K-fold cross-validation for model evaluation
- **Estimated Time**: 15 minutes

## Question Text
Implement a function that performs K-fold cross-validation for house price prediction using PyTorch. The function should train multiple models and return the average validation loss.

```python
import torch
import torch.nn as nn
import numpy as np
from sklearn.model_selection import KFold

class SimpleLinearModel(nn.Module):
    def __init__(self, input_size):
        super(SimpleLinearModel, self).__init__()
        self.linear = nn.Linear(input_size, 1)
    
    def forward(self, x):
        return self.linear(x)

def k_fold_cross_validation(X, y, k=5, num_epochs=10, lr=0.01):
    """
    Perform K-fold cross-validation for house price prediction.
    
    Args:
        X: numpy array of features
        y: numpy array of log-transformed targets
        k: number of folds
        num_epochs: training epochs per fold
        lr: learning rate
    
    Returns:
        avg_val_loss: average validation RMSE across all folds
        predictions: predictions for test set (if provided)
    """
    # TODO: Implement K-fold cross-validation
    # 1. Initialize KFold splitter
    # 2. For each fold:
    #    - Split data into train/validation
    #    - Create and train model
    #    - Evaluate on validation set
    # 3. Return average validation loss
    
    pass
```

## Answer
**Complete Solution:**

```python
import torch
import torch.nn as nn
import numpy as np
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, TensorDataset

class SimpleLinearModel(nn.Module):
    def __init__(self, input_size):
        super(SimpleLinearModel, self).__init__()
        self.linear = nn.Linear(input_size, 1)
    
    def forward(self, x):
        return self.linear(x)

def k_fold_cross_validation(X, y, k=5, num_epochs=10, lr=0.01, batch_size=64):
    """
    Perform K-fold cross-validation for house price prediction.
    
    Args:
        X: numpy array of features
        y: numpy array of log-transformed targets
        k: number of folds
        num_epochs: training epochs per fold
        lr: learning rate
        batch_size: batch size for training
    
    Returns:
        avg_val_loss: average validation RMSE across all folds
        models: list of trained models from each fold
    """
    # Convert to tensors
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.FloatTensor(y).reshape(-1, 1)
    
    # Initialize KFold splitter
    kfold = KFold(n_splits=k, shuffle=True, random_state=42)
    
    val_losses = []
    models = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        print(f"Training fold {fold + 1}/{k}")
        
        # Split data
        X_train_fold, X_val_fold = X_tensor[train_idx], X_tensor[val_idx]
        y_train_fold, y_val_fold = y_tensor[train_idx], y_tensor[val_idx]
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_fold, y_train_fold)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Initialize model, loss, and optimizer
        model = SimpleLinearModel(X.shape[1])
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        
        # Training loop
        model.train()
        for epoch in range(num_epochs):
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_fold)
            val_loss = torch.sqrt(criterion(val_outputs, y_val_fold))
            val_losses.append(val_loss.item())
        
        models.append(model)
        print(f"Fold {fold + 1} validation RMSE: {val_loss.item():.6f}")
    
    avg_val_loss = np.mean(val_losses)
    print(f"Average validation RMSE: {avg_val_loss:.6f}")
    
    return avg_val_loss, models

# Example usage:
# avg_loss, trained_models = k_fold_cross_validation(X_train, y_train)
```

## Explanation

### Key Implementation Details:

1. **Data Conversion**: Convert numpy arrays to PyTorch tensors
2. **KFold Setup**: Use `shuffle=True` and `random_state` for reproducibility
3. **Model Training**: Standard PyTorch training loop with batching
4. **Validation**: Use `model.eval()` and `torch.no_grad()` for proper evaluation
5. **RMSE Calculation**: Use `torch.sqrt(MSELoss)` to match competition metric
6. **Model Storage**: Keep all trained models for potential ensembling

### Advanced Features:
- Proper train/validation data loading with DataLoader
- Batch processing for efficiency
- Model state management (train/eval modes)
- Progress tracking and logging

## Related Concepts
- Cross-validation implementation
- PyTorch model training
- Batch processing
- Model evaluation and validation
- Ensemble preparation