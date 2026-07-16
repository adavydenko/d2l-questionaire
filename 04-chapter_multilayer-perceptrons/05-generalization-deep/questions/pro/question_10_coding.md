# Question 10: Coding Exercise - Implementing Early Stopping with Regularization

## Question Details
- **Question Number:** 10
- **Type:** Coding Exercise (Python + PyTorch)
- **Difficulty Level:** Medium
- **Learning Objective:** Implement and compare regularization techniques, particularly early stopping
- **Estimated Time:** 20 minutes
- **Related Concepts:** Early stopping, weight decay, dropout, PyTorch implementation, validation monitoring

## Question Text

Implement a training loop for a deep neural network that incorporates multiple regularization techniques discussed in the chapter. You will work with a classification task and compare different regularization approaches.

### Setup Code (Provided):
```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt

# Simple dataset creation
torch.manual_seed(42)
np.random.seed(42)

# Generate synthetic data
X_train = torch.randn(1000, 20)
y_train = (X_train[:, :3].sum(dim=1) + 0.5 * torch.randn(1000) > 0).long()
X_val = torch.randn(200, 20)
y_val = (X_val[:, :3].sum(dim=1) + 0.5 * torch.randn(200) > 0).long()

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# Neural network architecture
class DeepClassifier(nn.Module):
    def __init__(self, input_size=20, hidden_sizes=[64, 32, 16], output_size=2, dropout_rate=0.0):
        super(DeepClassifier, self).__init__()
        self.layers = nn.ModuleList()
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            self.layers.append(nn.Linear(prev_size, hidden_size))
            self.layers.append(nn.ReLU())
            if dropout_rate > 0:
                self.layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size
            
        self.output_layer = nn.Linear(prev_size, output_size)
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.output_layer(x)
```

### Your Tasks:

**Part A (Basic - 5 minutes):** Complete the early stopping implementation

**Part B (Medium - 10 minutes):** Implement and compare regularization techniques

**Part C (Hard - 5 minutes):** Analyze the results and answer conceptual questions

## Part A: Early Stopping Implementation (Basic)

Complete the `EarlyStopping` class:

```python
class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = float('inf')
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss, model):
        # TODO: Implement early stopping logic
        # Return True if training should stop, False otherwise
        # Update self.best_loss, self.counter, and self.best_weights as needed
        pass
    
    def restore_weights(self, model):
        # TODO: Restore the best weights to the model
        pass
```

## Part B: Training Loop with Regularization (Medium)

Implement a comprehensive training function that supports different regularization techniques:

```python
def train_with_regularization(model, train_loader, val_loader, epochs=100, 
                            lr=0.001, weight_decay=0.0, use_early_stopping=True,
                            patience=5, min_delta=0.001, dropout_rate=0.0):
    """
    Train a model with various regularization techniques.
    
    Args:
        model: PyTorch model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        epochs: Maximum number of epochs
        lr: Learning rate
        weight_decay: L2 regularization strength
        use_early_stopping: Whether to use early stopping
        patience: Early stopping patience
        min_delta: Minimum improvement for early stopping
        dropout_rate: Dropout probability (model must already be built with matching
                      dropout layers; this parameter is passed through for logging)
    
    Returns:
        dict: Training history with losses and accuracies
    """
    # TODO: Implement the training loop
    # 1. Initialize optimizer with weight_decay
    # 2. Initialize early stopping if use_early_stopping=True
    # 3. Initialize lists to store training history
    # 4. Implement training loop with validation monitoring
    # 5. Return training history
    
    pass

def evaluate_model(model, data_loader):
    """
    Evaluate model on given data loader.
    Returns: (average_loss, accuracy)
    """
    # TODO: Implement model evaluation
    # Calculate and return average loss and accuracy
    pass
```

## Part C: Experiment and Analysis (Hard)

Run experiments and answer the following questions:

```python
# Experiment setup
# Each entry specifies the dropout_rate used when constructing the model and
# the hyperparameters forwarded to train_with_regularization.
experiments = {
    'no_regularization':    {'dropout_rate': 0.0, 'weight_decay': 0.0,  'use_early_stopping': False},
    'weight_decay_only':    {'dropout_rate': 0.0, 'weight_decay': 0.01, 'use_early_stopping': False},
    'early_stopping_only':  {'dropout_rate': 0.0, 'weight_decay': 0.0,  'use_early_stopping': True},
    'dropout_only':         {'dropout_rate': 0.3, 'weight_decay': 0.0,  'use_early_stopping': False},
    'combined_regularization': {'dropout_rate': 0.2, 'weight_decay': 0.01, 'use_early_stopping': True},
}

# TODO: For each experiment, create a fresh DeepClassifier with the correct
#       dropout_rate, then call train_with_regularization with the remaining
#       hyperparameters. Example structure:
#
# results = {}
# for name, cfg in experiments.items():
#     model = DeepClassifier(dropout_rate=cfg['dropout_rate'])
#     results[name] = train_with_regularization(
#         model, train_loader, val_loader,
#         weight_decay=cfg['weight_decay'],
#         use_early_stopping=cfg['use_early_stopping'],
#     )
#
# TODO: Plot training and validation curves
# TODO: Compare final performance
```

**Analysis Questions:**
1. Which regularization approach achieved the best validation performance? Why?
2. How did early stopping affect training time compared to fixed epochs?
3. What evidence do you see of overfitting in the "no regularization" case?
4. How does the combination of regularization techniques compare to individual techniques?

## Expected Solution

### Part A Solution:
```python
import copy

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = float('inf')
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss, model):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            
        return self.counter >= self.patience
    
    def restore_weights(self, model):
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)
```

### Part B Solution:
```python
def train_with_regularization(model, train_loader, val_loader, epochs=100, 
                            lr=0.001, weight_decay=0.0, use_early_stopping=True,
                            patience=5, min_delta=0.001, dropout_rate=0.0):
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    
    if use_early_stopping:
        early_stopping = EarlyStopping(patience=patience, min_delta=min_delta)
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'epochs_trained': 0
    }
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += batch_y.size(0)
            train_correct += (predicted == batch_y).sum().item()
        
        # Validation phase
        val_loss, val_acc = evaluate_model(model, val_loader)
        train_acc = train_correct / train_total
        
        history['train_loss'].append(train_loss / len(train_loader))
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['epochs_trained'] = epoch + 1
        
        # Early stopping check
        if use_early_stopping:
            if early_stopping(val_loss, model):
                print(f"Early stopping at epoch {epoch + 1}")
                early_stopping.restore_weights(model)
                break
    
    return history

def evaluate_model(model, data_loader):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            total_loss += loss.item()
            
            _, predicted = torch.max(outputs, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()
    
    return total_loss / len(data_loader), correct / total
```

### Part C Expected Results:

**Analysis Answers:**
1. **Best Performance:** Combined regularization typically performs best due to complementary effects of different techniques
2. **Training Time:** Early stopping reduces training time significantly (often 50-70% reduction)
3. **Overfitting Evidence:** Large gap between training and validation accuracy, validation loss increasing while training loss decreases
4. **Combination vs Individual:** Combined approaches usually outperform individual techniques due to addressing different aspects of overfitting

## Grading Rubric

### Part A (30 points):
- **Excellent (27-30):** Correct implementation with proper logic flow
- **Good (21-26):** Minor errors in implementation or edge cases
- **Satisfactory (15-20):** Basic functionality with some issues
- **Needs Improvement (<15):** Significant errors or incomplete implementation

### Part B (50 points):
- **Excellent (45-50):** Complete, efficient implementation with proper PyTorch usage
- **Good (36-44):** Mostly correct with minor issues
- **Satisfactory (25-35):** Basic functionality but inefficient or incomplete
- **Needs Improvement (<25):** Major errors or missing components

### Part C (20 points):
- **Excellent (18-20):** Insightful analysis with correct interpretations
- **Good (14-17):** Good understanding with minor analytical gaps
- **Satisfactory (10-13):** Basic analysis but lacks depth
- **Needs Improvement (<10):** Incorrect or superficial analysis

## Learning Assessment
This coding exercise tests practical implementation skills while reinforcing theoretical concepts about regularization and generalization in deep learning. Students must demonstrate both programming competency and conceptual understanding.