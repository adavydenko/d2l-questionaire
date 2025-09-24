# Question 12: Coding Exercise

**Type:** Programming + Analysis  
**Difficulty Level:** Medium to Hard  
**Learning Objective:** Implement and analyze early stopping with different regularization techniques, observe generalization behavior

## Question Text
Implement a comprehensive experiment to demonstrate the concepts discussed in the chapter about generalization in deep learning. Your task is to create a Python script using PyTorch that:

1. **Simulates label noise** in a dataset
2. **Implements early stopping** with patience criterion
3. **Compares different regularization approaches**
4. **Analyzes the learning dynamics**

**Given Code Framework (with deliberate issues to fix):**

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

class DeepNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, num_layers=3):
        super(DeepNet, self).__init__()
        layers = []
        layers.append(nn.Linear(input_size, hidden_size))
        layers.append(nn.ReLU())
        
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.ReLU())
        
        layers.append(nn.Linear(hidden_size, num_classes))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

def add_label_noise(labels, noise_ratio):
    """Add random label noise to dataset"""
    # TODO: Fix this function - it should randomly flip labels
    noisy_labels = labels.copy()
    num_samples = len(labels)
    num_noisy = int(noise_ratio * num_samples)
    noise_indices = np.random.choice(num_samples, num_noisy, replace=False)
    
    # BUG: This doesn't actually flip labels correctly
    for idx in noise_indices:
        noisy_labels[idx] = 1 - noisy_labels[idx]  # Only works for binary!
    
    return noisy_labels

def train_with_early_stopping(model, train_loader, val_loader, 
                             criterion, optimizer, max_epochs=200, patience=10):
    """Train model with early stopping"""
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(max_epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pred = output.argmax(dim=1)
            train_correct += pred.eq(target).sum().item()
            train_total += target.size(0)
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                output = model(data)
                loss = criterion(output, target)
                val_loss += loss.item()
                pred = output.argmax(dim=1)
                val_correct += pred.eq(target).sum().item()
                val_total += target.size(0)
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        # Early stopping logic
        # TODO: Fix the early stopping criterion
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best model
    model.load_state_dict(best_model_state)
    
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'stopped_epoch': epoch + 1
    }

def main():
    # Generate synthetic dataset
    X, y = make_classification(n_samples=5000, n_features=50, n_informative=30, 
                              n_redundant=10, n_classes=3, random_state=42)
    
    # Split data
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)
    
    # Convert to tensors
    X_train = torch.FloatTensor(X_train)
    X_val = torch.FloatTensor(X_val)
    X_test = torch.FloatTensor(X_test)
    y_train = torch.LongTensor(y_train)
    y_val = torch.LongTensor(y_val)
    y_test = torch.LongTensor(y_test)
    
    # TODO: Experiment with different noise levels and regularization
    noise_levels = [0.0, 0.1, 0.25]
    regularization_methods = ['none', 'l2', 'l1']
    
    results = {}
    
    for noise in noise_levels:
        for reg_method in regularization_methods:
            print(f"\nTesting noise={noise}, regularization={reg_method}")
            
            # Add noise to labels
            y_train_noisy = add_label_noise(y_train.numpy(), noise)
            y_train_noisy = torch.LongTensor(y_train_noisy)
            
            # Create data loaders
            train_dataset = TensorDataset(X_train, y_train_noisy)
            val_dataset = TensorDataset(X_val, y_val)
            train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
            
            # Create model
            model = DeepNet(input_size=50, hidden_size=128, num_classes=3, num_layers=4)
            
            # Setup optimizer with regularization
            # TODO: Implement different regularization methods
            if reg_method == 'l2':
                optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)
            elif reg_method == 'l1':
                # L1 regularization needs to be implemented manually
                optimizer = optim.Adam(model.parameters(), lr=0.001)
            else:
                optimizer = optim.Adam(model.parameters(), lr=0.001)
            
            criterion = nn.CrossEntropyLoss()
            
            # Train model
            result = train_with_early_stopping(model, train_loader, val_loader, 
                                              criterion, optimizer, patience=15)
            
            # Test final performance
            model.eval()
            with torch.no_grad():
                test_output = model(X_test)
                test_pred = test_output.argmax(dim=1)
                test_acc = test_pred.eq(y_test).sum().item() / len(y_test)
            
            results[(noise, reg_method)] = {
                **result,
                'test_acc': test_acc
            }
    
    # TODO: Create comprehensive analysis plots
    # Plot results and analyze
    
if __name__ == "__main__":
    main()
```

**Your Tasks:**

1. **Fix the bugs** in the provided code (there are at least 3 significant issues)
2. **Complete the TODOs** to implement:
   - Proper label noise function for multi-class
   - L1 regularization implementation
   - Comprehensive results analysis and visualization
3. **Add analysis code** that demonstrates:
   - Effect of noise on optimal stopping point
   - Comparison of regularization methods
   - Learning curves analysis
4. **Answer the analysis questions** based on your results

**Analysis Questions (answer after running your corrected code):**

1. How does the optimal stopping epoch change with different noise levels? Explain this pattern.
2. Which regularization method works best at different noise levels? Why?
3. What can you observe about the learning dynamics (how training vs validation accuracy evolve)?
4. How do your results relate to the theoretical concepts discussed in the chapter?

## Expected Solution Components

### 1. Bug Fixes

**Bug 1: Label noise function only works for binary classification**
```python
def add_label_noise(labels, noise_ratio, num_classes=3):
    """Add random label noise to dataset for multi-class"""
    noisy_labels = labels.copy()
    num_samples = len(labels)
    num_noisy = int(noise_ratio * num_samples)
    noise_indices = np.random.choice(num_samples, num_noisy, replace=False)
    
    for idx in noise_indices:
        # Randomly choose a different class
        original_class = noisy_labels[idx]
        possible_classes = [c for c in range(num_classes) if c != original_class]
        noisy_labels[idx] = np.random.choice(possible_classes)
    
    return noisy_labels
```

**Bug 2: Early stopping criterion needs minimum improvement threshold**
```python
# In train_with_early_stopping function, modify early stopping logic:
min_improvement = 0.001  # Add this parameter

if val_loss < best_val_loss - min_improvement:
    best_val_loss = val_loss
    patience_counter = 0
    best_model_state = model.state_dict().copy()
else:
    patience_counter += 1
    if patience_counter >= patience:
        print(f"Early stopping at epoch {epoch+1}")
        break
```

**Bug 3: Need to handle the case when training doesn't early stop**
```python
# After the training loop, before loading best model:
if best_model_state is not None:
    model.load_state_dict(best_model_state)
else:
    print("No early stopping occurred")
```

### 2. L1 Regularization Implementation

```python
def l1_regularization(model, lambda_l1):
    """Calculate L1 regularization term"""
    l1_penalty = 0
    for param in model.parameters():
        l1_penalty += torch.sum(torch.abs(param))
    return lambda_l1 * l1_penalty

# In training loop for L1 regularization:
if reg_method == 'l1':
    l1_loss = l1_regularization(model, lambda_l1=0.001)
    loss = loss + l1_loss
```

### 3. Analysis and Visualization Code

```python
def analyze_results(results):
    """Comprehensive analysis of experimental results"""
    
    # Plot 1: Effect of noise on stopping epoch
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Stopping epochs vs noise
    noise_levels = [0.0, 0.1, 0.25]
    reg_methods = ['none', 'l2', 'l1']
    
    for i, reg in enumerate(reg_methods):
        stopping_epochs = [results[(noise, reg)]['stopped_epoch'] for noise in noise_levels]
        axes[0,0].plot(noise_levels, stopping_epochs, marker='o', label=reg)
    
    axes[0,0].set_xlabel('Noise Level')
    axes[0,0].set_ylabel('Optimal Stopping Epoch')
    axes[0,0].set_title('Early Stopping vs Label Noise')
    axes[0,0].legend()
    axes[0,0].grid(True)
    
    # Test accuracy comparison
    for i, noise in enumerate(noise_levels):
        test_accs = [results[(noise, reg)]['test_acc'] for reg in reg_methods]
        axes[0,1].bar([f"{reg}\n{noise}" for reg in reg_methods], test_accs, 
                     alpha=0.7, label=f'Noise {noise}')
    
    axes[0,1].set_ylabel('Test Accuracy')
    axes[0,1].set_title('Test Accuracy by Regularization and Noise')
    axes[0,1].legend()
    
    # Learning curves for different noise levels (no regularization)
    for noise in noise_levels:
        result = results[(noise, 'none')]
        epochs = range(len(result['val_accs']))
        axes[1,0].plot(epochs, result['train_accs'], '--', alpha=0.7, label=f'Train {noise}')
        axes[1,0].plot(epochs, result['val_accs'], '-', label=f'Val {noise}')
    
    axes[1,0].set_xlabel('Epoch')
    axes[1,0].set_ylabel('Accuracy')
    axes[1,0].set_title('Learning Curves: Effect of Label Noise')
    axes[1,0].legend()
    axes[1,0].grid(True)
    
    # Regularization comparison at high noise
    high_noise = 0.25
    for reg in reg_methods:
        result = results[(high_noise, reg)]
        epochs = range(len(result['val_accs']))
        axes[1,1].plot(epochs, result['val_accs'], label=f'{reg}')
    
    axes[1,1].set_xlabel('Epoch')
    axes[1,1].set_ylabel('Validation Accuracy')
    axes[1,1].set_title(f'Regularization Comparison (Noise={high_noise})')
    axes[1,1].legend()
    axes[1,1].grid(True)
    
    plt.tight_layout()
    plt.show()
    
    return fig
```

### 4. Expected Analysis Answers

**1. Optimal stopping epoch vs noise levels:**
- **Pattern:** Higher noise levels lead to earlier optimal stopping
- **Explanation:** As noise increases, the model starts overfitting sooner because it begins memorizing noisy patterns earlier in training
- **Chapter connection:** Relates to research showing networks learn clean patterns first, then noisy ones

**2. Best regularization method by noise level:**
- **Low noise (0.0):** L2 or no regularization work well
- **Medium noise (0.1):** L2 regularization shows benefits
- **High noise (0.25):** Early stopping becomes most critical, L1 may help with feature selection
- **Reasoning:** Different regularization methods encode different inductive biases suitable for different scenarios

**3. Learning dynamics observations:**
- Training accuracy continues to increase while validation accuracy peaks and declines
- Higher noise leads to larger generalization gap
- Regularization methods smooth the learning curves
- Clear evidence of overfitting transition point

**4. Connection to chapter concepts:**
- **Interpolation regime:** Models achieve near-perfect training accuracy
- **Early stopping effectiveness:** Demonstrates importance in noisy scenarios
- **Regularization mechanisms:** Shows how different methods work in practice
- **Learning order:** Validates theory about clean vs noisy pattern learning

## Evaluation Criteria

**Code Quality (40%):**
- Correctly identifies and fixes all bugs
- Implements complete functionality
- Code is clean, well-commented, and runs without errors
- Proper implementation of L1 regularization

**Analysis Quality (35%):**
- Comprehensive visualization of results
- Clear interpretation of patterns
- Correct connections to theoretical concepts
- Insightful observations about learning dynamics

**Understanding Demonstration (25%):**
- Answers show deep understanding of concepts
- Relates experimental results to chapter theory
- Identifies important patterns and their implications
- Shows ability to connect theory to practice

## Estimated Time to Answer
90-120 minutes (including coding, running experiments, and analysis)

## Related Concepts/Topics
- Early stopping implementation
- Label noise simulation
- Regularization techniques
- Learning dynamics
- Overfitting detection
- PyTorch implementation
- Experimental design
- Results analysis and visualization