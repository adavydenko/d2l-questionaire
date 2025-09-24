# Question 13: Weight Decay Implementation Debugging

## Question Details
- **Question Number:** 13
- **Question Type:** Code Debugging (Fix Deliberate Mistakes)
- **Difficulty Level:** Medium-Hard
- **Learning Objective:** Test ability to identify and fix common weight decay implementation errors
- **Estimated Time:** 12 minutes

## Question

A junior developer on your team has implemented weight decay for a neural network, but the training results are problematic. The model shows unexpected behavior during training. Below is their implementation with several bugs that need to be identified and fixed.

**Problematic Code:**

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Model definition
class SimpleNet(nn.Module):
    def __init__(self, input_size=784, hidden_size=256, num_classes=10):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

# Custom weight decay implementation
def l2_penalty(model):
    penalty = 0
    for param in model.parameters():
        penalty += torch.sum(param ** 2)
    return penalty / 2

# Training function with bugs
def train_with_weight_decay(model, train_loader, num_epochs=10, 
                           learning_rate=0.001, weight_decay=0.01):
    
    # Bug 1: Using weight_decay parameter in optimizer AND manual implementation
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            
            # Forward pass
            output = model(data)
            loss = criterion(output, target)
            
            # Bug 2: Adding manual L2 penalty on top of built-in weight decay
            l2_reg = l2_penalty(model)
            loss += weight_decay * l2_reg
            
            # Bug 3: Applying weight decay to dropout parameters
            for name, param in model.named_parameters():
                if 'dropout' in name:
                    loss += weight_decay * torch.sum(param ** 2) / 2
            
            loss.backward()
            
            # Bug 4: Manual weight decay step AFTER optimizer step
            optimizer.step()
            
            # Manual weight decay implementation
            with torch.no_grad():
                for param in model.parameters():
                    param -= learning_rate * weight_decay * param
            
            total_loss += loss.item()
        
        print(f'Epoch {epoch+1}, Average Loss: {total_loss/len(train_loader):.4f}')

# Alternative implementation with selective weight decay
def setup_optimizer_with_selective_decay(model, lr=0.001, weight_decay=0.01):
    # Bug 5: Incorrect parameter grouping
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if 'weight' in name:
            no_decay_params.append(param)  # Bug: weights should be decayed
        else:
            decay_params.append(param)     # Bug: biases shouldn't be decayed
    
    optimizer = optim.Adam([
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params, 'weight_decay': 0}
    ], lr=lr)
    
    return optimizer

# Usage example
model = SimpleNet()
train_loader = DataLoader(dataset, batch_size=64, shuffle=True)  # Assume dataset exists

# This will cause problems!
train_with_weight_decay(model, train_loader)
```

**Your Task:**

1. **Identify all bugs** in the code above (there are 5 major bugs)
2. **Explain why each bug is problematic** and what symptoms it would cause
3. **Provide the corrected code** with proper weight decay implementation
4. **Choose the best approach** between manual implementation and built-in optimizer weight decay, justifying your choice

## Answer

### 1. Bug Identification and Explanation

**Bug 1: Double weight decay application**
```python
# PROBLEM: Using both built-in and manual weight decay
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
# ... later ...
loss += weight_decay * l2_reg  # Adding manual L2 penalty
```
**Problem**: Weight decay is applied twice - once by the optimizer and once manually in the loss function.
**Symptoms**: Excessive regularization, poor training performance, weights shrinking too rapidly.

**Bug 2: Incorrect L2 penalty implementation**
```python
def l2_penalty(model):
    penalty = 0
    for param in model.parameters():
        penalty += torch.sum(param ** 2)  # Includes ALL parameters
    return penalty / 2
```
**Problem**: Applies penalty to ALL parameters including biases and dropout parameters that shouldn't be regularized.
**Symptoms**: Over-regularization, poor model capacity, biased learning.

**Bug 3: Applying weight decay to inappropriate parameters**
```python
if 'dropout' in name:
    loss += weight_decay * torch.sum(param ** 2) / 2
```
**Problem**: Dropout layers don't have learnable parameters, this check will never trigger. Even if it did, dropout parameters shouldn't be regularized.
**Symptoms**: No immediate effect (code doesn't execute), but shows misunderstanding of which parameters to regularize.

**Bug 4: Manual weight decay after optimizer step**
```python
optimizer.step()
# Manual weight decay implementation
with torch.no_grad():
    for param in model.parameters():
        param -= learning_rate * weight_decay * param
```
**Problem**: Manual weight decay is applied after the optimizer step, causing triple weight decay (optimizer built-in + loss function + manual step).
**Symptoms**: Extremely excessive regularization, model unable to learn, weights approaching zero.

**Bug 5: Reversed parameter grouping**
```python
if 'weight' in name:
    no_decay_params.append(param)  # Bug: weights should be decayed
else:
    decay_params.append(param)     # Bug: biases shouldn't be decayed
```
**Problem**: Weights are put in no-decay group and biases in decay group - completely backwards.
**Symptoms**: Weights grow unconstrained (overfitting) while biases are unnecessarily regularized.

### 2. Corrected Implementation

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Model definition (unchanged - this part was correct)
class SimpleNet(nn.Module):
    def __init__(self, input_size=784, hidden_size=256, num_classes=10):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

# CORRECTED: Clean training function using built-in weight decay
def train_with_weight_decay(model, train_loader, num_epochs=10, 
                           learning_rate=0.001, weight_decay=0.01):
    
    # Use ONLY built-in weight decay - remove manual implementation
    optimizer = setup_optimizer_with_selective_decay(model, learning_rate, weight_decay)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            
            # Forward pass
            output = model(data)
            loss = criterion(output, target)
            # No manual L2 penalty - let optimizer handle weight decay
            
            loss.backward()
            optimizer.step()
            # No manual weight decay step
            
            total_loss += loss.item()
        
        print(f'Epoch {epoch+1}, Average Loss: {total_loss/len(train_loader):.4f}')

# CORRECTED: Proper parameter grouping for selective weight decay
def setup_optimizer_with_selective_decay(model, lr=0.001, weight_decay=0.01):
    decay_params = []      # For weight matrices
    no_decay_params = []   # For biases
    
    for name, param in model.named_parameters():
        if 'weight' in name:
            decay_params.append(param)      # CORRECT: weights should be decayed
        elif 'bias' in name:
            no_decay_params.append(param)   # CORRECT: biases should not be decayed
    
    optimizer = optim.Adam([
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params, 'weight_decay': 0}
    ], lr=lr)
    
    return optimizer

# Alternative: Simple uniform weight decay (easier but less optimal)
def setup_simple_weight_decay(model, lr=0.001, weight_decay=0.01):
    # Apply weight decay to all parameters (including biases)
    # Simpler but theoretically less optimal
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    return optimizer

# Alternative: Manual implementation (for educational purposes)
def manual_l2_penalty(model, exclude_bias=True):
    penalty = 0
    for name, param in model.named_parameters():
        if exclude_bias and 'bias' in name:
            continue  # Skip bias terms
        if 'weight' in name:
            penalty += torch.sum(param ** 2)
    return penalty / 2

def train_with_manual_weight_decay(model, train_loader, num_epochs=10,
                                 learning_rate=0.001, weight_decay=0.01):
    # Use optimizer WITHOUT built-in weight decay for manual implementation
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            
            output = model(data)
            loss = criterion(output, target)
            
            # Add manual L2 penalty (excluding biases)
            l2_reg = manual_l2_penalty(model, exclude_bias=True)
            loss += weight_decay * l2_reg
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        print(f'Epoch {epoch+1}, Average Loss: {total_loss/len(train_loader):.4f}')

# Usage examples
model = SimpleNet()
# train_loader = DataLoader(dataset, batch_size=64, shuffle=True)

# Recommended approach: Built-in selective weight decay
# train_with_weight_decay(model, train_loader)
```

### 3. Best Approach Recommendation

**Recommended: Built-in optimizer weight decay with parameter groups**

```python
# BEST PRACTICE
def setup_optimizer_with_selective_decay(model, lr=0.001, weight_decay=0.01):
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if 'weight' in name:
            decay_params.append(param)
        elif 'bias' in name:
            no_decay_params.append(param)
    
    optimizer = optim.AdamW([  # Note: AdamW is preferred for weight decay
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params, 'weight_decay': 0}
    ], lr=lr)
    
    return optimizer
```

**Justification:**

1. **Computational Efficiency**: Built-in implementation is optimized in C++/CUDA
2. **Correctness**: Implements weight decay in the optimization step, not the loss function
3. **Maintainability**: Less code to maintain, follows PyTorch conventions
4. **Flexibility**: Easy to apply different weight decay to different parameter groups
5. **Integration**: Works seamlessly with learning rate schedulers and other optimizer features

**AdamW vs Adam for Weight Decay:**
- **AdamW** decouples weight decay from gradient-based update
- **Adam** with weight_decay parameter applies L2 regularization, not true weight decay
- For most cases, AdamW provides better results when weight decay is needed

### 4. Key Learning Points

**Common mistakes to avoid:**
1. Never apply weight decay through multiple mechanisms simultaneously
2. Don't regularize bias terms (generally)
3. Understand the difference between L2 regularization and weight decay
4. Use parameter groups to apply selective regularization
5. Prefer built-in implementations over manual ones for efficiency

**Best practices:**
1. Use AdamW for true weight decay behavior
2. Apply weight decay only to weight matrices, not biases
3. Use parameter groups for fine-grained control
4. Monitor training to ensure regularization strength is appropriate
5. Consider layer-specific weight decay for very deep networks

## Related Concepts/Topics
- PyTorch optimizer parameter groups
- Difference between L2 regularization and weight decay
- AdamW vs Adam for regularization
- Parameter naming conventions in PyTorch
- Debugging machine learning training issues

## Reference
Based on content from "Dive into Deep Learning" Chapter 3.7: Weight Decay and PyTorch documentation