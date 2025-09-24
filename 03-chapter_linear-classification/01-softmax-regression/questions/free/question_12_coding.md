# Question 12: Debug and Complete Softmax Training Loop

**Type:** Coding Exercise - Debug and Extend  
**Difficulty Level:** Hard  
**Learning Objective:** Test ability to debug softmax regression implementation and extend it with proper training procedures

## Question:
The following code attempts to implement a complete softmax regression training loop, but contains several bugs and is missing important components. Your task is to:

1. **Identify and fix all bugs** in the existing code
2. **Complete the missing components** marked with TODO
3. **Add proper evaluation metrics** (accuracy, loss tracking)
4. **Explain what each bug was** and why your fixes are correct

**Buggy Code:**
```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

class SoftmaxRegression(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(SoftmaxRegression, self).__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        self.softmax = nn.Softmax()  # BUG 1: Missing dim parameter
    
    def forward(self, x):
        logits = self.linear(x)
        return self.softmax(logits)  # BUG 2: Should return logits for training

# Generate sample data
X, y = make_classification(n_samples=1000, n_features=20, n_classes=5, 
                          n_informative=15, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Convert to tensors
X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)

# Initialize model and optimizer
model = SoftmaxRegression(20, 5)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)  # BUG 3: Learning rate too high

# Training loop
num_epochs = 100
for epoch in range(num_epochs):
    # Forward pass
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    
    # Backward pass
    loss.backward()
    optimizer.step()  # BUG 4: Missing optimizer.zero_grad()
    
    # TODO: Add proper loss tracking and evaluation
    # TODO: Add validation step
    # TODO: Add early stopping mechanism
    
print(\"Training completed\")

# TODO: Implement proper evaluation function
def evaluate_model(model, X_test, y_test):
    # Calculate accuracy and other metrics
    pass
```

## Correct Answer:

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

class SoftmaxRegression(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(SoftmaxRegression, self).__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        # FIXED BUG 1: Removed softmax from model - not needed for training with CrossEntropyLoss
        # CrossEntropyLoss expects raw logits, not probabilities
    
    def forward(self, x):
        logits = self.linear(x)
        return logits  # FIXED BUG 2: Return raw logits for training
    
    def predict_proba(self, x):
        \"\"\"Return probabilities for inference\"\"\"
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=1)

# Generate sample data
X, y = make_classification(n_samples=1000, n_features=20, n_classes=5, 
                          n_informative=15, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Convert to tensors
X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)

# Initialize model and optimizer
model = SoftmaxRegression(20, 5)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)  # FIXED BUG 3: Reduced learning rate

# Training tracking
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

def evaluate_model(model, X, y):
    \"\"\"Evaluate model performance\"\"\"
    model.eval()  # Set to evaluation mode
    with torch.no_grad():
        outputs = model(X)
        loss = criterion(outputs, y)
        _, predicted = torch.max(outputs.data, 1)
        accuracy = (predicted == y).float().mean()
    return loss.item(), accuracy.item()

def early_stopping_check(val_losses, patience=10, min_delta=1e-4):
    \"\"\"Check if training should stop early\"\"\"
    if len(val_losses) < patience:
        return False
    
    recent_losses = val_losses[-patience:]
    return all(recent_losses[i] <= recent_losses[i+1] + min_delta 
              for i in range(len(recent_losses)-1))

# Training loop
num_epochs = 200
patience = 15
best_val_loss = float('inf')

print(\"Starting training...\")
print(f\"{'Epoch':<6} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12}\")
print(\"-\" * 60)

for epoch in range(num_epochs):
    # Training phase
    model.train()  # Set to training mode
    
    # Forward pass
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    
    # Backward pass
    optimizer.zero_grad()  # FIXED BUG 4: Clear gradients before backward pass
    loss.backward()
    optimizer.step()
    
    # Calculate training metrics
    train_loss, train_acc = evaluate_model(model, X_train, y_train)
    train_losses.append(train_loss)
    train_accuracies.append(train_acc)
    
    # Validation phase
    val_loss, val_acc = evaluate_model(model, X_test, y_test)
    val_losses.append(val_loss)
    val_accuracies.append(val_acc)
    
    # Print progress every 20 epochs
    if (epoch + 1) % 20 == 0:
        print(f\"{epoch+1:<6} {train_loss:<12.4f} {train_acc:<12.4f} {val_loss:<12.4f} {val_acc:<12.4f}\")\
    
    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_state = model.state_dict().copy()
    
    if early_stopping_check(val_losses, patience):
        print(f\"\\nEarly stopping at epoch {epoch + 1}\")\
        model.load_state_dict(best_model_state)  # Restore best model
        break

print(\"\\nTraining completed\")\n\n# Final evaluation\nfinal_train_loss, final_train_acc = evaluate_model(model, X_train, y_train)\nfinal_val_loss, final_val_acc = evaluate_model(model, X_test, y_test)\n\nprint(f\"\\nFinal Results:\")\nprint(f\"Training - Loss: {final_train_loss:.4f}, Accuracy: {final_train_acc:.4f}\")\nprint(f\"Validation - Loss: {final_val_loss:.4f}, Accuracy: {final_val_acc:.4f}\")\n\n# Plot training curves\nplt.figure(figsize=(12, 4))\n\nplt.subplot(1, 2, 1)\nplt.plot(train_losses, label='Training Loss')\nplt.plot(val_losses, label='Validation Loss')\nplt.xlabel('Epoch')\nplt.ylabel('Loss')\nplt.title('Training and Validation Loss')\nplt.legend()\n\nplt.subplot(1, 2, 2)\nplt.plot(train_accuracies, label='Training Accuracy')\nplt.plot(val_accuracies, label='Validation Accuracy')\nplt.xlabel('Epoch')\nplt.ylabel('Accuracy')\nplt.title('Training and Validation Accuracy')\nplt.legend()\n\nplt.tight_layout()\nplt.show()\n\n# Demonstrate prediction with probabilities\nprint(\"\\nSample Predictions:\")\nwith torch.no_grad():\n    sample_probs = model.predict_proba(X_test[:5])\n    sample_preds = torch.argmax(sample_probs, dim=1)\n    \n    for i in range(5):\n        print(f\"Sample {i+1}: Predicted class = {sample_preds[i].item()}, True class = {y_test[i].item()}\")\n        print(f\"           Probabilities = {sample_probs[i].numpy()}\")\n```\n\n## Bug Analysis and Explanations:\n\n### **Bug 1: Incorrect Softmax Usage**\n```python\n# WRONG\nself.softmax = nn.Softmax()  # Missing dim parameter\n\n# FIXED\n# Removed softmax from model entirely\n```\n**Explanation:** When using `CrossEntropyLoss`, the model should output raw logits, not probabilities. `CrossEntropyLoss` internally applies softmax and computes the negative log-likelihood. Adding softmax in the model would apply it twice, leading to incorrect training.\n\n### **Bug 2: Returning Probabilities Instead of Logits**\n```python\n# WRONG\nreturn self.softmax(logits)\n\n# FIXED  \nreturn logits\n```\n**Explanation:** For training with `CrossEntropyLoss`, the model must return raw logits. The loss function expects logits and applies softmax internally for numerical stability.\n\n### **Bug 3: Learning Rate Too High**\n```python\n# WRONG\noptimizer = optim.SGD(model.parameters(), lr=0.1)\n\n# FIXED\noptimizer = optim.SGD(model.parameters(), lr=0.01)\n```\n**Explanation:** A learning rate of 0.1 is typically too high for most problems and can cause the optimizer to overshoot the minimum or diverge. Starting with 0.01 is more conservative and stable.\n\n### **Bug 4: Missing Gradient Clearing**\n```python\n# WRONG\nloss.backward()\noptimizer.step()\n\n# FIXED\noptimizer.zero_grad()\nloss.backward() \noptimizer.step()\n```\n**Explanation:** PyTorch accumulates gradients by default. Without `zero_grad()`, gradients from previous iterations accumulate, leading to incorrect parameter updates and poor convergence.\n\n## Added Components:\n\n1. **Proper Evaluation Function:** Calculates both loss and accuracy\n2. **Training/Validation Tracking:** Monitors performance on both sets\n3. **Early Stopping:** Prevents overfitting\n4. **Visualization:** Plots training curves\n5. **Model State Management:** Saves and restores best model\n6. **Prediction Interface:** Separate method for getting probabilities\n\n## Related Concepts:\n- PyTorch training best practices\n- Gradient accumulation vs clearing\n- Early stopping techniques\n- Model evaluation and monitoring\n- Loss function compatibility\n\n**Estimated Time:** 20 minutes\n\n**Reference:** PyTorch implementation best practices and common debugging techniques