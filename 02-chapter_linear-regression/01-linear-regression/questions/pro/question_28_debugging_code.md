# Question 28: Debugging Linear Regression Code

**Question Type**: Code Debugging  
**Difficulty Level**: Easy to Medium  
**Learning Objective**: Identify and fix common bugs in linear regression implementations  
**Estimated Time**: 15 minutes  
**Related Concepts**: Debugging, Common Errors, PyTorch Best Practices, Numerical Stability

## Question:

The following PyTorch code attempts to implement linear regression, but contains several bugs that prevent it from working correctly. Your task is to:

1. **Identify all bugs** in the code
2. **Explain why each bug is problematic**
3. **Provide the corrected code**
4. **Predict what would happen** if you ran the buggy code

**Buggy Code:**

```python
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

class LinearRegression(nn.Module):
    def __init__(self, input_dim):
        # Bug 1: Missing super().__init__()
        self.linear = nn.Linear(input_dim, 1)
    
    def forward(self, x):
        # Bug 2: Wrong tensor operation
        return torch.matmul(x, self.linear.weight) + self.linear.bias

def train_model(model, X, y, epochs, learning_rate):
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    for epoch in range(epochs):
        # Bug 3: No zero_grad()
        predictions = model(X)
        loss = criterion(predictions, y)
        
        # Bug 4: Wrong order of operations
        optimizer.step()
        loss.backward()
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item()}")

def evaluate_model(model, X, y):
    # Bug 5: Model not in eval mode
    predictions = model(X)
    
    # Bug 6: Gradients not disabled
    mse = nn.MSELoss()(predictions, y)
    
    # Bug 7: Wrong R² calculation
    r_squared = 1 - torch.sum((y - predictions)**2) / torch.sum(y**2)
    
    return mse.item(), r_squared.item()

# Generate data
torch.manual_seed(42)
X = torch.randn(100, 1)
y = 3 * X + 2 + 0.1 * torch.randn(100, 1)

# Bug 8: Incorrect tensor shapes
X = X.squeeze()  # This makes X 1D instead of 2D
y = y.squeeze()  # This makes y 1D instead of 2D

# Initialize and train model
model = LinearRegression(1)

# Bug 9: Missing data preprocessing
train_model(model, X, y, epochs=100, learning_rate=0.01)

# Evaluate
mse, r2 = evaluate_model(model, X, y)
print(f"MSE: {mse}, R²: {r2}")
```

**Questions:**
1. List all bugs with explanations
2. What error messages or unexpected behaviors would occur?
3. Provide the corrected version
4. Explain the importance of each fix

## Correct Answer:

### 1. Bug Identification and Explanations:

**Bug 1: Missing super().__init__() call**
```python
# Buggy:
class LinearRegression(nn.Module):
    def __init__(self, input_dim):
        self.linear = nn.Linear(input_dim, 1)

# Problem: PyTorch nn.Module requires proper initialization
```
**Impact**: The module won't be properly registered with PyTorch's autograd system, causing parameter tracking issues.

**Bug 2: Incorrect matrix multiplication in forward pass**
```python
# Buggy:
return torch.matmul(x, self.linear.weight) + self.linear.bias

# Problem: Dimension mismatch - weight has shape (1, input_dim) but we need (input_dim, 1)
```
**Impact**: Runtime error due to incompatible tensor shapes for matrix multiplication.

**Bug 3: Missing optimizer.zero_grad()**
```python
# Buggy: Gradients accumulate from previous iterations
for epoch in range(epochs):
    predictions = model(X)
    loss = criterion(predictions, y)
    optimizer.step()
    loss.backward()
```
**Impact**: Gradients accumulate, causing exponentially growing updates and training instability.

**Bug 4: Wrong order of backward() and step()**
```python
# Buggy:
optimizer.step()  # Updates parameters before computing gradients
loss.backward()   # Computes gradients after parameters are updated
```
**Impact**: Parameters updated before gradients are computed, making optimization ineffective.

**Bug 5: Model not set to evaluation mode**
```python
# Buggy: Missing model.eval()
def evaluate_model(model, X, y):
    predictions = model(X)
```
**Impact**: Model remains in training mode, which can affect behavior if dropout or batch norm layers are present.

**Bug 6: Gradients not disabled during evaluation**
```python
# Buggy: Missing torch.no_grad()
predictions = model(X)
mse = nn.MSELoss()(predictions, y)
```
**Impact**: Unnecessary gradient computation during evaluation, wasting memory and computation.

**Bug 7: Incorrect R² calculation**
```python
# Buggy:
r_squared = 1 - torch.sum((y - predictions)**2) / torch.sum(y**2)

# Should be:
r_squared = 1 - torch.sum((y - predictions)**2) / torch.sum((y - torch.mean(y))**2)
```
**Impact**: Wrong R² values because denominator should be total sum of squares, not sum of y².

**Bug 8: Incorrect tensor reshaping**
```python
# Buggy:
X = X.squeeze()  # Makes X 1D: shape (100,)
y = y.squeeze()  # Makes y 1D: shape (100,)

# Neural networks expect 2D tensors: (batch_size, features)
```
**Impact**: Dimension mismatch errors when feeding data to the model.

**Bug 9: Missing data preprocessing considerations**
- No feature scaling
- No train/validation split
- No batch processing setup

### 2. Expected Error Messages and Behaviors:

**Runtime Errors:**
```
# From Bug 2:
RuntimeError: mat1 and mat2 shapes cannot be multiplied (100x1 and 1x1)

# From Bug 8:
RuntimeError: Expected 2D tensor, got 1D tensor instead

# From Bug 1 (potential):
AttributeError: 'LinearRegression' object has no attribute '_parameters'
```

**Silent Bugs (No Error but Wrong Results):**
- Bug 3: Training loss oscillates or increases instead of decreasing
- Bug 4: Very slow or no convergence
- Bug 7: Incorrect R² values (often negative or > 1)

### 3. Corrected Code:

```python
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class LinearRegression(nn.Module):
    def __init__(self, input_dim):
        # Fix Bug 1: Proper super() initialization
        super(LinearRegression, self).__init__()
        self.linear = nn.Linear(input_dim, 1)
    
    def forward(self, x):
        # Fix Bug 2: Use the linear layer directly (it handles matrix ops correctly)
        return self.linear(x)

def train_model(model, dataloader, epochs, learning_rate):
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    model.train()  # Set model to training mode
    loss_history = []
    
    for epoch in range(epochs):
        epoch_losses = []
        
        for batch_X, batch_y in dataloader:
            # Fix Bug 3: Zero gradients before backward pass
            optimizer.zero_grad()
            
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            
            # Fix Bug 4: Correct order - backward then step
            loss.backward()
            optimizer.step()
            
            epoch_losses.append(loss.item())
        
        avg_loss = np.mean(epoch_losses)
        loss_history.append(avg_loss)
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {avg_loss:.6f}")
    
    return loss_history

def evaluate_model(model, X, y):
    # Fix Bug 5: Set model to evaluation mode
    model.eval()
    
    # Fix Bug 6: Disable gradient computation
    with torch.no_grad():
        predictions = model(X)
        mse = nn.MSELoss()(predictions, y)
        
        # Fix Bug 7: Correct R² calculation
        y_mean = torch.mean(y)
        ss_tot = torch.sum((y - y_mean) ** 2)
        ss_res = torch.sum((y - predictions) ** 2)
        r_squared = 1 - (ss_res / ss_tot)
    
    return mse.item(), r_squared.item()

def prepare_data(X, y, test_size=0.2, scale_features=True):
    """
    Properly prepare data for training
    """
    # Convert to numpy for sklearn compatibility
    X_np = X.numpy()
    y_np = y.numpy()
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_np, y_np, test_size=test_size, random_state=42
    )
    
    # Feature scaling (optional but often helpful)
    if scale_features:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    
    # Convert back to tensors with proper shapes
    X_train = torch.FloatTensor(X_train)
    X_test = torch.FloatTensor(X_test)
    y_train = torch.FloatTensor(y_train).reshape(-1, 1)  # Ensure 2D
    y_test = torch.FloatTensor(y_test).reshape(-1, 1)    # Ensure 2D
    
    return X_train, X_test, y_train, y_test

# Generate data
torch.manual_seed(42)
X = torch.randn(100, 1)
y = 3 * X + 2 + 0.1 * torch.randn(100, 1)

# Fix Bug 8: Keep proper tensor shapes and add data preprocessing
X_train, X_test, y_train, y_test = prepare_data(X, y, scale_features=False)

# Create DataLoader for proper batch processing
train_dataset = TensorDataset(X_train, y_train)
train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True)

# Initialize and train model
model = LinearRegression(1)
print(f"Initial parameters: weight={model.linear.weight.data.item():.4f}, bias={model.linear.bias.data.item():.4f}")

# Train model
loss_history = train_model(model, train_dataloader, epochs=100, learning_rate=0.01)

# Evaluate on both training and test sets
train_mse, train_r2 = evaluate_model(model, X_train, y_train)
test_mse, test_r2 = evaluate_model(model, X_test, y_test)

print(f"\nTraining - MSE: {train_mse:.6f}, R²: {train_r2:.6f}")
print(f"Test - MSE: {test_mse:.6f}, R²: {test_r2:.6f}")

# Display learned parameters
final_weight = model.linear.weight.data.item()
final_bias = model.linear.bias.data.item()
print(f"\nLearned parameters: weight={final_weight:.4f}, bias={final_bias:.4f}")
print(f"True parameters: weight=3.0, bias=2.0")
```

### 4. Importance of Each Fix:

**Bug 1 Fix - super().__init__():**
- **Critical**: Ensures proper PyTorch module registration
- **Enables**: Parameter tracking, device placement, state dict functionality
- **Best practice**: Always call parent class initializer

**Bug 2 Fix - Use nn.Linear directly:**
- **Simplicity**: Let PyTorch handle matrix operations correctly
- **Maintainability**: Less error-prone than manual matrix multiplication
- **Performance**: Optimized implementations in PyTorch

**Bug 3 Fix - optimizer.zero_grad():**
- **Critical**: Prevents gradient accumulation
- **Impact**: Essential for proper parameter updates
- **Common mistake**: One of the most frequent PyTorch bugs

**Bug 4 Fix - Correct backward/step order:**
- **Fundamental**: Core to how gradient descent works
- **Logic**: Must compute gradients before using them for updates
- **Impact**: Without this, optimization doesn't work at all

**Bug 5 Fix - model.eval():**
- **Good practice**: Proper mode switching
- **Future-proofing**: Important when using dropout, batch norm, etc.
- **Consistency**: Clear separation of training and evaluation phases

**Bug 6 Fix - torch.no_grad():**
- **Performance**: Saves memory and computation
- **Best practice**: Don't compute gradients when not needed
- **Scalability**: Important for large models and datasets

**Bug 7 Fix - Correct R² formula:**
- **Mathematical accuracy**: Ensures proper model evaluation
- **Interpretation**: R² should be between 0 and 1 for meaningful interpretation
- **Debugging**: Correct metrics help identify model issues

**Bug 8 Fix - Proper tensor shapes:**
- **Compatibility**: Neural networks expect specific input shapes
- **Generalization**: Code works with batch processing
- **Debugging**: Clear tensor shapes prevent many runtime errors

**Additional Improvements:**
- **Data splitting**: Proper train/test evaluation
- **Batch processing**: More realistic training setup
- **Error handling**: More robust code structure
- **Documentation**: Clear function documentation

### Key Learning Points:

1. **PyTorch module structure**: Proper inheritance and initialization
2. **Training loop fundamentals**: Correct order of operations
3. **Gradient management**: When to zero, when to disable
4. **Data handling**: Proper tensor shapes and preprocessing
5. **Evaluation best practices**: Separate train/test, correct metrics
6. **Debugging skills**: Identifying common error patterns

This debugging exercise teaches essential PyTorch skills that apply to all deep learning projects, not just linear regression.
