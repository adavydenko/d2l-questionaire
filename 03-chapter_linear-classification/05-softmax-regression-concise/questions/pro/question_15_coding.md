# Question 15: Coding Question - Numerical Stability Implementation

## Question Details
- **Question Number**: 15
- **Type**: Code Implementation and Debugging
- **Difficulty Level**: Medium-Hard
- **Learning Objective**: Implement numerically stable softmax and identify/fix common implementation errors
- **Estimated Time**: 12 minutes
- **Related Concepts**: PyTorch implementation, numerical stability, LogSumExp trick, debugging skills

## Question Text
The following PyTorch implementation of softmax regression contains deliberate numerical stability issues. 

**Part A**: Identify the specific problems in the code below
**Part B**: Fix the implementation to ensure numerical stability
**Part C**: Add monitoring code to detect when stability issues might occur

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class UnstableSoftmaxRegression(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.linear = nn.Linear(input_size, num_classes)
        
    def forward(self, x):
        logits = self.linear(x)
        return logits
    
    def predict_proba(self, x):
        logits = self.forward(x)
        # Problem area 1: Manual softmax implementation
        exp_logits = torch.exp(logits)
        probabilities = exp_logits / torch.sum(exp_logits, dim=1, keepdim=True)
        return probabilities
    
    def compute_loss(self, x, targets):
        probabilities = self.predict_proba(x)
        # Problem area 2: Manual cross-entropy implementation  
        log_probs = torch.log(probabilities)
        selected_log_probs = log_probs.gather(1, targets.unsqueeze(1))
        loss = -torch.mean(selected_log_probs)
        return loss

# Training setup with potential issues
def train_model():
    model = UnstableSoftmaxRegression(784, 10)
    optimizer = torch.optim.SGD(model.parameters(), lr=10.0)  # Problem area 3
    
    # Simulated training data that might cause issues
    x = torch.randn(32, 784) * 100  # Problem area 4: Large input values
    targets = torch.randint(0, 10, (32,))
    
    for epoch in range(100):
        optimizer.zero_grad()
        loss = model.compute_loss(x, targets)
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item()}")
    
    return model
```

## Expected Answer Elements
Students should identify and fix:
1. **Manual softmax implementation** issues
2. **Manual cross-entropy** implementation problems
3. **Learning rate** too high
4. **Input scaling** problems
5. **Add monitoring** for numerical issues
6. **Use framework functions** for stability

## Model Answer

### Part A: Problem Identification

#### Problem 1: Unstable Manual Softmax (Line 12-15)
```python
# PROBLEMATIC CODE:
exp_logits = torch.exp(logits)  # Can overflow for large logits
probabilities = exp_logits / torch.sum(exp_logits, dim=1, keepdim=True)
```
**Issues:**
- Direct `torch.exp()` can overflow when logits are large (>88 in FP32)
- No LogSumExp trick implementation
- Division by potentially very large or infinite values

#### Problem 2: Unstable Manual Cross-Entropy (Line 18-22)
```python
# PROBLEMATIC CODE:
log_probs = torch.log(probabilities)  # Can be log(0) = -inf
selected_log_probs = log_probs.gather(1, targets.unsqueeze(1))
```
**Issues:**
- `torch.log(0)` produces `-inf` when probabilities are zero
- Compounds numerical errors from unstable softmax
- No handling of edge cases

#### Problem 3: Excessive Learning Rate (Line 26)
```python
optimizer = torch.optim.SGD(model.parameters(), lr=10.0)  # Too high!
```
**Issues:**
- Learning rate 10.0 is extremely high (material uses 0.1)
- Can cause parameter explosion and gradient instability
- Leads to oscillatory or divergent training

#### Problem 4: Large Input Values (Line 29)
```python
x = torch.randn(32, 784) * 100  # Scaled by 100!
```
**Issues:**
- Input values with large magnitude lead to large logits
- Exacerbates overflow problems in softmax computation
- Unrealistic for typical normalized input data

### Part B: Fixed Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings

class StableSoftmaxRegression(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.linear = nn.Linear(input_size, num_classes)
        # Initialize weights with smaller variance for stability
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        
    def forward(self, x):
        logits = self.linear(x)
        return logits
    
    def predict_proba(self, x):
        logits = self.forward(x)
        # FIX 1: Use built-in stable softmax
        probabilities = F.softmax(logits, dim=1)
        return probabilities
    
    def compute_loss(self, x, targets):
        logits = self.forward(x)  # Work directly with logits
        # FIX 2: Use built-in stable cross-entropy
        loss = F.cross_entropy(logits, targets)
        return loss
    
    def predict(self, x):
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)

# Fixed training setup
def train_model_stable():
    model = StableSoftmaxRegression(784, 10)
    # FIX 3: Reasonable learning rate
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    
    # FIX 4: Normalized input data
    x = torch.randn(32, 784)  # Standard normal distribution
    targets = torch.randint(0, 10, (32,))
    
    for epoch in range(100):
        optimizer.zero_grad()
        loss = model.compute_loss(x, targets)
        
        # Check for numerical issues
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"WARNING: Numerical instability detected at epoch {epoch}")
            break
            
        loss.backward()
        
        # Gradient clipping for additional stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        if epoch % 10 == 0:
            with torch.no_grad():
                probs = model.predict_proba(x)
                accuracy = (model.predict(x) == targets).float().mean()
                print(f"Epoch {epoch}, Loss: {loss.item():.4f}, Accuracy: {accuracy:.4f}")
    
    return model
```

### Part C: Enhanced Monitoring Implementation

```python
class MonitoredSoftmaxRegression(StableSoftmaxRegression):
    def __init__(self, input_size, num_classes, monitoring=True):
        super().__init__(input_size, num_classes)
        self.monitoring = monitoring
        self.stability_warnings = 0
        
    def forward(self, x):
        logits = super().forward(x)
        
        if self.monitoring:
            self._check_logit_stability(logits)
            
        return logits
    
    def _check_logit_stability(self, logits):
        """Monitor for potential numerical stability issues"""
        max_logit = logits.max().item()
        min_logit = logits.min().item()
        logit_range = max_logit - min_logit
        
        # Check for potential overflow in FP32
        if max_logit > 85:
            warnings.warn(f"Large positive logit detected: {max_logit:.2f}. "
                         f"May cause overflow in naive softmax implementation.")
            self.stability_warnings += 1
            
        # Check for potential underflow
        if min_logit < -85:
            warnings.warn(f"Large negative logit detected: {min_logit:.2f}. "
                         f"May cause underflow in naive softmax implementation.")
            self.stability_warnings += 1
            
        # Check for extreme ranges
        if logit_range > 150:
            warnings.warn(f"Extreme logit range detected: {logit_range:.2f}. "
                         f"This may indicate training instability.")
            self.stability_warnings += 1
    
    def get_stability_report(self):
        return {
            'total_warnings': self.stability_warnings,
            'status': 'stable' if self.stability_warnings == 0 else 'unstable'
        }

# Usage with monitoring
def train_with_monitoring():
    model = MonitoredSoftmaxRegression(784, 10, monitoring=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    
    x = torch.randn(32, 784)
    targets = torch.randint(0, 10, (32,))
    
    for epoch in range(50):
        optimizer.zero_grad()
        loss = model.compute_loss(x, targets)
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0:
            stability_report = model.get_stability_report()
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}, "
                  f"Stability: {stability_report['status']} "
                  f"({stability_report['total_warnings']} warnings)")
    
    return model
```

### Key Improvements Summary

1. **Stable Framework Functions**: Replace manual implementations with `F.softmax` and `F.cross_entropy`
2. **Proper Weight Initialization**: Xavier initialization for better training dynamics
3. **Reasonable Hyperparameters**: Learning rate 0.1 instead of 10.0
4. **Input Normalization**: Standard normal distribution instead of scaled values
5. **Gradient Clipping**: Additional protection against exploding gradients
6. **Numerical Monitoring**: Real-time detection of potential stability issues
7. **Error Handling**: Explicit checks for NaN/infinity values

### Connection to Material Concepts

This implementation directly applies several key concepts from the material:
- **LogSumExp trick**: Implicitly used by `F.softmax` and `F.cross_entropy`
- **Framework best practices**: Using built-in functions for numerical stability
- **Training stability**: Proper learning rate selection (0.1 from material)
- **Monitoring approach**: Detecting the overflow conditions discussed in numerical stability section

### Reference to Material:
The fixes address the specific numerical stability issues discussed in the "Numerical Stability of Softmax and Cross-Entropy" section, implementing the stable computation patterns and avoiding the overflow/underflow problems explicitly warned about in the tutorial.