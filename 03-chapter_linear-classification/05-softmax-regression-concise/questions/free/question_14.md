# Question 14

**Type:** Code Analysis and Debugging  
**Difficulty Level:** Medium  
**Learning Objective:** Identify and fix issues in softmax regression implementation while understanding the underlying concepts

## Question Text

A student has implemented a softmax regression model for CIFAR-10 classification, but their code has several issues. Analyze the following code and answer the questions:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftmaxRegression(nn.Module):
    def __init__(self, input_size, num_classes):
        super(SoftmaxRegression, self).__init__()
        self.linear = nn.Linear(input_size, num_classes)
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x):
        # CIFAR-10 images are 32x32x3
        out = self.linear(x)
        out = self.softmax(out)  # Apply softmax
        return out

def train_model():
    model = SoftmaxRegression(32*32*3, 10)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    
    # Dummy data for testing
    batch_size = 64
    inputs = torch.randn(batch_size, 3, 32, 32)
    targets = torch.randint(0, 10, (batch_size,))
    
    # Training step
    optimizer.zero_grad()
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    loss.backward()
    optimizer.step()
    
    print(f"Loss: {loss.item()}")

if __name__ == "__main__":
    train_model()
```

**Part A:** Identify at least 3 specific issues in this code.  
**Part B:** Provide the corrected version of the code with explanations.  
**Part C:** Explain why these issues would cause problems during training.  
**Part D:** Add appropriate error handling and validation to make the code more robust.

## Correct Answer

**Part A: Issues Identified**

1. **Missing Flatten Layer:**
   - Input tensor shape is (batch_size, 3, 32, 32) but Linear layer expects (batch_size, features)
   - Will cause tensor dimension mismatch error

2. **Unnecessary Softmax in Forward Pass:**
   - Applying softmax before CrossEntropyLoss causes numerical instability
   - CrossEntropyLoss expects raw logits and applies LogSumExp trick internally
   - Results in "double softmax" problem

3. **Tensor Shape Mismatch:**
   - Linear layer initialized with input_size=32*32*3=3072
   - But forward pass receives 4D tensor without flattening
   - RuntimeError will occur on first forward pass

**Part B: Corrected Code**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftmaxRegression(nn.Module):
    def __init__(self, input_size, num_classes):
        super(SoftmaxRegression, self).__init__()
        # Add flatten layer to handle multi-dimensional inputs
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(input_size, num_classes)
        # Remove softmax - handled by CrossEntropyLoss
    
    def forward(self, x):
        # Flatten the input: (batch_size, 3, 32, 32) -> (batch_size, 3072)
        x = self.flatten(x)
        # Apply linear transformation to get logits
        logits = self.linear(x)
        return logits  # Return raw logits, not probabilities

def train_model():
    # Set device for potential GPU usage
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = SoftmaxRegression(32*32*3, 10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    
    # Dummy data for testing
    batch_size = 64
    inputs = torch.randn(batch_size, 3, 32, 32).to(device)
    targets = torch.randint(0, 10, (batch_size,)).to(device)
    
    # Training step
    model.train()  # Set model to training mode
    optimizer.zero_grad()
    
    # Forward pass
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    
    # Backward pass
    loss.backward()
    optimizer.step()
    
    print(f"Loss: {loss.item():.4f}")
    
    # Optional: compute accuracy
    with torch.no_grad():
        _, predicted = torch.max(outputs.data, 1)
        accuracy = (predicted == targets).sum().item() / batch_size
        print(f"Batch Accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    train_model()
```

**Part C: Problems Caused by Issues**

1. **Tensor Dimension Mismatch (Issue 1 & 3):**
   ```
   RuntimeError: mat1 and mat2 shapes cannot be multiplied (64x3x32x32 and 3072xnum_classes)
   ```
   - Linear layer expects 2D input but receives 4D tensor
   - Training cannot proceed past first forward pass

2. **Numerical Instability (Issue 2):**
   ```python
   # What happens with double softmax:
   logits = [2.0, 1.0, 0.5]
   softmax_output = [0.57, 0.31, 0.12]  # First softmax
   
   # CrossEntropyLoss applies softmax again:
   # log(softmax([0.57, 0.31, 0.12]))
   # This compresses the probability distribution further
   ```
   - Probabilities become too concentrated
   - Gradients become very small (vanishing gradient effect)
   - Learning becomes extremely slow or stops entirely

3. **Loss Function Inconsistency:**
   - CrossEntropyLoss expects logits (unbounded values)
   - Feeding probabilities (bounded [0,1]) breaks the mathematical assumptions
   - Loss values become artificially inflated

**Part D: Enhanced Code with Error Handling**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

class SoftmaxRegression(nn.Module):
    def __init__(self, input_size, num_classes):
        super(SoftmaxRegression, self).__init__()
        
        # Validate inputs
        if input_size <= 0:
            raise ValueError(f"input_size must be positive, got {input_size}")
        if num_classes <= 1:
            raise ValueError(f"num_classes must be > 1, got {num_classes}")
        
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(input_size, num_classes)
        
        # Store dimensions for validation
        self.expected_input_size = input_size
        self.num_classes = num_classes
    
    def forward(self, x):
        # Validate input shape
        if x.dim() < 2:
            raise ValueError(f"Input must have at least 2 dimensions, got {x.dim()}")
        
        batch_size = x.size(0)
        
        # Flatten the input
        x = self.flatten(x)
        
        # Validate flattened size
        if x.size(1) != self.expected_input_size:
            raise ValueError(
                f"Expected flattened input size {self.expected_input_size}, "
                f"got {x.size(1)}"
            )
        
        # Forward pass
        logits = self.linear(x)
        
        # Validate output
        if torch.isnan(logits).any():
            logging.warning("NaN values detected in logits")
        if torch.isinf(logits).any():
            logging.warning("Infinite values detected in logits")
        
        return logits
    
    def predict_proba(self, x):
        """Get probability predictions (for inference only)"""
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=1)
    
    def predict(self, x):
        """Get class predictions"""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.argmax(logits, dim=1)

def train_model_robust():
    try:
        # Setup
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        model = SoftmaxRegression(32*32*3, 10).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        
        # Data validation
        batch_size = 64
        inputs = torch.randn(batch_size, 3, 32, 32).to(device)
        targets = torch.randint(0, 10, (batch_size,)).to(device)
        
        # Validate targets are in correct range
        if targets.min() < 0 or targets.max() >= 10:
            raise ValueError("Target labels must be in range [0, 9]")
        
        # Training step with error handling
        model.train()
        optimizer.zero_grad()
        
        outputs = model(inputs)
        
        # Check for numerical issues
        if torch.isnan(outputs).any():
            raise RuntimeError("NaN values in model outputs")
        
        loss = criterion(outputs, targets)
        
        if torch.isnan(loss):
            raise RuntimeError("NaN loss detected")
        
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Metrics
        with torch.no_grad():
            _, predicted = torch.max(outputs, 1)
            accuracy = (predicted == targets).float().mean()
            
        print(f"Loss: {loss.item():.4f}, Accuracy: {accuracy:.4f}")
        
    except Exception as e:
        logging.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train_model_robust()
```

## Detailed Explanation

**Key Learning Points:**
1. **Tensor Shape Management:** Critical for avoiding runtime errors
2. **Loss Function Design:** Understanding when to apply softmax vs. using raw logits
3. **Numerical Stability:** How improper implementation can break training
4. **Defensive Programming:** Importance of validation in ML code

**Connection to Course Material:**
Directly relates to the chapter's emphasis on:
- Proper use of built-in cross-entropy functions
- Understanding the LogSumExp trick implementation
- Avoiding manual softmax computation when using cross-entropy loss

## Estimated Time to Answer
12 minutes

## Related Concepts/Topics
- PyTorch tensor operations
- Neural network debugging techniques
- Loss function implementation
- Error handling in ML code
- Numerical stability in practice