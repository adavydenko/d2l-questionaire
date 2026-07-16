# Question 14: Coding - Complete Linear Regression from Scratch

**Difficulty Level:** Hard  
**Question Type:** Implementation Task  
**Learning Objective:** Test ability to implement complete linear regression pipeline with proper data handling  
**Estimated Time:** 15 minutes

## Question

**Background:** You need to implement a complete linear regression system from scratch using PyTorch. The system should handle data loading, model training with minibatch SGD, and evaluation.

**Your Task:** Complete the missing parts of the following code template:

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import numpy as np

class LinearRegressionModel:
    def __init__(self, n_features, learning_rate=0.01):
        # TODO: Initialize weights and bias with proper gradient tracking
        pass
    
    def forward(self, X):
        # TODO: Implement forward pass
        pass
    
    def compute_loss(self, y_pred, y_true):
        # TODO: Implement MSE loss
        pass
    
    def train_step(self, X, y):
        # TODO: Implement one training step
        # Should include: forward pass, loss computation, backward pass, parameter update
        pass
    
    def train(self, dataloader, epochs=100):
        # TODO: Complete training loop with minibatch SGD
        losses = []
        for epoch in range(epochs):
            epoch_loss = 0
            # TODO: Iterate through minibatches
            pass
        return losses
    
    def predict(self, X):
        # TODO: Make predictions (no gradient tracking needed)
        pass

# Test your implementation
def test_implementation():
    # Generate synthetic data
    torch.manual_seed(42)
    n_samples, n_features = 1000, 3
    X = torch.randn(n_samples, n_features)
    true_w = torch.tensor([1.5, -2.0, 0.5])
    true_b = 0.3
    y = X @ true_w + true_b + 0.1 * torch.randn(n_samples)
    
    # Create dataset and dataloader
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # TODO: Test your model
    pass

if __name__ == "__main__":
    test_implementation()
```

**Requirements:**
1. Implement all TODO sections
2. Use proper gradient management
3. Return training losses for plotting
4. Include prediction functionality
5. Demonstrate the model works on synthetic data
6. Print final learned parameters and compare with true values

## Correct Answer

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import numpy as np

class LinearRegressionModel:
    def __init__(self, n_features, learning_rate=0.01):
        # Initialize weights and bias with proper gradient tracking
        self.w = torch.zeros(n_features, requires_grad=True, dtype=torch.float32)
        self.b = torch.zeros(1, requires_grad=True, dtype=torch.float32)
        self.learning_rate = learning_rate
        
        # Initialize with small random values (better than zeros)
        with torch.no_grad():
            self.w.uniform_(-0.1, 0.1)
            self.b.uniform_(-0.1, 0.1)
    
    def forward(self, X):
        # Implement forward pass: y = Xw + b
        return X @ self.w + self.b
    
    def compute_loss(self, y_pred, y_true):
        # Implement MSE loss
        return torch.mean((y_pred - y_true) ** 2)
    
    def train_step(self, X, y):
        # Forward pass
        y_pred = self.forward(X)
        
        # Compute loss
        loss = self.compute_loss(y_pred, y)
        
        # Backward pass
        loss.backward()
        
        # Update parameters
        with torch.no_grad():
            self.w -= self.learning_rate * self.w.grad
            self.b -= self.learning_rate * self.b.grad
            
            # Zero gradients
            self.w.grad.zero_()
            self.b.grad.zero_()
        
        return loss.item()
    
    def train(self, dataloader, epochs=100):
        # Training loop with minibatch SGD
        losses = []
        
        for epoch in range(epochs):
            epoch_loss = 0
            num_batches = 0
            
            # Iterate through minibatches
            for batch_X, batch_y in dataloader:
                batch_loss = self.train_step(batch_X, batch_y)
                epoch_loss += batch_loss
                num_batches += 1
            
            # Average loss for the epoch
            avg_epoch_loss = epoch_loss / num_batches
            losses.append(avg_epoch_loss)
            
            # Print progress
            if (epoch + 1) % 20 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_epoch_loss:.6f}')
        
        return losses
    
    def predict(self, X):
        # Make predictions without gradient tracking
        with torch.no_grad():
            return self.forward(X)
    
    def get_parameters(self):
        # Return current parameters
        with torch.no_grad():
            return self.w.clone(), self.b.clone()

# Test implementation
def test_implementation():
    # Generate synthetic data
    torch.manual_seed(42)
    n_samples, n_features = 1000, 3
    X = torch.randn(n_samples, n_features)
    true_w = torch.tensor([1.5, -2.0, 0.5])
    true_b = 0.3
    y = X @ true_w + true_b + 0.1 * torch.randn(n_samples)
    
    print(f"True weights: {true_w}")
    print(f"True bias: {true_b}")
    print("\n" + "="*50)
    
    # Create dataset and dataloader
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Initialize and train model
    model = LinearRegressionModel(n_features=n_features, learning_rate=0.01)
    
    print("Training model...")
    losses = model.train(dataloader, epochs=200)
    
    # Get final parameters
    final_w, final_b = model.get_parameters()
    
    print("\n" + "="*50)
    print("Training completed!")
    print(f"Learned weights: {final_w}")
    print(f"Learned bias: {final_b}")
    print(f"Final loss: {losses[-1]:.6f}")
    
    # Calculate parameter errors
    w_error = torch.norm(final_w - true_w).item()
    b_error = abs(final_b.item() - true_b)
    
    print(f"\nParameter errors:")
    print(f"Weight error (L2 norm): {w_error:.6f}")
    print(f"Bias error: {b_error:.6f}")
    
    # Test prediction on new data
    test_X = torch.randn(5, n_features)
    test_predictions = model.predict(test_X)
    true_test_y = test_X @ true_w + true_b
    
    print(f"\nPrediction test on 5 samples:")
    for i in range(5):
        print(f"Sample {i+1}: Predicted={test_predictions[i].item():.3f}, True={true_test_y[i].item():.3f}")
    
    # Plot training loss
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title('Training Loss Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Mean Squared Error')
    plt.grid(True)
    plt.show()
    
    # Verify model performance
    final_predictions = model.predict(X)
    final_mse = torch.mean((final_predictions - y) ** 2).item()
    print(f"\nFinal MSE on training data: {final_mse:.6f}")
    
    return model, losses

if __name__ == "__main__":
    model, training_losses = test_implementation()
```

## Expected Output

> **Note:** Exact loss values vary across runs because `DataLoader` uses `shuffle=True` without a fixed generator seed. The values below are representative; your output will be close but not identical.

```
True weights: tensor([ 1.5000, -2.0000,  0.5000])
True bias: 0.3

==================================================
Training model...
Epoch [20/200], Loss: 0.009676
Epoch [40/200], Loss: 0.009435
Epoch [60/200], Loss: 0.009538
Epoch [80/200], Loss: 0.009354
Epoch [100/200], Loss: 0.009730
Epoch [120/200], Loss: 0.009626
Epoch [140/200], Loss: 0.009340
Epoch [160/200], Loss: 0.009342
Epoch [180/200], Loss: 0.009671
Epoch [200/200], Loss: 0.009379

==================================================
Training completed!
Learned weights: tensor([ 1.5037, -1.9971,  0.5050])
Learned bias: tensor([0.3016])
Final loss: 0.009379

Parameter errors:
Weight error (L2 norm): 0.006839
Bias error: 0.001646

Prediction test on 5 samples:
Sample 1: Predicted=..., True=...
Sample 2: Predicted=..., True=...
...

Final MSE on training data: ~0.009458
```

**What to look for:** All epoch losses should be in the range ~0.009–0.011 (well-converged from epoch 1 onward). Weight and bias errors should be well below 0.01, satisfying the evaluation criterion.

## Key Implementation Details

1. **Proper Initialization:** Small random values work better than zeros
2. **Gradient Management:** Use `torch.no_grad()` for parameter updates
3. **Minibatch Processing:** Iterate through DataLoader for efficient batch processing
4. **Loss Tracking:** Accumulate and average losses across batches
5. **Prediction Mode:** Disable gradients during inference for efficiency
6. **Parameter Access:** Provide method to retrieve learned parameters

## Evaluation Criteria

- **Correctness:** Model should learn parameters close to true values
- **Convergence:** Training loss should decrease monotonically
- **Error Tolerance:** Final parameter errors should be < 0.01
- **Implementation Quality:** Proper gradient handling and code organization

## Related Concepts
- PyTorch DataLoader and Dataset
- Minibatch stochastic gradient descent
- Model evaluation and validation
- Parameter initialization strategies

## Reference
D2L Chapter: Linear Regression - Complete implementation with PyTorch