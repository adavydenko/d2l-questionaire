# Question 15: Advanced Coding Exercise

**Question Type:** Programming Problem  
**Difficulty Level:** Hard  
**Learning Objective:** Extend the basic linear regression implementation with advanced features

**Scope note:** Advanced synthesis question drawing on material beyond this chapter (multi-task learning, Lasso regularization, learning rate scheduling, PyTorch Lightning lifecycle hooks, custom DataModule authoring). Requiring four non-trivial features plus a custom DataModule in a single timed question is excessive; the estimated time below reflects a project/take-home setting. In a timed exam, limit to one or two of the four features and drop the MultiTargetSyntheticData requirement, or treat the full problem as an optional bonus.

## Question Text

**Scenario:** You need to enhance the basic LinearRegression class to support:
1. **Multiple output targets** (multi-task regression)
2. **L1 regularization** (Lasso regression)
3. **Learning rate scheduling** with plateau detection
4. **Custom metrics tracking** during training

**Requirements:**

Implement an `AdvancedLinearRegression` class that extends the basic implementation with these features:

```python
# Target interface:
model = AdvancedLinearRegression(
    output_dim=3,           # 3 regression targets
    l1_lambda=0.01,         # L1 regularization strength
    lr=0.03,               # Initial learning rate
    lr_patience=5,          # Epochs to wait before LR reduction
    lr_factor=0.5           # LR reduction factor
)

# Should support multi-target synthetic data:
data = MultiTargetSyntheticData(
    w=torch.tensor([[2, -1, 0.5], [-3.4, 2.1, -1.5]]), # 2 features, 3 targets
    b=torch.tensor([4.2, -1.8, 3.0])                    # 3 biases
)

trainer = d2l.Trainer(max_epochs=20)
trainer.fit(model, data)

# Should track and report custom metrics
metrics = model.get_training_metrics()
print(f"Final RMSE per target: {metrics['rmse']}")
print(f"L1 penalty: {metrics['l1_penalty']}")
```

**Your implementation should handle:**
- Proper multi-target loss computation
- L1 regularization added to loss
- Automatic learning rate reduction when training plateaus
- Metrics collection and reporting

## Correct Answer

```python
import torch
from torch import nn
import torch.nn.functional as F
from d2l import torch as d2l
from collections import defaultdict
import math

class AdvancedLinearRegression(d2l.Module):
    def __init__(self, output_dim=1, l1_lambda=0.0, lr=0.03, 
                 lr_patience=10, lr_factor=0.5):
        super().__init__()
        self.save_hyperparameters()
        
        # Multi-output linear layer
        self.net = nn.LazyLinear(output_dim)
        
        # Parameter initialization
        self.net.weight.data.normal_(0, 0.01)
        self.net.bias.data.fill_(0)
        
        # Learning rate scheduling variables
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.current_lr = lr
        
        # Metrics tracking
        self.training_metrics = defaultdict(list)
        self.epoch_count = 0
        
    def forward(self, X):
        return self.net(X)
        
    def loss(self, y_hat, y):
        # Multi-target MSE loss
        mse_loss = F.mse_loss(y_hat, y, reduction='mean')
        
        # L1 regularization (Lasso penalty)
        l1_penalty = 0.0
        if self.l1_lambda > 0:
            for param in self.net.parameters():
                l1_penalty += torch.sum(torch.abs(param))
            l1_penalty *= self.l1_lambda
            
        total_loss = mse_loss + l1_penalty
        
        # Store metrics for current batch
        self._store_batch_metrics(y_hat, y, mse_loss, l1_penalty)
        
        return total_loss
        
    def _store_batch_metrics(self, y_hat, y, mse_loss, l1_penalty):
        """Store metrics for current batch"""
        with torch.no_grad():
            # RMSE per target
            se_per_target = (y_hat - y) ** 2
            mse_per_target = se_per_target.mean(dim=0)
            rmse_per_target = torch.sqrt(mse_per_target)
            
            # Store metrics
            self.training_metrics['batch_mse'].append(mse_loss.item())
            self.training_metrics['batch_l1_penalty'].append(l1_penalty.item() if isinstance(l1_penalty, torch.Tensor) else float(l1_penalty))
            self.training_metrics['batch_rmse_per_target'].append(rmse_per_target.cpu())
            
    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=self.current_lr)
        return optimizer
        
    def training_step(self, batch):
        """Override training step to implement learning rate scheduling"""
        X, y = batch
        y_hat = self.forward(X)
        loss = self.loss(y_hat, y)
        
        return loss
        
    def on_train_epoch_end(self, outputs):
        """Called at the end of each training epoch"""
        # Calculate average loss for this epoch
        if len(self.training_metrics['batch_mse']) > 0:
            epoch_loss = sum(self.training_metrics['batch_mse'][-len(self.trainer.datamodule.train_dataloader()):]) / len(self.trainer.datamodule.train_dataloader())
            
            # Learning rate scheduling
            if epoch_loss < self.best_loss:
                self.best_loss = epoch_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                
            if self.patience_counter >= self.lr_patience:
                self.current_lr *= self.lr_factor
                self.patience_counter = 0
                print(f"Reducing learning rate to {self.current_lr:.6f}")
                
                # Update optimizer learning rate
                for param_group in self.trainer.optimizers[0].param_groups:
                    param_group['lr'] = self.current_lr
                    
            self.epoch_count += 1
            
    def get_training_metrics(self):
        """Return comprehensive training metrics"""
        if not self.training_metrics['batch_rmse_per_target']:
            return {'rmse': [], 'l1_penalty': 0.0}
            
        # Average RMSE per target over recent batches
        recent_rmse = self.training_metrics['batch_rmse_per_target'][-10:]
        if recent_rmse:
            avg_rmse_per_target = torch.stack(recent_rmse).mean(dim=0)
        else:
            avg_rmse_per_target = torch.zeros(self.output_dim)
            
        # Average L1 penalty
        recent_l1 = self.training_metrics['batch_l1_penalty'][-10:]
        avg_l1_penalty = sum(recent_l1) / len(recent_l1) if recent_l1 else 0.0
        
        return {
            'rmse': avg_rmse_per_target.tolist(),
            'l1_penalty': avg_l1_penalty,
            'total_epochs': self.epoch_count,
            'final_lr': self.current_lr,
            'training_loss_history': self.training_metrics['batch_mse']
        }
        
    def get_w_b(self):
        """Get learned parameters"""
        return (self.net.weight.data, self.net.bias.data)
        
    def evaluate_parameters(self, true_w, true_b):
        """Evaluate parameter estimation accuracy"""
        w_learned, b_learned = self.get_w_b()
        
        w_error = true_w - w_learned.T  # Transpose for proper broadcasting
        b_error = true_b - b_learned
        
        return {
            'w_error': w_error,
            'b_error': b_error,
            'w_relative_error': (w_error.abs() / true_w.abs()).mean(),
            'b_relative_error': (b_error.abs() / true_b.abs()).mean()
        }

# Helper class for multi-target synthetic data
class MultiTargetSyntheticData(d2l.DataModule):
    def __init__(self, w, b, noise=0.01, num_train=1000, num_val=1000, batch_size=32):
        super().__init__()
        self.save_hyperparameters()
        self.w, self.b = w, b  # w: [input_dim, output_dim], b: [output_dim]
        self.input_dim, self.output_dim = w.shape
        
    def get_dataloader(self, train):
        if train:
            X = torch.normal(0, 1, (self.num_train, self.input_dim))
        else:
            X = torch.normal(0, 1, (self.num_val, self.input_dim))
            
        noise = torch.normal(0, self.noise, (X.shape[0], self.output_dim))
        y = torch.matmul(X, self.w) + self.b + noise
        
        dataset = torch.utils.data.TensorDataset(X, y)
        return torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=train)

# Example usage
if __name__ == "__main__":
    # Create model with advanced features
    model = AdvancedLinearRegression(
        output_dim=3,
        l1_lambda=0.01,
        lr=0.03,
        lr_patience=5,
        lr_factor=0.5
    )
    
    # Create multi-target synthetic data
    true_w = torch.tensor([[2.0, -1.0, 0.5], [-3.4, 2.1, -1.5]])
    true_b = torch.tensor([4.2, -1.8, 3.0])
    data = MultiTargetSyntheticData(w=true_w, b=true_b)
    
    # Train the model
    trainer = d2l.Trainer(max_epochs=20)
    trainer.fit(model, data)
    
    # Evaluate results
    metrics = model.get_training_metrics()
    print(f"Final RMSE per target: {metrics['rmse']}")
    print(f"Average L1 penalty: {metrics['l1_penalty']:.6f}")
    print(f"Final learning rate: {metrics['final_lr']:.6f}")
    
    # Parameter evaluation
    param_eval = model.evaluate_parameters(true_w, true_b)
    print(f"Weight relative error: {param_eval['w_relative_error']:.4f}")
    print(f"Bias relative error: {param_eval['b_relative_error']:.4f}")
```

## Detailed Explanation

**Key Implementation Features:**

**1. Multi-Task Architecture:**
- `LazyLinear(output_dim)` creates a layer that outputs multiple targets
- Loss computed across all targets simultaneously
- Metrics tracked per target for detailed analysis

**2. L1 Regularization Implementation:**
```python
for param in self.net.parameters():
    l1_penalty += torch.sum(torch.abs(param))
l1_penalty *= self.l1_lambda
```
- Adds absolute value of all parameters to loss
- Promotes sparsity in learned weights
- Configurable strength via `l1_lambda`

**3. Adaptive Learning Rate Scheduling:**
- Monitors loss plateau using patience counter
- Automatically reduces learning rate when progress stalls
- Updates optimizer parameters dynamically during training

**4. Comprehensive Metrics Tracking:**
- RMSE per target for detailed performance analysis
- L1 penalty tracking to monitor regularization effect
- Training history for convergence analysis

**5. Multi-Target Data Generation:**
- `MultiTargetSyntheticData` class handles multiple output dimensions
- Proper matrix operations for multi-dimensional targets
- Configurable noise and dataset sizes

**Advanced Features Demonstrated:**
- **Inheritance and composition:** Extending base functionality cleanly
- **Hook methods:** Using PyTorch Lightning's lifecycle hooks
- **Dynamic optimization:** Runtime adjustment of training parameters
- **Comprehensive evaluation:** Multiple metrics for thorough assessment

**Expected Output Example:**
```
Reducing learning rate to 0.015000
Reducing learning rate to 0.007500
Final RMSE per target: [0.098, 0.102, 0.095]
Average L1 penalty: 0.234567
Final learning rate: 0.007500
Weight relative error: 0.0234
Bias relative error: 0.0189
```

## Estimated Time to Answer
60-90 minutes (project/take-home context)

## Related Concepts/Topics
- Multi-task learning
- Regularization techniques (Lasso regression)
- Learning rate scheduling strategies
- Metrics design and tracking
- PyTorch Lightning framework patterns
- Advanced neural network training techniques
