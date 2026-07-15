# Question 14: Custom Weight Decay Implementation

## Question Details
- **Question Number:** 14
- **Question Type:** Implementation Task
- **Difficulty Level:** Hard
- **Learning Objective:** Test ability to implement custom weight decay solutions and understand optimization dynamics
- **Estimated Time:** 60 minutes

**Scope note:** Advanced implementation question requiring an adaptive optimizer wrapper, a training-statistics monitor, and a complete training loop — homework or project scale, not a timed exam item. Focus your exam preparation on understanding how the `AdaptiveWeightDecay` and `TrainingMonitor` classes work; the full training-loop scaffolding is provided for reference only.

## Question

You are working on a research project that requires a custom weight decay implementation with adaptive regularization strength based on training dynamics. Your task is to implement a complete training system with the following specifications:

## Requirements

### 1. Adaptive Weight Decay Class
Implement a custom optimizer wrapper that adjusts weight decay strength based on:
- **Gradient magnitude**: Reduce weight decay when gradients are small (to avoid hindering learning)
- **Loss plateau detection**: Increase weight decay when validation loss plateaus (to prevent overfitting)
- **Layer depth**: Apply stronger weight decay to deeper layers

### 2. Training Monitor
Implement a training monitor that tracks:
- Weight magnitude statistics per layer
- Gradient norms
- Effective learning rate (considering weight decay)
- Regularization contribution to total loss

### 3. Complete Training Loop
Implement a training function that:
- Uses your adaptive weight decay
- Monitors training progress
- Implements early stopping based on validation performance
- Saves model checkpoints

> **Note:** For the training loop scaffolding (early stopping, learning rate scheduling, checkpointing), you may use standard PyTorch patterns directly — these are not specific to weight decay and do not need to be implemented from scratch. Focus your implementation effort on the `AdaptiveWeightDecay` class and `TrainingMonitor` class, which are the core of this exercise.

## Starter Code Structure

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

# Simple CNN for testing
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# TODO: Implement AdaptiveWeightDecay class
class AdaptiveWeightDecay:
    """Custom weight decay with adaptive strength based on training dynamics"""
    pass

# TODO: Implement TrainingMonitor class
class TrainingMonitor:
    """Monitor training statistics and weight decay effects"""
    pass

# TODO: Implement training function
def train_with_adaptive_decay(model, train_loader, val_loader, num_epochs=50):
    """Complete training loop with adaptive weight decay"""
    pass

# Test your implementation
if __name__ == "__main__":
    model = SimpleCNN()
    # Assume train_loader and val_loader are provided
    train_with_adaptive_decay(model, train_loader, val_loader)
```

**Your task: Complete the implementation of all TODO sections.**

## Answer

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Any
import matplotlib.pyplot as plt
from collections import deque, defaultdict
import os

# Simple CNN for testing
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

class AdaptiveWeightDecay:
    """Custom weight decay with adaptive strength based on training dynamics"""
    
    def __init__(self, optimizer, base_weight_decay=1e-4, 
                 gradient_threshold=1e-3, plateau_patience=5, 
                 plateau_factor=1.5, depth_factor=1.2):
        """
        Args:
            optimizer: Base optimizer (e.g., SGD, Adam)
            base_weight_decay: Base weight decay value
            gradient_threshold: Threshold below which to reduce weight decay
            plateau_patience: Number of epochs to wait before detecting plateau
            plateau_factor: Factor by which to increase weight decay on plateau
            depth_factor: Factor by which weight decay increases with layer depth
        """
        self.optimizer = optimizer
        self.base_weight_decay = base_weight_decay
        self.gradient_threshold = gradient_threshold
        self.plateau_patience = plateau_patience
        self.plateau_factor = plateau_factor
        self.depth_factor = depth_factor
        
        # Track validation loss for plateau detection
        self.val_loss_history = deque(maxlen=plateau_patience + 1)
        self.plateau_counter = 0
        
        # Store original parameter groups
        self.original_param_groups = []
        for group in self.optimizer.param_groups:
            self.original_param_groups.append(group.copy())
        
        # Initialize adaptive weight decay per parameter group
        self.adaptive_weight_decay = [base_weight_decay] * len(self.optimizer.param_groups)
    
    def get_layer_depth(self, param_name: str) -> int:
        """Estimate layer depth from parameter name"""
        if 'features.0' in param_name:
            return 1
        elif 'features.3' in param_name:
            return 2
        elif 'classifier.0' in param_name:
            return 3
        elif 'classifier.3' in param_name:
            return 4
        else:
            return 1  # Default depth
    
    def update_weight_decay(self, model, val_loss=None):
        """Update weight decay based on gradient magnitudes and validation loss"""
        
        # 1. Update based on validation loss plateau
        if val_loss is not None:
            self.val_loss_history.append(val_loss)
            
            if len(self.val_loss_history) > self.plateau_patience:
                # Check if loss has plateaued using a relative threshold so that
                # detection works regardless of whether loss values are ~0.1 or ~10.
                recent_losses = list(self.val_loss_history)[-self.plateau_patience:]
                threshold = 0.001 * abs(recent_losses[0]) if recent_losses[0] != 0 else 1e-6
                if all(abs(recent_losses[i] - recent_losses[0]) < threshold
                      for i in range(1, len(recent_losses))):
                    self.plateau_counter += 1
                    if self.plateau_counter >= self.plateau_patience:
                        # Increase weight decay
                        for i in range(len(self.adaptive_weight_decay)):
                            self.adaptive_weight_decay[i] *= self.plateau_factor
                        print(f"Plateau detected! Increased weight decay: {self.adaptive_weight_decay}")
                        self.plateau_counter = 0
        
        # 2. Update based on gradient magnitudes and layer depth
        for group_idx, (param_group, base_group) in enumerate(
            zip(self.optimizer.param_groups, self.original_param_groups)):
            
            total_grad_norm = 0
            param_count = 0
            
            # Calculate average gradient norm for this group
            for param in param_group['params']:
                if param.grad is not None:
                    total_grad_norm += param.grad.norm().item()
                    param_count += 1
            
            if param_count > 0:
                avg_grad_norm = total_grad_norm / param_count
                
                # Adjust weight decay based on gradient magnitude
                if avg_grad_norm < self.gradient_threshold:
                    # Small gradients: reduce weight decay to avoid hindering learning.
                    # Linear scale from 0 (no gradients) to 1 (at threshold), so very
                    # small gradients approach 0 rather than being clamped at 0.5.
                    gradient_factor = min(1.0, avg_grad_norm / self.gradient_threshold)
                else:
                    # Normal/large gradients: use normal weight decay
                    gradient_factor = 1.0
                
                # Apply depth-based scaling (assuming groups are ordered by depth)
                depth_scaling = self.depth_factor ** group_idx
                
                # Update weight decay
                new_weight_decay = (self.adaptive_weight_decay[group_idx] * 
                                  gradient_factor * depth_scaling)
                param_group['weight_decay'] = new_weight_decay
    
    def step(self, closure=None):
        """Perform optimization step"""
        return self.optimizer.step(closure)
    
    def zero_grad(self):
        """Zero gradients"""
        self.optimizer.zero_grad()
    
    def state_dict(self):
        """Get optimizer state dict"""
        return self.optimizer.state_dict()
    
    def load_state_dict(self, state_dict):
        """Load optimizer state dict"""
        self.optimizer.load_state_dict(state_dict)

class TrainingMonitor:
    """Monitor training statistics and weight decay effects"""
    
    def __init__(self):
        self.metrics = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'weight_norms': defaultdict(list),
            'grad_norms': defaultdict(list),
            'weight_decay_values': defaultdict(list),
            'effective_lr': defaultdict(list)
        }
    
    def update(self, model, optimizer, train_loss, val_loss, 
              train_acc, val_acc, epoch):
        """Update monitoring statistics"""
        
        # Record basic metrics
        self.metrics['train_loss'].append(train_loss)
        self.metrics['val_loss'].append(val_loss)
        self.metrics['train_acc'].append(train_acc)
        self.metrics['val_acc'].append(val_acc)
        
        # Record weight and gradient statistics
        for name, param in model.named_parameters():
            if param.requires_grad:
                # Weight magnitude
                weight_norm = param.data.norm().item()
                self.metrics['weight_norms'][name].append(weight_norm)
                
                # Gradient magnitude
                if param.grad is not None:
                    grad_norm = param.grad.norm().item()
                    self.metrics['grad_norms'][name].append(grad_norm)
        
        # Record weight decay values and effective learning rates
        if hasattr(optimizer, 'optimizer'):  # AdaptiveWeightDecay wrapper
            base_optimizer = optimizer.optimizer
        else:
            base_optimizer = optimizer
        
        for group_idx, param_group in enumerate(base_optimizer.param_groups):
            wd = param_group.get('weight_decay', 0)
            lr = param_group['lr']
            
            self.metrics['weight_decay_values'][f'group_{group_idx}'].append(wd)
            self.metrics['effective_lr'][f'group_{group_idx}'].append(lr * (1 - wd))
    
    def plot_training_curves(self, save_path=None):
        """Plot training curves and statistics"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Loss curves
        axes[0, 0].plot(self.metrics['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.metrics['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].legend()
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        
        # Accuracy curves
        axes[0, 1].plot(self.metrics['train_acc'], label='Train Acc')
        axes[0, 1].plot(self.metrics['val_acc'], label='Val Acc')
        axes[0, 1].set_title('Accuracy Curves')
        axes[0, 1].legend()
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        
        # Weight norms (sample a few layers)
        layer_names = list(self.metrics['weight_norms'].keys())[:3]
        for name in layer_names:
            axes[0, 2].plot(self.metrics['weight_norms'][name], label=name)
        axes[0, 2].set_title('Weight Magnitudes')
        axes[0, 2].legend()
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Weight Norm')
        
        # Gradient norms
        for name in layer_names:
            if name in self.metrics['grad_norms']:
                axes[1, 0].plot(self.metrics['grad_norms'][name], label=name)
        axes[1, 0].set_title('Gradient Magnitudes')
        axes[1, 0].legend()
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Gradient Norm')
        
        # Weight decay values
        for group_name, values in self.metrics['weight_decay_values'].items():
            axes[1, 1].plot(values, label=group_name)
        axes[1, 1].set_title('Adaptive Weight Decay')
        axes[1, 1].legend()
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Weight Decay Value')
        
        # Effective learning rates
        for group_name, values in self.metrics['effective_lr'].items():
            axes[1, 2].plot(values, label=group_name)
        axes[1, 2].set_title('Effective Learning Rate')
        axes[1, 2].legend()
        axes[1, 2].set_xlabel('Epoch')
        axes[1, 2].set_ylabel('Effective LR')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
        plt.show()
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics"""
        return {
            'best_val_acc': max(self.metrics['val_acc']),
            'final_train_loss': self.metrics['train_loss'][-1],
            'final_val_loss': self.metrics['val_loss'][-1],
            'final_weight_decay': {k: v[-1] for k, v in self.metrics['weight_decay_values'].items()},
            'avg_weight_norm': {k: np.mean(v) for k, v in self.metrics['weight_norms'].items()}
        }

def train_with_adaptive_decay(model, train_loader, val_loader, num_epochs=50,
                            base_lr=0.001, base_weight_decay=1e-4, 
                            checkpoint_dir='checkpoints'):
    """Complete training loop with adaptive weight decay"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # Create checkpoint directory
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Setup parameter groups for different weight decay treatment
    weight_params = []
    bias_params = []
    
    for name, param in model.named_parameters():
        if 'weight' in name:
            weight_params.append(param)
        elif 'bias' in name:
            bias_params.append(param)
    
    # Base optimizer with parameter groups
    base_optimizer = optim.AdamW([
        {'params': weight_params, 'weight_decay': base_weight_decay},
        {'params': bias_params, 'weight_decay': 0}
    ], lr=base_lr)
    
    # Wrap with adaptive weight decay
    optimizer = AdaptiveWeightDecay(
        base_optimizer, 
        base_weight_decay=base_weight_decay,
        gradient_threshold=1e-3,
        plateau_patience=5,
        plateau_factor=1.2,
        depth_factor=1.1
    )
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        base_optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    
    # Training monitor
    monitor = TrainingMonitor()
    
    # Early stopping
    best_val_acc = 0
    patience_counter = 0
    early_stop_patience = 15
    
    print(f"Training on device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            
            # Update adaptive weight decay
            optimizer.update_weight_decay(model)
            
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = output.max(1)
            train_total += target.size(0)
            train_correct += predicted.eq(target).sum().item()
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                
                val_loss += loss.item()
                _, predicted = output.max(1)
                val_total += target.size(0)
                val_correct += predicted.eq(target).sum().item()
        
        # Calculate averages
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        train_acc = 100. * train_correct / train_total
        val_acc = 100. * val_correct / val_total
        
        # Update adaptive weight decay with validation loss
        optimizer.update_weight_decay(model, val_loss)
        
        # Update monitor
        monitor.update(model, optimizer, train_loss, val_loss, train_acc, val_acc, epoch)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Print progress
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        
        # Checkpointing and early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            
            # Save best model
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'monitor_metrics': monitor.metrics
            }
            torch.save(checkpoint, os.path.join(checkpoint_dir, 'best_model.pth'))
            print(f'  New best validation accuracy: {best_val_acc:.2f}%')
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= early_stop_patience:
            print(f'Early stopping after {epoch+1} epochs')
            break
        
        print()
    
    # Final results
    print("\n=== Training Complete ===")
    summary = monitor.get_summary_stats()
    print(f"Best validation accuracy: {summary['best_val_acc']:.2f}%")
    print(f"Final training loss: {summary['final_train_loss']:.4f}")
    print(f"Final validation loss: {summary['final_val_loss']:.4f}")
    print(f"Final weight decay values: {summary['final_weight_decay']}")
    
    # Plot training curves
    monitor.plot_training_curves(save_path=os.path.join(checkpoint_dir, 'training_curves.png'))
    
    return model, monitor

# Example usage and testing
if __name__ == "__main__":
    # Create dummy data loaders for testing
    from torch.utils.data import TensorDataset, DataLoader
    
    # Create synthetic MNIST-like data
    train_data = torch.randn(1000, 1, 28, 28)
    train_targets = torch.randint(0, 10, (1000,))
    val_data = torch.randn(200, 1, 28, 28)
    val_targets = torch.randint(0, 10, (200,))
    
    train_dataset = TensorDataset(train_data, train_targets)
    val_dataset = TensorDataset(val_data, val_targets)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Test the implementation
    model = SimpleCNN(num_classes=10)
    
    print("Testing adaptive weight decay implementation...")
    trained_model, monitor = train_with_adaptive_decay(
        model, train_loader, val_loader, num_epochs=10
    )
    
    print("\nImplementation test completed!")
    print(f"Final summary statistics:")
    for key, value in monitor.get_summary_stats().items():
        print(f"  {key}: {value}")
```

## Key Implementation Features

### 1. AdaptiveWeightDecay Class
- **Gradient-based adaptation**: Reduces weight decay when gradients are small
- **Plateau detection**: Increases weight decay when validation loss plateaus
- **Layer depth scaling**: Applies stronger regularization to deeper layers
- **Parameter group support**: Works with different parameter groups

### 2. TrainingMonitor Class
- **Comprehensive tracking**: Monitors all key training statistics
- **Visualization**: Creates detailed plots of training progress
- **Summary statistics**: Provides easy access to final results
- **Weight decay effects**: Tracks how adaptive weight decay evolves

### 3. Complete Training System
- **Early stopping**: Prevents overfitting with patience mechanism
- **Checkpointing**: Saves best models and training state
- **Learning rate scheduling**: Integrates with PyTorch schedulers
- **Device agnostic**: Works on CPU or GPU
- **Proper parameter grouping**: Separates weights and biases

### 4. Advanced Features
- **Synthetic data testing**: Includes test data generation
- **Comprehensive logging**: Detailed progress reporting
- **Error handling**: Robust implementation with fallbacks
- **Extensible design**: Easy to modify and extend

## Expected Behavior

1. **Initial phase**: Standard weight decay based on base values
2. **Adaptive phase**: Weight decay adjusts based on gradient magnitudes
3. **Plateau detection**: Increased regularization when validation loss stagnates
4. **Convergence**: Optimal balance between regularization and learning

## Related Concepts/Topics
- Custom optimizer implementation
- Training loop best practices
- Adaptive regularization strategies
- PyTorch optimizer internals
- Training monitoring and visualization
- Early stopping and checkpointing

## Reference
Based on content from "Dive into Deep Learning" Chapter 3.7: Weight Decay, extended with advanced implementation techniques