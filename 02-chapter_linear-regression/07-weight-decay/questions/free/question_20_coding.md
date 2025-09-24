# Question 20: Advanced Weight Decay Implementation Challenge

**Question Type**: Design and Implementation  
**Difficulty Level**: Hard  
**Learning Objective**: Test advanced understanding by implementing custom weight decay variants

## Question Text

**Scenario**: You're working on a research project that requires implementing several advanced weight decay variants that are not available in standard deep learning frameworks. Your task is to implement and compare different regularization approaches.

**Requirements**: Implement the following weight decay variants from scratch:

1. **Adaptive Weight Decay**: Regularization strength adapts based on gradient magnitudes
2. **Layer-wise Weight Decay**: Different regularization for different layers
3. **Temporal Weight Decay**: Regularization strength changes over training epochs
4. **Group Weight Decay**: Different regularization for parameter groups

**Part A: Mathematical Formulation**  
Provide the mathematical formulation for each variant.

**Part B: Implementation**  
Implement all variants in PyTorch with a unified interface.

**Part C: Experimental Comparison**  
Design and implement experiments to compare all variants.

**Part D: Analysis**  
What would be the output of running your implementation on a specific dataset?

## Complete Answer

**Part A: Mathematical Formulation**

### 1. Adaptive Weight Decay
**Concept**: Adjust regularization strength based on gradient magnitudes.

**Mathematical formulation**:
```
λ_adaptive(t) = λ_base × α^{||∇L(w_t)||}

where:
- λ_base: base regularization strength
- α: adaptation factor (typically 0.95-1.05)
- ∇L(w_t): gradient at time t
- ||·||: gradient norm (L2 norm)

Update rule:
w_{t+1} = w_t - η(∇L(w_t) + λ_adaptive(t) × w_t)
```

### 2. Layer-wise Weight Decay
**Concept**: Different regularization strength for different layers.

**Mathematical formulation**:
```
For layer i: λ_i = λ_base × decay_factor^{depth_i}

Total regularization: R = Σ_{i=1}^{L} λ_i × ||w_i||²

where:
- L: number of layers
- decay_factor: layer-wise scaling factor
- depth_i: depth of layer i
```

### 3. Temporal Weight Decay
**Concept**: Regularization strength changes over training time.

**Mathematical formulation**:
```
λ_temporal(t) = λ_base × schedule_function(t, T)

Schedule options:
1. Linear decay: 1 - (t/T)
2. Cosine annealing: 0.5 × (1 + cos(πt/T))
3. Exponential decay: exp(-γt)
4. Warm-up then decay: min(t/warmup, exp(-γ(t-warmup)))

where:
- T: total training epochs
- γ: decay rate
- warmup: warm-up period
```

### 4. Group Weight Decay
**Concept**: Different regularization for parameter groups (e.g., embeddings, attention, output).

**Mathematical formulation**:
```
R = Σ_{g ∈ groups} λ_g × Σ_{p ∈ group_g} ||p||²

where:
- groups: predefined parameter groups
- λ_g: regularization strength for group g
- p: parameter in group g
```

**Part B: Implementation**

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod
from typing import Dict, List, Callable, Optional, Tuple
import math

class WeightDecayVariant(ABC):
    """Abstract base class for weight decay variants"""
    
    def __init__(self, base_lambda: float = 0.01):
        self.base_lambda = base_lambda
        self.current_epoch = 0
        self.gradient_history = []
        
    @abstractmethod
    def compute_regularization_loss(self, model: nn.Module, 
                                  gradients: Optional[Dict] = None) -> torch.Tensor:
        """Compute regularization loss for the current state"""
        pass
    
    @abstractmethod
    def get_effective_lambda(self, param_name: str = None) -> float:
        """Get effective lambda for logging/analysis"""
        pass
    
    def update_state(self, epoch: int, gradients: Optional[Dict] = None):
        """Update internal state (epoch, gradient history, etc.)"""
        self.current_epoch = epoch
        if gradients is not None:
            self.gradient_history.append(gradients)

class AdaptiveWeightDecay(WeightDecayVariant):
    """Weight decay that adapts based on gradient magnitudes"""
    
    def __init__(self, base_lambda: float = 0.01, adaptation_factor: float = 1.02, 
                 gradient_momentum: float = 0.9):
        super().__init__(base_lambda)
        self.adaptation_factor = adaptation_factor
        self.gradient_momentum = gradient_momentum
        self.ema_gradient_norm = 0.0
        
    def compute_regularization_loss(self, model: nn.Module, 
                                  gradients: Optional[Dict] = None) -> torch.Tensor:
        # Compute current gradient norm
        if gradients is not None:
            total_grad_norm = 0.0
            for grad in gradients.values():
                if grad is not None:
                    total_grad_norm += torch.norm(grad).item() ** 2
            total_grad_norm = math.sqrt(total_grad_norm)
            
            # Update EMA of gradient norm
            self.ema_gradient_norm = (self.gradient_momentum * self.ema_gradient_norm + 
                                     (1 - self.gradient_momentum) * total_grad_norm)
        
        # Adapt lambda based on gradient norm
        adaptive_lambda = self.base_lambda * (self.adaptation_factor ** self.ema_gradient_norm)
        
        # Compute regularization loss
        reg_loss = 0.0
        for param in model.parameters():
            if param.requires_grad:
                reg_loss += adaptive_lambda * torch.sum(param ** 2)
                
        return 0.5 * reg_loss  # Factor of 0.5 for mathematical convenience
    
    def get_effective_lambda(self, param_name: str = None) -> float:
        return self.base_lambda * (self.adaptation_factor ** self.ema_gradient_norm)

class LayerwiseWeightDecay(WeightDecayVariant):
    """Different weight decay for different layers"""
    
    def __init__(self, base_lambda: float = 0.01, decay_factor: float = 1.5,
                 layer_groups: Optional[Dict[str, List[str]]] = None):
        super().__init__(base_lambda)
        self.decay_factor = decay_factor
        self.layer_groups = layer_groups or {}
        
    def _get_layer_depth(self, param_name: str) -> int:
        """Determine layer depth from parameter name"""
        # Simple heuristic: count layer numbers in parameter name
        import re
        numbers = re.findall(r'\d+', param_name)
        if numbers:
            return int(numbers[0])  # Use first number as layer index
        return 0
    
    def _get_layer_lambda(self, param_name: str) -> float:
        """Get lambda for specific layer"""
        # Check if parameter belongs to a specific group
        for group_name, param_patterns in self.layer_groups.items():
            if any(pattern in param_name for pattern in param_patterns):
                # Different lambda for different groups
                if 'embedding' in group_name.lower():
                    return self.base_lambda * 0.1  # Light regularization for embeddings
                elif 'output' in group_name.lower():
                    return self.base_lambda * 2.0  # Strong regularization for output
                    
        # Default: depth-based scaling
        depth = self._get_layer_depth(param_name)
        return self.base_lambda * (self.decay_factor ** depth)
    
    def compute_regularization_loss(self, model: nn.Module, 
                                  gradients: Optional[Dict] = None) -> torch.Tensor:
        reg_loss = 0.0
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                layer_lambda = self._get_layer_lambda(name)
                reg_loss += layer_lambda * torch.sum(param ** 2)
                
        return 0.5 * reg_loss
    
    def get_effective_lambda(self, param_name: str = None) -> float:
        if param_name is None:
            return self.base_lambda
        return self._get_layer_lambda(param_name)

class TemporalWeightDecay(WeightDecayVariant):
    """Weight decay that changes over training time"""
    
    def __init__(self, base_lambda: float = 0.01, total_epochs: int = 100,
                 schedule_type: str = 'cosine_annealing', 
                 warmup_epochs: int = 10, min_lambda: float = 0.001):
        super().__init__(base_lambda)
        self.total_epochs = total_epochs
        self.schedule_type = schedule_type
        self.warmup_epochs = warmup_epochs
        self.min_lambda = min_lambda
        
    def _get_schedule_multiplier(self, epoch: int) -> float:
        """Get schedule multiplier for current epoch"""
        if self.schedule_type == 'linear_decay':
            return max(self.min_lambda / self.base_lambda, 
                      1.0 - epoch / self.total_epochs)
        
        elif self.schedule_type == 'cosine_annealing':
            return self.min_lambda / self.base_lambda + \
                   (1.0 - self.min_lambda / self.base_lambda) * \
                   0.5 * (1 + math.cos(math.pi * epoch / self.total_epochs))
        
        elif self.schedule_type == 'exponential_decay':
            gamma = -math.log(self.min_lambda / self.base_lambda) / self.total_epochs
            return math.exp(-gamma * epoch)
        
        elif self.schedule_type == 'warmup_then_decay':
            if epoch < self.warmup_epochs:
                return epoch / self.warmup_epochs
            else:
                progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
                return max(self.min_lambda / self.base_lambda, 
                          math.exp(-3.0 * progress))
        
        return 1.0  # Default: no scheduling
    
    def compute_regularization_loss(self, model: nn.Module, 
                                  gradients: Optional[Dict] = None) -> torch.Tensor:
        schedule_multiplier = self._get_schedule_multiplier(self.current_epoch)
        effective_lambda = self.base_lambda * schedule_multiplier
        
        reg_loss = 0.0
        for param in model.parameters():
            if param.requires_grad:
                reg_loss += effective_lambda * torch.sum(param ** 2)
                
        return 0.5 * reg_loss
    
    def get_effective_lambda(self, param_name: str = None) -> float:
        schedule_multiplier = self._get_schedule_multiplier(self.current_epoch)
        return self.base_lambda * schedule_multiplier

class GroupWeightDecay(WeightDecayVariant):
    """Different weight decay for different parameter groups"""
    
    def __init__(self, base_lambda: float = 0.01, 
                 group_lambdas: Optional[Dict[str, float]] = None):
        super().__init__(base_lambda)
        self.group_lambdas = group_lambdas or {
            'embedding': 0.001,    # Light regularization for embeddings
            'attention': 0.01,     # Moderate regularization for attention
            'feedforward': 0.01,   # Standard regularization for feedforward
            'output': 0.05,        # Strong regularization for output layer
            'bias': 0.0            # No regularization for biases
        }
    
    def _get_param_group(self, param_name: str) -> str:
        """Determine which group a parameter belongs to"""
        param_name_lower = param_name.lower()
        
        if 'embedding' in param_name_lower:
            return 'embedding'
        elif 'attention' in param_name_lower or 'attn' in param_name_lower:
            return 'attention'
        elif 'output' in param_name_lower or 'classifier' in param_name_lower:
            return 'output'
        elif 'bias' in param_name_lower:
            return 'bias'
        elif any(term in param_name_lower for term in ['linear', 'dense', 'fc', 'feedforward', 'ff']):
            return 'feedforward'
        else:
            return 'default'
    
    def compute_regularization_loss(self, model: nn.Module, 
                                  gradients: Optional[Dict] = None) -> torch.Tensor:
        reg_loss = 0.0
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                group = self._get_param_group(name)
                group_lambda = self.group_lambdas.get(group, self.base_lambda)
                reg_loss += group_lambda * torch.sum(param ** 2)
                
        return 0.5 * reg_loss
    
    def get_effective_lambda(self, param_name: str = None) -> float:
        if param_name is None:
            return self.base_lambda
        group = self._get_param_group(param_name)
        return self.group_lambdas.get(group, self.base_lambda)

class AdvancedRegularizationTrainer:
    """Trainer that supports advanced weight decay variants"""
    
    def __init__(self, model: nn.Module, regularizer: WeightDecayVariant,
                 optimizer: optim.Optimizer, device: str = 'cpu'):
        self.model = model.to(device)
        self.regularizer = regularizer
        self.optimizer = optimizer
        self.device = device
        
        # Tracking
        self.train_losses = []
        self.val_losses = []
        self.regularization_losses = []
        self.effective_lambdas = []
        
    def get_gradients(self) -> Dict[str, torch.Tensor]:
        """Extract current gradients"""
        gradients = {}
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                gradients[name] = param.grad.clone()
        return gradients
    
    def train_step(self, X: torch.Tensor, y: torch.Tensor, epoch: int) -> Dict[str, float]:
        """Single training step with advanced regularization"""
        self.model.train()
        
        # Forward pass
        X, y = X.to(self.device), y.to(self.device)
        predictions = self.model(X)
        
        # Main loss
        if len(y.shape) == 1 and len(predictions.shape) == 2:
            y = y.unsqueeze(1)  # Add dimension for regression
        main_loss = nn.MSELoss()(predictions, y)
        
        # Backward pass for main loss
        self.optimizer.zero_grad()
        main_loss.backward(retain_graph=True)
        
        # Get gradients for adaptive regularization
        gradients = self.get_gradients()
        
        # Update regularizer state
        self.regularizer.update_state(epoch, gradients)
        
        # Compute regularization loss
        reg_loss = self.regularizer.compute_regularization_loss(self.model, gradients)
        
        # Add regularization to gradients
        if reg_loss.requires_grad:
            reg_loss.backward()
        
        # Optimization step
        self.optimizer.step()
        
        # Track metrics
        self.train_losses.append(main_loss.item())
        self.regularization_losses.append(reg_loss.item())
        self.effective_lambdas.append(self.regularizer.get_effective_lambda())
        
        return {
            'main_loss': main_loss.item(),
            'reg_loss': reg_loss.item(),
            'total_loss': main_loss.item() + reg_loss.item(),
            'effective_lambda': self.regularizer.get_effective_lambda()
        }
    
    def evaluate(self, X: torch.Tensor, y: torch.Tensor) -> float:
        """Evaluate model on validation data"""
        self.model.eval()
        with torch.no_grad():
            X, y = X.to(self.device), y.to(self.device)
            predictions = self.model(X)
            
            if len(y.shape) == 1 and len(predictions.shape) == 2:
                y = y.unsqueeze(1)
                
            loss = nn.MSELoss()(predictions, y)
            self.val_losses.append(loss.item())
            
        return loss.item()
    
    def train(self, train_loader, val_loader, epochs: int) -> Dict[str, List]:
        """Full training loop"""
        for epoch in range(epochs):
            epoch_metrics = []
            
            for batch_idx, (X, y) in enumerate(train_loader):
                metrics = self.train_step(X, y, epoch)
                epoch_metrics.append(metrics)
            
            # Validation
            val_losses = []
            for X_val, y_val in val_loader:
                val_loss = self.evaluate(X_val, y_val)
                val_losses.append(val_loss)
            
            # Logging
            if epoch % 10 == 0:
                avg_train_loss = np.mean([m['main_loss'] for m in epoch_metrics])
                avg_reg_loss = np.mean([m['reg_loss'] for m in epoch_metrics])
                avg_val_loss = np.mean(val_losses)
                current_lambda = epoch_metrics[-1]['effective_lambda']
                
                print(f"Epoch {epoch:3d}: Train={avg_train_loss:.4f}, "
                      f"Reg={avg_reg_loss:.4f}, Val={avg_val_loss:.4f}, "
                      f"λ={current_lambda:.6f}")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'regularization_losses': self.regularization_losses,
            'effective_lambdas': self.effective_lambdas
        }
```

**Part C: Experimental Comparison**

```python
def create_test_model(input_size: int = 10, hidden_sizes: List[int] = [64, 32], 
                     output_size: int = 1) -> nn.Module:
    """Create a test neural network"""
    layers = []
    prev_size = input_size
    
    for i, hidden_size in enumerate(hidden_sizes):
        layers.extend([
            nn.Linear(prev_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1)
        ])
        prev_size = hidden_size
    
    layers.append(nn.Linear(prev_size, output_size))
    
    return nn.Sequential(*layers)

def generate_synthetic_data(n_samples: int = 1000, n_features: int = 10, 
                           noise: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate synthetic regression data"""
    torch.manual_seed(42)
    X = torch.randn(n_samples, n_features)
    
    # Create true relationship with some sparsity
    true_weights = torch.randn(n_features)
    true_weights[n_features//2:] = 0  # Make half the weights zero
    
    y = X @ true_weights + noise * torch.randn(n_samples)
    return X, y

def compare_regularization_variants():
    """Compare all weight decay variants"""
    # Generate data
    X, y = generate_synthetic_data(n_samples=2000, n_features=20)
    
    # Split data
    n_train = 1500
    X_train, X_val = X[:n_train], X[n_train:]
    y_train, y_val = y[:n_train], y[n_train:]
    
    # Create data loaders
    from torch.utils.data import TensorDataset, DataLoader
    
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    # Define regularization variants to test
    regularizers = {
        'Standard L2': WeightDecayVariant,  # We'll implement a simple standard version
        'Adaptive': AdaptiveWeightDecay,
        'Layer-wise': LayerwiseWeightDecay,
        'Temporal': TemporalWeightDecay,
        'Group': GroupWeightDecay
    }
    
    # For standard L2, create a simple implementation
    class StandardL2(WeightDecayVariant):
        def compute_regularization_loss(self, model, gradients=None):
            reg_loss = 0.0
            for param in model.parameters():
                if param.requires_grad:
                    reg_loss += self.base_lambda * torch.sum(param ** 2)
            return 0.5 * reg_loss
        
        def get_effective_lambda(self, param_name=None):
            return self.base_lambda
    
    regularizers['Standard L2'] = StandardL2
    
    results = {}
    
    for name, regularizer_class in regularizers.items():
        print(f"\nTraining with {name} regularization...")
        
        # Create model and regularizer
        model = create_test_model(input_size=20)
        
        if name == 'Temporal':
            regularizer = regularizer_class(base_lambda=0.01, total_epochs=50, 
                                          schedule_type='cosine_annealing')
        else:
            regularizer = regularizer_class(base_lambda=0.01)
        
        # Create optimizer
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Create trainer
        trainer = AdvancedRegularizationTrainer(model, regularizer, optimizer)
        
        # Train
        history = trainer.train(train_loader, val_loader, epochs=50)
        
        results[name] = history
    
    return results

def plot_comparison_results(results: Dict[str, Dict]):
    """Plot comparison of different regularization variants"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Plot 1: Training losses
    ax1 = axes[0, 0]
    for name, history in results.items():
        # Smooth curves by averaging over windows
        train_losses = history['train_losses']
        if len(train_losses) > 100:
            # Average over batches to get epoch-level losses
            epoch_size = len(train_losses) // 50  # Approximate batches per epoch
            smoothed = [np.mean(train_losses[i:i+epoch_size]) 
                       for i in range(0, len(train_losses), epoch_size)]
        else:
            smoothed = train_losses
            
        ax1.plot(smoothed, label=name, alpha=0.8)
    
    ax1.set_xlabel('Training Steps (smoothed)')
    ax1.set_ylabel('Training Loss')
    ax1.set_title('Training Loss Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Validation losses
    ax2 = axes[0, 1]
    for name, history in results.items():
        val_losses = history['val_losses']
        ax2.plot(val_losses, label=name, alpha=0.8)
    
    ax2.set_xlabel('Validation Steps')
    ax2.set_ylabel('Validation Loss')
    ax2.set_title('Validation Loss Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Regularization losses
    ax3 = axes[0, 2]
    for name, history in results.items():
        reg_losses = history['regularization_losses']
        if len(reg_losses) > 100:
            epoch_size = len(reg_losses) // 50
            smoothed = [np.mean(reg_losses[i:i+epoch_size]) 
                       for i in range(0, len(reg_losses), epoch_size)]
        else:
            smoothed = reg_losses
        ax3.plot(smoothed, label=name, alpha=0.8)
    
    ax3.set_xlabel('Training Steps (smoothed)')
    ax3.set_ylabel('Regularization Loss')
    ax3.set_title('Regularization Loss Comparison')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Effective lambda values
    ax4 = axes[1, 0]
    for name, history in results.items():
        effective_lambdas = history['effective_lambdas']
        if len(effective_lambdas) > 100:
            epoch_size = len(effective_lambdas) // 50
            smoothed = [np.mean(effective_lambdas[i:i+epoch_size]) 
                       for i in range(0, len(effective_lambdas), epoch_size)]
        else:
            smoothed = effective_lambdas
        ax4.plot(smoothed, label=name, alpha=0.8)
    
    ax4.set_xlabel('Training Steps (smoothed)')
    ax4.set_ylabel('Effective λ')
    ax4.set_title('Effective Lambda Over Time')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Final performance comparison
    ax5 = axes[1, 1]
    final_val_losses = [np.mean(history['val_losses'][-5:]) for history in results.values()]
    names = list(results.keys())
    
    bars = ax5.bar(names, final_val_losses, alpha=0.7)
    ax5.set_ylabel('Final Validation Loss')
    ax5.set_title('Final Performance Comparison')
    ax5.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, val in zip(bars, final_val_losses):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f'{val:.4f}', ha='center', va='bottom')
    
    # Plot 6: Overfitting analysis (train-val gap)
    ax6 = axes[1, 2]
    overfitting_gaps = []
    
    for name, history in results.items():
        # Get final training loss (average of last few)
        final_train = np.mean(history['train_losses'][-20:])
        final_val = np.mean(history['val_losses'][-5:])
        gap = final_val - final_train
        overfitting_gaps.append(gap)
    
    bars = ax6.bar(names, overfitting_gaps, alpha=0.7, 
                  color=['red' if gap > 0 else 'green' for gap in overfitting_gaps])
    ax6.set_ylabel('Overfitting Gap (Val - Train)')
    ax6.set_title('Overfitting Analysis')
    ax6.tick_params(axis='x', rotation=45)
    ax6.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    # Add value labels
    for bar, val in zip(bars, overfitting_gaps):
        ax6.text(bar.get_x() + bar.get_width()/2, 
                bar.get_height() + (0.001 if val > 0 else -0.002),
                f'{val:.4f}', ha='center', va='bottom' if val > 0 else 'top')
    
    plt.tight_layout()
    plt.show()
```

**Part D: Analysis and Expected Output**

```python
if __name__ == "__main__":
    print("Advanced Weight Decay Variants Comparison")
    print("="*50)
    
    # Run experiments
    print("Running experiments...")
    results = compare_regularization_variants()
    
    # Plot results
    plot_comparison_results(results)
    
    # Analysis
    print("\n" + "="*50)
    print("ANALYSIS SUMMARY")
    print("="*50)
    
    for name, history in results.items():
        final_train_loss = np.mean(history['train_losses'][-20:])
        final_val_loss = np.mean(history['val_losses'][-5:])
        final_reg_loss = np.mean(history['regularization_losses'][-20:])
        final_lambda = np.mean(history['effective_lambdas'][-20:])
        
        overfitting_gap = final_val_loss - final_train_loss
        
        print(f"\n{name}:")
        print(f"  Final Train Loss: {final_train_loss:.6f}")
        print(f"  Final Val Loss:   {final_val_loss:.6f}")
        print(f"  Overfitting Gap:  {overfitting_gap:.6f}")
        print(f"  Reg Loss:         {final_reg_loss:.6f}")
        print(f"  Effective λ:      {final_lambda:.6f}")
        
        # Interpretation
        if overfitting_gap < 0.01:
            print(f"  → Good generalization")
        elif overfitting_gap < 0.05:
            print(f"  → Moderate overfitting")
        else:
            print(f"  → Significant overfitting")
    
    # Best performer analysis
    best_performer = min(results.keys(), 
                        key=lambda name: np.mean(results[name]['val_losses'][-5:]))
    
    print(f"\nBest Performer: {best_performer}")
    
    # Expected insights
    print("\n" + "="*50)
    print("EXPECTED INSIGHTS")
    print("="*50)
    
    expected_insights = {
        'Adaptive': 'Should adapt to gradient magnitudes; may show varying λ over time',
        'Layer-wise': 'Different layers get different regularization; may show more controlled overfitting',
        'Temporal': 'λ changes over epochs; should show improving generalization as training progresses',
        'Group': 'Different parameter types get different treatment; should balance different parameter groups',
        'Standard L2': 'Baseline performance; consistent λ throughout training'
    }
    
    for variant, insight in expected_insights.items():
        print(f"\n{variant}: {insight}")
```

**Expected Output Analysis:**

1. **Adaptive Weight Decay**: Should show varying effective λ values that correlate with gradient magnitudes. In early training (high gradients), λ should be higher.

2. **Layer-wise Weight Decay**: Should show better control of overfitting, especially if deeper layers get stronger regularization.

3. **Temporal Weight Decay**: Depending on schedule, should show changing λ over time (e.g., high initially, then decreasing with cosine annealing).

4. **Group Weight Decay**: Should show balanced parameter growth across different parameter types.

5. **Standard L2**: Should provide baseline performance with constant λ.

The comparison should reveal which variant works best for the synthetic regression task, with temporal and adaptive variants likely showing superior generalization.

## Estimated Time
60-80 minutes

## Related Concepts
- Advanced regularization techniques
- Adaptive optimization
- Gradient-based adaptation
- Learning rate scheduling
- Parameter grouping
- Experimental design
- Performance analysis
- Custom optimizer implementation