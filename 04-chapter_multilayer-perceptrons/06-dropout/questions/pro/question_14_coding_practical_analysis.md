# Question 14: Practical Dropout Analysis and Experimentation

## Question Details
- **Question Number**: 14
- **Question Type**: Practical Coding Exercise
- **Difficulty Level**: Medium
- **Category**: Coding Questions/Exercises (10%)
- **Estimated Time**: 12-15 minutes

## Learning Objective
Test ability to conduct practical experiments with dropout, analyze its effects, and implement adaptive dropout strategies.

## Question

### Part A: Dropout Effect Analysis (6 minutes)
Write a Python script that demonstrates the statistical properties of dropout. Your code should:

1. Create a tensor of shape `(1000, 100)` representing layer activations (use `torch.manual_seed(42)`).
2. Apply **inverted (rescaled) dropout** with dropout probabilities `p ∈ [0.1, 0.3, 0.5, 0.7, 0.9]`; also include the baseline `p=0.0`.
3. For each `p`, compute and report: **mean**, **variance**, and **zero fraction** of the resulting tensor.
4. Produce one histogram per probability value (six subplots total, arranged in a 2×3 grid) showing the activation distribution after dropout.
5. Your answer must confirm two key properties: (a) the **mean is preserved** (approximately constant across all `p`) and (b) the **variance increases** with higher `p`.

```python
import torch
import numpy as np
import matplotlib.pyplot as plt

def analyze_dropout_effects():
    """
    Analyze how dropout affects activation statistics.
    Must return a dict keyed by p with sub-keys: mean, variance, zero_fraction.
    """
    # TODO: Implement this function
    # 1. Create a (1000, 100) tensor with torch.manual_seed(42)
    # 2. Apply inverted dropout at p in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
    # 3. For each p compute mean, variance, zero_fraction
    # 4. Return the statistics dict
    pass

def visualize_dropout_distribution():
    """
    Visualize how dropout changes activation distributions.
    Must produce one histogram per p value and display mean/variance in the title.
    """
    # TODO: Call analyze_dropout_effects() and plot one histogram per p value
    pass
```

### Part B: Adaptive Dropout Implementation (9 minutes)
Implement an adaptive dropout layer that adjusts its dropout probability based on the validation loss trend. Requirements:

- `__init__` must store `current_p`, `min_p`, and `max_p`.
- `update_dropout_rate(validation_loss_history)` receives the **full list of validation losses seen so far**. Use the **last three values** (or fewer if not yet available) to detect a trend: if the loss is **rising** (last value > first of the three), **increase** `current_p` by a fixed `step=0.05`; if the loss is **falling**, **decrease** `current_p` by `step=0.05`. Clamp `current_p` to `[min_p, max_p]` after each update.
- `forward(x)` must apply inverted dropout at `current_p` during training and return `x` unchanged during inference.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveDropout(nn.Module):
    def __init__(self, initial_p=0.5, min_p=0.1, max_p=0.8):
        super().__init__()
        # TODO: Initialize adaptive dropout parameters
        pass
    
    def update_dropout_rate(self, validation_loss_history):
        """
        Update dropout probability based on validation loss trend.

        Args:
            validation_loss_history: List of all validation losses seen so far.
        Overfitting criterion: loss is rising over the last 3 values
            (validation_loss_history[-1] > validation_loss_history[-3]).
        Underfitting criterion: loss is falling over the last 3 values.
        Step size for each update: 0.05. Always clamp to [min_p, max_p].
        """
        # TODO: Implement adaptive logic using last-3-values trend
        pass
    
    def forward(self, x):
        # TODO: Apply inverted dropout at current_p during training;
        # return x unchanged during inference.
        pass

# Usage example:
def test_adaptive_dropout():
    """
    Test the adaptive dropout implementation
    """
    adaptive_layer = AdaptiveDropout(initial_p=0.3)
    
    # Simulate training with changing validation loss
    val_losses = [1.0, 0.8, 0.7, 0.75, 0.8, 0.85]  # Overfitting pattern
    history = []
    for loss in val_losses:
        history.append(loss)
        adaptive_layer.update_dropout_rate(history)
        print(f"Val Loss: {loss:.2f}, Dropout Rate: {adaptive_layer.current_p:.3f}")
```

## Expected Answer

### Part A: Dropout Effect Analysis

```python
import torch
import numpy as np
import matplotlib.pyplot as plt

def analyze_dropout_effects():
    """
    Analyze how dropout affects activation statistics
    """
    # Create simulated layer activations (batch_size=1000, features=100)
    torch.manual_seed(42)
    activations = torch.randn(1000, 100) * 2 + 1  # Mean=1, std=2
    
    dropout_probs = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
    results = {}
    
    for p in dropout_probs:
        # Apply dropout multiple times to get statistics
        dropped_activations = []
        for _ in range(100):  # Multiple samples
            if p == 0:
                dropped = activations
            else:
                mask = torch.rand_like(activations) > p
                dropped = activations * mask.float() / (1 - p)
            dropped_activations.append(dropped)
        
        # Stack and calculate statistics
        stacked = torch.stack(dropped_activations)
        
        results[p] = {
            'mean': stacked.mean().item(),
            'variance': stacked.var().item(),
            'std': stacked.std().item(),
            'zero_fraction': (stacked == 0).float().mean().item(),
            'sample': stacked[0]  # One sample for distribution plotting
        }
    
    return results, activations

def visualize_dropout_distribution():
    """
    Visualize how dropout changes activation distributions
    """
    results, original = analyze_dropout_effects()
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    dropout_probs = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
    
    for i, p in enumerate(dropout_probs):
        ax = axes[i]
        
        # Plot histogram of activations
        sample_data = results[p]['sample'].flatten().numpy()
        ax.hist(sample_data, bins=50, alpha=0.7, density=True)
        
        ax.set_title(f'Dropout p={p}\nMean: {results[p]["mean"]:.3f}, '
                    f'Std: {results[p]["std"]:.3f}')
        ax.set_xlabel('Activation Value')
        ax.set_ylabel('Density')
        
        # Add vertical line for mean
        ax.axvline(results[p]['mean'], color='red', linestyle='--', 
                  label=f'Mean: {results[p]["mean"]:.3f}')
        ax.legend()
    
    plt.tight_layout()
    plt.savefig('dropout_distribution_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print statistical summary
    print("Dropout Statistical Analysis:")
    print("=" * 50)
    for p in dropout_probs:
        print(f"p={p:.1f}: Mean={results[p]['mean']:.3f}, "
              f"Std={results[p]['std']:.3f}, "
              f"Zeros={results[p]['zero_fraction']:.1%}")

# Expected output analysis:
# - Mean should remain approximately constant (around 1.0) due to rescaling
# - Variance should increase with higher dropout probabilities
# - Zero fraction should approximately equal dropout probability
```

### Part B: Adaptive Dropout Implementation

```python
import torch
import torch.nn as nn

class AdaptiveDropout(nn.Module):
    def __init__(self, initial_p=0.5, min_p=0.1, max_p=0.8, 
                 adaptation_rate=0.1, patience=3):
        super().__init__()
        self.current_p = initial_p
        self.min_p = min_p
        self.max_p = max_p
        self.adaptation_rate = adaptation_rate
        self.patience = patience
        
        # Tracking variables
        self.best_loss = float('inf')
        self.no_improve_count = 0
        self.loss_history = []
        
    def update_dropout_rate(self, validation_loss_history):
        """
        Update dropout probability based on validation performance
        
        Strategy:
        - Increase dropout if validation loss is increasing (overfitting)
        - Decrease dropout if both training and validation are high (underfitting)
        - Use smoothed loss trends to avoid noise
        """
        if len(validation_loss_history) < 2:
            return
        
        current_loss = validation_loss_history[-1]
        self.loss_history.extend(validation_loss_history)
        
        # Keep only recent history
        if len(self.loss_history) > 10:
            self.loss_history = self.loss_history[-10:]
        
        # Detect overfitting: validation loss increasing
        if len(self.loss_history) >= 3:
            recent_trend = np.polyfit(range(len(self.loss_history)), 
                                    self.loss_history, 1)[0]
            
            if recent_trend > 0:  # Loss increasing (overfitting)
                self.current_p = min(self.max_p, 
                                   self.current_p + self.adaptation_rate)
                print(f"Overfitting detected, increasing dropout to {self.current_p:.3f}")
            
            elif recent_trend < -0.01 and current_loss > 0.5:  # High loss, decreasing
                self.current_p = max(self.min_p, 
                                   self.current_p - self.adaptation_rate)
                print(f"Underfitting suspected, decreasing dropout to {self.current_p:.3f}")
    
    def forward(self, x):
        if not self.training:
            return x
        
        if self.current_p == 0:
            return x
        
        # Apply dropout with current probability
        mask = torch.rand_like(x) > self.current_p
        return x * mask.float() / (1 - self.current_p)

# Enhanced adaptive dropout with momentum
class EnhancedAdaptiveDropout(AdaptiveDropout):
    def __init__(self, initial_p=0.5, min_p=0.1, max_p=0.8):
        super().__init__(initial_p, min_p, max_p)
        self.momentum = 0.9
        self.grad_p = 0.0  # Momentum for dropout probability changes
        
    def update_dropout_rate(self, validation_loss_history):
        if len(validation_loss_history) < 3:
            return
        
        # Calculate loss gradient (trend)
        recent_losses = validation_loss_history[-3:]
        loss_grad = recent_losses[-1] - recent_losses[0]
        
        # Determine desired change in dropout probability
        if loss_grad > 0.01:  # Overfitting
            desired_change = self.adaptation_rate
        elif loss_grad < -0.01 and recent_losses[-1] > 0.3:  # Underfitting
            desired_change = -self.adaptation_rate
        else:
            desired_change = 0
        
        # Apply momentum
        self.grad_p = self.momentum * self.grad_p + (1 - self.momentum) * desired_change
        
        # Update dropout probability
        self.current_p = np.clip(self.current_p + self.grad_p, 
                               self.min_p, self.max_p)

def test_adaptive_dropout():
    """
    Test the adaptive dropout implementation
    """
    print("Testing Basic Adaptive Dropout:")
    adaptive_layer = AdaptiveDropout(initial_p=0.3, adaptation_rate=0.05)
    
    # Simulate training scenarios
    scenarios = {
        "Overfitting": [1.0, 0.8, 0.7, 0.75, 0.8, 0.85, 0.9],
        "Good Training": [1.0, 0.8, 0.6, 0.4, 0.3, 0.25, 0.2],
        "Underfitting": [2.0, 1.9, 1.8, 1.75, 1.7, 1.68, 1.65]
    }
    
    for scenario_name, val_losses in scenarios.items():
        print(f"\n{scenario_name} Scenario:")
        adaptive_layer.current_p = 0.3  # Reset
        adaptive_layer.loss_history = []
        
        for i, loss in enumerate(val_losses):
            adaptive_layer.update_dropout_rate([loss])
            print(f"  Epoch {i+1}: Val Loss={loss:.3f}, "
                  f"Dropout={adaptive_layer.current_p:.3f}")

# Additional utility function
def compare_dropout_strategies():
    """
    Compare fixed vs adaptive dropout in a simple experiment
    """
    # This would typically involve training actual models
    # Here we provide the framework for such comparison
    
    strategies = {
        'Fixed_0.3': {'type': 'fixed', 'p': 0.3},
        'Fixed_0.5': {'type': 'fixed', 'p': 0.5},
        'Adaptive': {'type': 'adaptive', 'initial_p': 0.4}
    }
    
    print("Framework for comparing dropout strategies:")
    for name, config in strategies.items():
        print(f"  {name}: {config}")
    
    print("\nTo implement full comparison:")
    print("1. Train models with each strategy")
    print("2. Track validation performance over epochs")
    print("3. Measure final generalization gap")
    print("4. Analyze convergence stability")

if __name__ == "__main__":
    # Run the analysis
    print("Running Dropout Effect Analysis...")
    visualize_dropout_distribution()
    
    print("\nTesting Adaptive Dropout...")
    test_adaptive_dropout()
```

**Key Implementation Points:**

### Part A Analysis:
1. **Statistical Preservation**: Demonstrates that properly implemented dropout maintains expected value
2. **Variance Changes**: Shows how dropout increases variance while preserving mean
3. **Distribution Effects**: Visualizes the impact on activation distributions
4. **Zero Fraction**: Confirms that zero fraction matches dropout probability

### Part B Adaptive Implementation:
1. **Trend Detection**: Uses polynomial fitting to detect overfitting/underfitting patterns
2. **Bounded Adaptation**: Ensures dropout probability stays within reasonable bounds
3. **Momentum Option**: Enhanced version includes momentum for smoother adaptation
4. **Practical Testing**: Provides realistic scenarios for validation

## Related Concepts
- Statistical analysis of neural networks
- Adaptive hyperparameter tuning
- Overfitting detection
- Training dynamics visualization
- PyTorch implementation patterns

## Reference from Material
Implements and analyzes the core dropout principles: maintaining "E[h'] = h" and demonstrating how "dropout is a regularization technique designed to reduce overfitting" through practical experimentation.
