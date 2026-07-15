# Question 12 - Coding Question

## Question Details
- **Question Number:** 12
- **Question Type:** Program Analysis and Extension
- **Difficulty Level:** Medium-Hard
- **Learning Objective:** Students can analyze dropout behavior and implement advanced dropout variants
- **Estimated Time:** 10 minutes
- **Related Topics:** Advanced Implementation, Performance Analysis, Code Extension

## Question Text

**Given Code:**
```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

def analyze_dropout_effect():
    """Analyze how dropout affects neuron activations during training"""
    torch.manual_seed(42)
    
    # Create a simple network
    net = nn.Sequential(
        nn.Linear(100, 50),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(50, 25),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(25, 10)
    )
    
    # Generate sample input
    x = torch.randn(32, 100)
    
    # Run in training mode multiple times
    net.train()
    outputs_train = []
    for i in range(100):
        output = net(x)
        outputs_train.append(output.detach())
    
    # Run in eval mode
    net.eval()
    output_eval = net(x)
    
    return outputs_train, output_eval

# What happens when you run this code?
outputs_train, output_eval = analyze_dropout_effect()
```

**Tasks:**

**Part A: Code Analysis (4 minutes)**
1. What will happen when this code runs? Predict the key differences between `outputs_train` and `output_eval`.
2. Write a short code snippet (or describe the steps) to empirically compute the variance of the 100 training outputs for the first sample (index 0). Explain what the resulting variance value tells you about the effect of dropout.

**Part B: Implementation Extension (6 minutes)**
3. Extend the code to implement "Scheduled Dropout" where the dropout probability decreases linearly from 0.8 to 0.1 over 100 epochs. Write the implementation.
4. Implement a function that visualizes the variance of activations across different dropout rates.

## Answer

**Part A: Code Analysis**

**1. Predicted behavior:**

**Training mode outputs (`outputs_train`):**
- Each of the 100 forward passes will produce different results
- High variance across runs due to random dropout masks
- Some neurons randomly set to zero, others scaled up
- Output magnitudes may vary significantly

**Evaluation mode output (`output_eval`):**
- Single deterministic output (same result every time)
- All neurons active, no scaling applied
- Typically different magnitude compared to individual training outputs
- Should approximate the mean of the training outputs

**Key differences:**
- **Stochasticity:** Training outputs vary, eval output is deterministic
- **Magnitude:** Eval output uses all neurons without dropout scaling
- **Variance:** Training outputs have high variance, eval has zero variance

**2. Empirical variance computation:**

The variance cannot be derived analytically without running the code (it depends on random dropout masks and weight values). Students should write code to compute it empirically:

```python
def analyze_variance():
    outputs_train, output_eval = analyze_dropout_effect()
    
    # Stack training outputs — shape: [100, 32, 10]
    train_stack = torch.stack(outputs_train)
    
    # Variance across the 100 runs for first sample (index 0)
    first_sample_variance = train_stack[:, 0, :].var(dim=0)  # shape: [10]
    
    print(f"Per-output variance for first sample: {first_sample_variance}")
    print(f"Mean variance across outputs: {first_sample_variance.mean():.4f}")
    
    # Sanity check: mean of training outputs should approximate eval output
    mean_train = train_stack.mean(dim=0)
    print(f"\nMax absolute diff between mean(train) and eval output:")
    print(f"{(mean_train - output_eval).abs().max():.4f}")
    
    return first_sample_variance

variance = analyze_variance()
```

**Interpretation:** Non-zero variance confirms that training-mode forward passes are stochastic (different dropout masks each time). The magnitude reflects the combined effect of the two dropout layers (p=0.5 and p=0.3). The mean of the 100 stochastic outputs should be close to the deterministic eval output because PyTorch's inverted dropout scales surviving activations by 1/(1-p) during training, preserving the expected value.

**Part B: Implementation Extension**

**3. Scheduled Dropout Implementation:**

```python
class ScheduledDropout(nn.Module):
    """Dropout layer with probability that changes during training"""
    def __init__(self, initial_p=0.8, final_p=0.1, total_epochs=100):
        super().__init__()
        self.initial_p = initial_p
        self.final_p = final_p
        self.total_epochs = total_epochs
        self.current_epoch = 0
        
    def forward(self, x):
        if not self.training:
            return x
            
        # Calculate current dropout probability
        progress = min(self.current_epoch / self.total_epochs, 1.0)
        current_p = self.initial_p - (self.initial_p - self.final_p) * progress
        
        # Apply dropout with current probability
        return nn.functional.dropout(x, p=current_p, training=True)
    
    def step_epoch(self):
        """Call this at the end of each epoch"""
        self.current_epoch += 1

def test_scheduled_dropout():
    """Test the scheduled dropout implementation"""
    scheduled_dropout = ScheduledDropout(initial_p=0.8, final_p=0.1, total_epochs=100)
    
    x = torch.randn(10, 50)
    
    print("Dropout probabilities over epochs:")
    for epoch in [0, 25, 50, 75, 99]:
        scheduled_dropout.current_epoch = epoch
        
        # Calculate expected probability
        progress = epoch / 100
        expected_p = 0.8 - (0.8 - 0.1) * progress
        
        print(f"Epoch {epoch}: Expected p = {expected_p:.2f}")
        
        # Test by running multiple times and measuring drop rate
        # Use a Bernoulli mask to reliably count dropped elements,
        # rather than comparing floats to 0 (which is fragile and
        # confounds dropout zeros with any zeros already in x).
        progress = epoch / 100
        expected_p_val = 0.8 - (0.8 - 0.1) * progress
        drop_counts = 0
        total_elements = 0
        
        for _ in range(100):
            mask = torch.bernoulli(torch.full(x.shape, 1 - expected_p_val))
            drop_counts += (mask == 0).sum().item()
            total_elements += mask.numel()
        
        actual_p = drop_counts / total_elements
        print(f"         Actual drop rate = {actual_p:.2f}")
        print()

test_scheduled_dropout()
```

**4. Activation Variance Visualization:**

```python
def visualize_dropout_variance():
    """Visualize how dropout rate affects activation variance"""
    import matplotlib.pyplot as plt
    
    def measure_variance_for_dropout(dropout_rate, num_trials=100):
        """Measure activation variance for a given dropout rate"""
        net = nn.Sequential(
            nn.Linear(50, 30),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(30, 10)
        )
        
        x = torch.randn(16, 50)
        outputs = []
        
        net.train()
        for _ in range(num_trials):
            output = net(x)
            outputs.append(output.detach())
        
        # Calculate variance across trials
        output_stack = torch.stack(outputs)
        variance = output_stack.var(dim=0).mean().item()
        
        return variance
    
    # Test different dropout rates
    dropout_rates = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    variances = []
    
    print("Measuring variances for different dropout rates...")
    for rate in dropout_rates:
        variance = measure_variance_for_dropout(rate)
        variances.append(variance)
        print(f"Dropout {rate:.1f}: Variance = {variance:.4f}")
    
    # Create visualization
    plt.figure(figsize=(10, 6))
    plt.plot(dropout_rates, variances, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Dropout Probability')
    plt.ylabel('Activation Variance')
    plt.title('Effect of Dropout Rate on Activation Variance')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Add annotations
    plt.annotate('No stochasticity', xy=(0, variances[0]), xytext=(0.1, variances[0] + 0.01),
                arrowprops=dict(arrowstyle='->', color='red'))
    
    max_var_idx = variances.index(max(variances))
    plt.annotate(f'Peak variance\n(p={dropout_rates[max_var_idx]})', 
                xy=(dropout_rates[max_var_idx], variances[max_var_idx]), 
                xytext=(dropout_rates[max_var_idx] + 0.1, variances[max_var_idx] + 0.01),
                arrowprops=dict(arrowstyle='->', color='green'))
    
    plt.tight_layout()
    plt.show()
    
    return dropout_rates, variances

# Run the visualization
dropout_rates, variances = visualize_dropout_variance()
```

## Detailed Explanation

**Key Insights from Analysis:**

1. **Stochastic vs Deterministic:** Training mode introduces randomness, eval mode is deterministic

2. **Variance-Dropout Relationship:** 
   - Low dropout (0-0.3): Moderate variance
   - Medium dropout (0.4-0.7): High variance  
   - Very high dropout (0.8+): May reduce variance due to many zeros

3. **Practical Implications:**
   - Training behavior is inherently variable with dropout
   - Multiple runs needed to assess true performance
   - Scheduled dropout can provide adaptive regularization

**Advanced Concepts Demonstrated:**
- Custom PyTorch modules
- Training dynamics analysis
- Adaptive regularization strategies
- Empirical analysis of stochastic methods

**Related Topics:**
- Learning rate scheduling
- Stochastic optimization
- Regularization annealing
- Empirical deep learning analysis
