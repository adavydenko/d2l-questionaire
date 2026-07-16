# Question 10: Coding Exercise (Mixed Difficulty)

## Question Type: Programming Problem with Code Analysis
## Difficulty Level: Medium to Hard
## Learning Objective: Implement and debug MLP components, understand practical coding challenges
## Estimated Time: 20-25 minutes

## Question:
You are given a partially implemented MLP class that needs to be completed and debugged. The code contains several issues that prevent it from working correctly.

**Part A: Code Completion** (10-12 minutes)
Complete the missing parts of the implementation:

```python
import torch
from torch import nn
import torch.nn.functional as F

class CustomMLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, num_classes, dropout_rate=0.2):
        super().__init__()
        self.input_size = input_size
        
        # TODO: Create a list of layer sizes starting from input_size
        layer_sizes = [input_size] + hidden_sizes + [num_classes]
        
        # TODO: Create weight matrices and bias vectors for each layer
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        
        for i in range(len(layer_sizes) - 1):
            # TODO: Initialize weight matrix with Xavier/Glorot initialization
            weight = # YOUR CODE HERE
            bias = # YOUR CODE HERE
            self.weights.append(weight)
            self.biases.append(bias)
        
        # TODO: Add dropout layer
        self.dropout = # YOUR CODE HERE
    
    def forward(self, x):
        # TODO: Reshape input if needed (for image data)
        x = # YOUR CODE HERE
        
        # TODO: Forward pass through all layers except the last
        for i in range(len(self.weights) - 1):
            x = # YOUR CODE HERE (linear transformation)
            x = # YOUR CODE HERE (activation)
            x = # YOUR CODE HERE (dropout)
        
        # TODO: Final layer (no activation, no dropout)
        x = # YOUR CODE HERE
        return x
    
    def count_parameters(self):
        """Count total number of trainable parameters"""
        # TODO: Implement parameter counting
        return # YOUR CODE HERE
```

**Part B: Debugging and Testing** (8-10 minutes)
After completing the implementation, write test code that:
1. Creates an MLP for Fashion-MNIST (784 → 512 → 256 → 10)
2. Tests forward pass with a batch of dummy data
3. Verifies parameter count matches expected value
4. Tests that gradients can be computed

**Part C: Analysis** (2-3 minutes)
Explain why dropout is applied during training but not during the final layer, and how this relates to the training loop concepts from the chapter.

## Correct Answer:

### Part A: Complete Implementation

```python
import torch
from torch import nn
import torch.nn.functional as F

class CustomMLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, num_classes, dropout_rate=0.2):
        super().__init__()
        self.input_size = input_size
        
        # Create a list of layer sizes starting from input_size
        layer_sizes = [input_size] + hidden_sizes + [num_classes]
        
        # Create weight matrices and bias vectors for each layer
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        
        for i in range(len(layer_sizes) - 1):
            # Initialize weight matrix with Xavier/Glorot initialization
            weight = nn.Parameter(torch.empty(layer_sizes[i], layer_sizes[i+1]))
            nn.init.xavier_uniform_(weight)  # Xavier initialization
            bias = nn.Parameter(torch.zeros(layer_sizes[i+1]))
            self.weights.append(weight)
            self.biases.append(bias)
        
        # Add dropout layer
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x):
        # Reshape input if needed (for image data)
        x = x.view(-1, self.input_size)
        
        # Forward pass through all layers except the last
        for i in range(len(self.weights) - 1):
            x = torch.matmul(x, self.weights[i]) + self.biases[i]  # Linear transformation
            x = F.relu(x)  # ReLU activation
            x = self.dropout(x)  # Dropout (only applied during training)
        
        # Final layer (no activation, no dropout)
        x = torch.matmul(x, self.weights[-1]) + self.biases[-1]
        return x
    
    def count_parameters(self):
        """Count total number of trainable parameters"""
        total_params = 0
        for weight in self.weights:
            total_params += weight.numel()
        for bias in self.biases:
            total_params += bias.numel()
        return total_params
        # Alternative: return sum(p.numel() for p in self.parameters() if p.requires_grad)
```

### Part B: Testing Code

```python
# Test the implementation
def test_custom_mlp():
    # Set seed for reproducibility
    torch.manual_seed(42)
    
    # Create MLP for Fashion-MNIST: 784 → 512 → 256 → 10
    model = CustomMLP(input_size=784, hidden_sizes=[512, 256], num_classes=10)
    
    print(f"Model created successfully")
    print(f"Total parameters: {model.count_parameters()}")
    
    # Test forward pass with dummy data
    batch_size = 32
    dummy_input = torch.randn(batch_size, 28, 28)  # Simulating Fashion-MNIST images
    
    # Set model to training mode
    model.train()
    output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    
    # Verify output shape
    assert output.shape == (batch_size, 10), f"Expected shape (32, 10), got {output.shape}"
    
    # Test gradient computation
    dummy_target = torch.randint(0, 10, (batch_size,))
    loss = F.cross_entropy(output, dummy_target)
    loss.backward()
    
    print(f"Loss: {loss.item():.4f}")
    print("Gradients computed successfully")
    
    # Verify gradients exist
    for i, weight in enumerate(model.weights):
        assert weight.grad is not None, f"No gradient for weight {i}"
        print(f"Weight {i} gradient norm: {weight.grad.norm().item():.4f}")
    
    # Test evaluation mode (dropout should be disabled)
    model.eval()
    with torch.no_grad():
        eval_output = model(dummy_input)
        print(f"Evaluation mode output shape: {eval_output.shape}")
    
    # Verify parameter count
    expected_params = (
        784 * 512 + 512 +      # First layer: W1 + b1
        512 * 256 + 256 +      # Second layer: W2 + b2  
        256 * 10 + 10          # Output layer: W3 + b3
    )
    actual_params = model.count_parameters()
    assert actual_params == expected_params, f"Expected {expected_params} parameters, got {actual_params}"
    print(f"Parameter count verified: {actual_params}")
    
    print("All tests passed!")

# Run the test
test_custom_mlp()
```

**Expected Output:**
```
Model created successfully
Total parameters: 535818
Input shape: torch.Size([32, 28, 28])
Output shape: torch.Size([32, 10])
Loss: 3.3260
Gradients computed successfully
Weight 0 gradient norm: 5.4658
Weight 1 gradient norm: 5.3765
Weight 2 gradient norm: 4.3581
Evaluation mode output shape: torch.Size([32, 10])
Parameter count verified: 535818
All tests passed!
```

### Part C: Analysis - Dropout and Training

**Why Dropout is Applied During Training but Not Final Layer:**

1. **Regularization Purpose:**
   - Dropout prevents overfitting by randomly setting activations to zero
   - Forces the network to not rely on specific neurons
   - Creates an ensemble effect during training

2. **Why Not in Final Layer:**
   - Final layer outputs are class logits/probabilities
   - Randomly zeroing outputs would corrupt the prediction
   - Output layer should give confident, stable predictions
   - Loss computation expects full output vector

3. **Training vs. Evaluation Mode:**
   - **Training mode:** `model.train()` enables dropout
   - **Evaluation mode:** `model.eval()` disables dropout
   - This relates to the chapter's training loop concept where the same loop works for different models

**Connection to Chapter Concepts:**
- **Same training loop:** Whether using dropout or not, the training loop (`trainer.fit(model, data)`) remains identical
- **Framework abstraction:** PyTorch automatically handles train/eval mode switching
- **Modularity:** Dropout is a separate component that can be easily added/removed

**Mathematical Insight:**
During training, dropout scales remaining activations by 1/(1-p) to maintain expected values, ensuring consistent behavior between training and evaluation modes.

## Related Concepts:
- Parameter initialization strategies
- Regularization techniques
- PyTorch module system
- Gradient computation and backpropagation
- Model evaluation vs. training modes

## Reference to Material:
Builds on the chapter's MLP implementation patterns, parameter management, and the concept that training loops remain consistent across different model complexities.