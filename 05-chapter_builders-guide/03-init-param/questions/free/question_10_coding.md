# Question 10: Coding Exercise - Custom Initialization Implementation

## Question Details
- **Question Number**: 10
- **Difficulty Level**: Medium to Hard (Coding)
- **Question Type**: Programming Exercise
- **Learning Objective**: Implement and test custom initialization strategies using PyTorch
- **Estimated Time**: 15 minutes
- **Related Concepts**: PyTorch implementation, custom initialization, debugging, testing

## Question
Implement and test a custom initialization strategy in PyTorch. You are given a partially implemented neural network and initialization function with deliberate bugs and missing components.

### Given Code (with issues):
```python
import torch
import torch.nn as nn
import math

class SimpleNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNet, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, hidden_size//2)
        self.tanh = nn.Tanh()
        self.layer3 = nn.Linear(hidden_size//2, output_size)
    
    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        x = self.tanh(x)
        x = self.layer3(x)
        return x

def buggy_custom_init(model):
    for name, param in model.named_parameters():
        if 'weight' in name:
            # Bug 1: Using same initialization for all layers
            nn.init.normal_(param, mean=0, std=0.01)
        elif 'bias' in name:
            # Bug 2: All biases set to 1.0
            nn.init.constant_(param, 1.0)

# Test code
model = SimpleNet(784, 256, 10)
buggy_custom_init(model)

# Check initialization
print("Layer 1 weight stats:", model.layer1.weight.mean(), model.layer1.weight.std())
print("Layer 1 bias stats:", model.layer1.bias.mean(), model.layer1.bias.std())
```

### Your Tasks:

1. **Bug Identification** (4 points): Identify and explain at least 3 issues with the current initialization function.

2. **Implementation** (8 points): Write a corrected `smart_custom_init` function that:
   - Uses appropriate initialization for each layer type (considering activation functions)
   - Handles biases properly
   - Includes parameter validation

3. **Testing** (4 points): Write a test function that validates your initialization by checking:
   - Weight and bias statistics
   - Gradient flow (forward and backward pass)
   - Symmetry breaking

4. **Analysis** (4 points): Without running the code, predict how the two initialization methods will differ. Describe the expected differences in (a) weight standard deviations per layer, (b) bias values, (c) gradient norms after the first backward pass, and (d) training convergence speed. Justify each prediction using the theory behind the initialization methods.

## Answer

### 1. Bug Identification:

**Bug 1: Inappropriate initialization for different activation functions**
- Using normal(0, 0.01) for all layers ignores the fact that layer1 (before ReLU) should use He initialization, while layer2 (before Tanh) should use Xavier initialization
- Small std=0.01 may cause vanishing gradients, especially in deeper networks

**Bug 2: Incorrect bias initialization**
- Setting all biases to 1.0 is problematic - biases should typically be initialized to zero
- Non-zero bias initialization can interfere with learning and create unwanted initial offsets

**Bug 3: No consideration of layer dimensions**
- The initialization doesn't account for fan_in/fan_out which is crucial for maintaining proper variance

**Bug 4: No parameter validation**
- The function doesn't check if parameters are actually weights/biases of Linear layers

### 2. Implementation:

```python
def smart_custom_init(model):
    """
    Custom initialization function that applies appropriate initialization
    based on the layer type and subsequent activation function.
    """
    def _get_activation_after_layer(model, target_layer_name):
        """Helper to determine activation function after a layer"""
        layer_found = False
        for name, module in model.named_children():
            if layer_found:
                if isinstance(module, (nn.ReLU, nn.LeakyReLU)):
                    return 'relu'
                elif isinstance(module, nn.Tanh):
                    return 'tanh'
                elif isinstance(module, nn.Sigmoid):
                    return 'sigmoid'
                break
            if name in target_layer_name:
                layer_found = True
        return 'linear'  # default
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # Determine appropriate initialization based on subsequent activation
            activation = _get_activation_after_layer(model, name)
            
            if activation in ['relu', 'leaky_relu']:
                # He initialization for ReLU activations
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            elif activation in ['tanh', 'sigmoid']:
                # Xavier initialization for symmetric activations
                nn.init.xavier_normal_(module.weight)
            else:
                # Default Xavier for linear/output layers
                nn.init.xavier_normal_(module.weight)
            
            # Initialize biases to zero (standard practice)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    print(f"✓ Initialized {sum(1 for _, m in model.named_modules() if isinstance(m, nn.Linear))} Linear layers")

def validate_initialization(model, model_name="Model"):
    """
    Test function to validate initialization quality
    """
    print(f"\n=== {model_name} Validation ===")
    
    # 1. Check weight and bias statistics
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            weight_mean = module.weight.mean().item()
            weight_std = module.weight.std().item()
            bias_mean = module.bias.mean().item() if module.bias is not None else 0
            
            print(f"{name}: weight_mean={weight_mean:.4f}, weight_std={weight_std:.4f}, bias_mean={bias_mean:.4f}")
    
    # 2. Test gradient flow
    dummy_input = torch.randn(32, 784)  # batch_size=32
    dummy_target = torch.randint(0, 10, (32,))  # classification targets
    
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    
    # Forward pass
    output = model(dummy_input)
    loss = criterion(output, dummy_target)
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    
    # Check gradient norms
    gradient_norms = []
    for name, param in model.named_parameters():
        if param.grad is not None and 'weight' in name:
            grad_norm = param.grad.norm().item()
            gradient_norms.append(grad_norm)
            print(f"{name} gradient norm: {grad_norm:.6f}")
    
    # 3. Check symmetry breaking
    layer1_weights = model.layer1.weight.data
    unique_values = torch.unique(layer1_weights).numel()
    total_values = layer1_weights.numel()
    uniqueness_ratio = unique_values / total_values
    
    print(f"Symmetry breaking check: {unique_values}/{total_values} unique values ({uniqueness_ratio:.3f})")
    print(f"Average gradient norm: {sum(gradient_norms)/len(gradient_norms):.6f}")
    
    return {
        'gradient_norms': gradient_norms,
        'uniqueness_ratio': uniqueness_ratio,
        'loss': loss.item()
    }
```

### 3. Testing Implementation:

```python
# Test both initialization methods
print("Testing Initialization Methods")
print("=" * 50)

# Test buggy initialization
model_buggy = SimpleNet(784, 256, 10)
buggy_custom_init(model_buggy)
buggy_results = validate_initialization(model_buggy, "Buggy Init")

# Test smart initialization  
model_smart = SimpleNet(784, 256, 10)
smart_custom_init(model_smart)
smart_results = validate_initialization(model_smart, "Smart Init")

# Compare results
print("\n=== Comparison ===")
print(f"Buggy init - Avg gradient norm: {sum(buggy_results['gradient_norms'])/len(buggy_results['gradient_norms']):.6f}")
print(f"Smart init - Avg gradient norm: {sum(smart_results['gradient_norms'])/len(smart_results['gradient_norms']):.6f}")
print(f"Buggy init - Initial loss: {buggy_results['loss']:.4f}")
print(f"Smart init - Initial loss: {smart_results['loss']:.4f}")
```

### 4. Analysis (predicted differences — no runtime required):

**(a) Weight standard deviations per layer**:
- **Buggy init**: All three layers have identical weight std ≈ 0.01, regardless of layer size or subsequent activation.
- **Smart init**: Each layer has a different std. layer1 (before ReLU) uses He init: std ≈ sqrt(2/fan_in) ≈ sqrt(2/784) ≈ 0.050. layer2 (before Tanh) uses Xavier: std ≈ sqrt(2/(256+128)) ≈ 0.072. layer3 (output, linear) uses Xavier: std ≈ sqrt(2/(128+10)) ≈ 0.116.

**(b) Bias values**:
- **Buggy init**: All biases = 1.0, introducing a constant positive offset at every neuron before any learning occurs.
- **Smart init**: All biases = 0.0, the standard practice that avoids a built-in offset and keeps the network in a neutral initial state.

**(c) Gradient norms after the first backward pass**:
- **Buggy init**: Gradient norms are likely very small throughout the network because the tiny std=0.01 weights cause signals to diminish quickly through each layer (effective Var(output) << Var(input)). The non-zero biases do not compensate for this.
- **Smart init**: Gradient norms should be larger and more balanced across layers, because He and Xavier initialization are designed to preserve signal variance through the respective activation functions.

**(d) Training convergence speed**:
- **Buggy init**: Slower convergence — small gradients mean small weight updates; the bias=1.0 offset may also cause the model to produce poor initial predictions (shifted logits) that take extra steps to correct.
- **Smart init**: Faster and more stable early convergence, since the network starts in a regime where gradients have appropriate magnitude and there is no initial bias distortion.

**Key Learning Points**:
1. Activation functions should guide initialization choice.
2. Biases should typically start at zero.
3. Proper initialization significantly impacts training dynamics and gradient flow.
4. You can reason about expected behavior analytically from initialization theory without needing to run the code.

## Reference
PyTorch initialization documentation and D2L.ai custom initialization examples
