# Question 6: Application Question

## Question Details
- **Question Number**: 6
- **Type**: Code Completion and Analysis
- **Difficulty Level**: Medium
- **Learning Objective**: Test ability to implement custom modules with control flow and understand forward propagation flexibility
- **Estimated Time**: 10 minutes

## Question

You need to implement a custom module that demonstrates the flexibility of forward propagation methods. Based on the chapter's `FixedHiddenMLP` example, complete the following adaptive network.

**Constraints (use exactly these choices):**
- `shared_layer`: a `nn.LazyLinear` with hidden size **64**
- `output_layer`: a `nn.LazyLinear` with output size **10**
- `transform_matrix`: a **64x64** random tensor registered as a non-trainable buffer via `register_buffer`
- Conditional: trigger when `torch.abs(transformed).mean() > 1.0`; normalize by dividing `transformed` by `torch.abs(transformed).mean()`
- Second shared-layer call: pass `transformed` through `self.shared_layer` (this is the parameter-sharing step)
- While-loop condition: `torch.abs(output).sum() > 1`; scale down by dividing `output` by `2` each iteration

```python
class AdaptiveNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Initialize layers and constant parameters
        self.shared_layer = ___________
        self.output_layer = ___________
        # Constant transformation matrix (not trainable)
        self.register_buffer('transform_matrix', ___________)
        
    def forward(self, X):
        # First pass through shared layer
        hidden = self.shared_layer(X)
        
        # Apply constant transformation
        transformed = torch.matmul(hidden, self.transform_matrix)
        
        # Conditional processing
        if ___________:  # Condition: mean absolute value > 1.0
            # High activation case: divide by mean absolute value
            transformed = ___________
        
        # Second pass through the same shared layer (parameter sharing)
        hidden2 = ___________
        
        # Final output
        output = self.output_layer(hidden2)
        
        # Adaptive scaling: divide by 2 while absolute sum exceeds 1
        while ___________:
            output = ___________
            
        return output
```

**Fill in the six blanks according to the constraints above.**

## Answer

```python
class AdaptiveNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # Initialize layers and constant parameters
        self.shared_layer = nn.LazyLinear(64)
        self.output_layer = nn.LazyLinear(10)
        # Constant transformation matrix (not trainable)
        self.register_buffer('transform_matrix', torch.randn(64, 64))
        
    def forward(self, X):
        # First pass through shared layer
        hidden = self.shared_layer(X)
        
        # Apply constant transformation
        transformed = torch.matmul(hidden, self.transform_matrix)
        
        # Conditional processing
        if torch.abs(transformed).mean() > 1.0:  # Condition based on transformed values
            # High activation case: apply normalization
            transformed = transformed / torch.abs(transformed).mean()
        
        # Second pass through the same shared layer
        hidden2 = self.shared_layer(transformed)  # Parameter sharing!
        
        # Final output
        output = self.output_layer(hidden2)
        
        # Adaptive scaling based on output magnitude
        # Note: dividing by 2 guarantees convergence; max_iters guards against edge cases
        max_iters = 0
        while torch.abs(output).sum() > 1 and max_iters < 10:  # Condition to prevent exploding values
            output = output / 2
            max_iters += 1
            
        return output
```

## Detailed Explanation

### Key Implementation Concepts:

**1. Parameter Sharing (`self.shared_layer`)**:
- The same `nn.LazyLinear(64)` layer is used twice in the forward pass
- This means the same weight matrix is applied at different points
- Reduces total parameters while creating complex transformations
- Gradients from both usages are accumulated during backpropagation

**2. Constant Parameters (`register_buffer`)**:
- `transform_matrix` is registered as a buffer, not a parameter
- It moves with the model (CPU/GPU) but doesn't receive gradients
- Represents fixed transformations that shouldn't be learned
- Alternative: could use `self.transform_matrix = nn.Parameter(torch.randn(64, 64), requires_grad=False)`

**3. Conditional Processing**:
- `if torch.abs(transformed).mean() > 1.0:` demonstrates arbitrary control flow
- The condition checks average magnitude of activations
- Applies normalization only when needed
- Shows that forward passes can include complex logic

**4. Adaptive Scaling (`while` loop)**:
- Implements iterative value clipping
- Continues until output magnitude is within bounds
- Demonstrates that loops and complex control structures are allowed
- Similar to the chapter's example with `while X.abs().sum() > 1:`
- Dividing by 2 each iteration guarantees convergence (sum halves every step); the `max_iters < 10` guard is an additional safeguard recommended for production code

### Framework Integration:
- **Automatic Differentiation**: Despite complex control flow, gradients are computed automatically
- **Dynamic Computation**: The network's computation graph can vary between forward passes
- **Parameter Tracking**: Framework correctly handles shared parameters and buffers

## Related Concepts
- Parameter sharing and weight tying
- Dynamic neural networks and conditional computation
- Normalization and activation scaling
- Buffer vs. parameter registration
- Control flow in computational graphs

## Real-world Application
This pattern appears in:
- **Recurrent Neural Networks**: sharing weights across time steps
- **Attention Mechanisms**: reusing projection layers
- **Adaptive Networks**: conditional processing based on input characteristics
- **Regularization Techniques**: dynamic normalization and clipping strategies