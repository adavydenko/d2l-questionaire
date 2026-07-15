# Question 18: Implement Advanced Linear Algebra Module

## Question Details
- **Question Number**: 18
- **Difficulty Level**: Hard (Advanced Coding)
- **Question Type**: Implement Solution
- **Learning Objective**: Test ability to implement a complete linear algebra module with optimization considerations and numerical stability
- **Estimated Time**: 20 minutes
- **Related Concepts**: Custom PyTorch modules, numerical stability, optimization, regularization, advanced matrix operations

## Question

Implement a PyTorch module called `StableLinearLayer` that demonstrates advanced understanding of linear algebra concepts. Your implementation should address numerical stability issues while maintaining computational efficiency.

**Requirements:**

```python
class StableLinearLayer(nn.Module):
    def __init__(self, input_dim, output_dim, 
                 regularization='l2', reg_strength=0.01,
                 weight_init='xavier', use_spectral_norm=False):
        """
        Advanced linear layer with stability features.
        
        Args:
            input_dim: Input feature dimension
            output_dim: Output feature dimension  
            regularization: 'l1', 'l2', or 'none'
            reg_strength: Regularization strength lambda
            weight_init: 'xavier', 'he', or 'orthogonal'
            use_spectral_norm: Whether to apply spectral normalization
        """
        # Your implementation here
        pass
    
    def forward(self, x):
        """
        Forward pass with numerical stability checks.
        
        Args:
            x: Input tensor of shape [batch_size, input_dim]
        
        Returns:
            output: Transformed tensor of shape [batch_size, output_dim]
            stability_metrics: Dict with numerical stability information
        """
        # Your implementation here
        pass
    
    def compute_regularization_loss(self):
        """
        Compute regularization loss based on current weights.
        
        Returns:
            reg_loss: Scalar tensor with regularization penalty
        """
        # Your implementation here
        pass
    
    def get_condition_number(self):
        """
        Estimate the condition number of the weight matrix.
        
        Returns:
            condition_number: Estimated condition number
        """
        # Your implementation here
        pass
```

**Additional Requirements:**
1. **Implement all four methods** with proper error handling
2. **Include numerical stability monitoring** (condition number, gradient norms)
3. **Support different initialization schemes** (Xavier/Glorot, He, Orthogonal)
4. **Handle edge cases** (singular matrices, extreme values)
5. **Provide comprehensive test suite** demonstrating all functionality
6. **Document your design decisions** and trade-offs

## Model Solution

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
import math

class StableLinearLayer(nn.Module):
    def __init__(self, input_dim, output_dim, 
                 regularization='l2', reg_strength=0.01,
                 weight_init='xavier', use_spectral_norm=False,
                 eps=1e-8):
        """
        Advanced linear layer with stability features.
        
        Args:
            input_dim: Input feature dimension
            output_dim: Output feature dimension  
            regularization: 'l1', 'l2', or 'none'
            reg_strength: Regularization strength lambda
            weight_init: 'xavier', 'he', or 'orthogonal'
            use_spectral_norm: Whether to apply spectral normalization
            eps: Small constant for numerical stability
        """
        super(StableLinearLayer, self).__init__()
        
        # Store configuration
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.regularization = regularization.lower()
        self.reg_strength = reg_strength
        self.weight_init = weight_init.lower()
        self.eps = eps
        
        # Validate inputs
        assert self.regularization in ['l1', 'l2', 'none'], \
            f"Unsupported regularization: {regularization}"
        assert self.weight_init in ['xavier', 'he', 'orthogonal'], \
            f"Unsupported initialization: {weight_init}"
        assert reg_strength >= 0, "Regularization strength must be non-negative"
        
        # Initialize weight matrix
        self.weight = nn.Parameter(torch.empty(output_dim, input_dim))
        self.bias = nn.Parameter(torch.zeros(output_dim))
        
        # Apply initialization
        self._initialize_weights()
        
        self.use_spectral_norm = use_spectral_norm

        # Apply spectral normalization if requested.
        # spectral_norm() registers hooks on the module itself and replaces the
        # 'weight' attribute with a computed property; it must be applied to self
        # after self.weight has been defined as an nn.Parameter.
        if use_spectral_norm:
            spectral_norm(self, 'weight')
        
        # Statistics tracking
        self.register_buffer('forward_count', torch.tensor(0))
        
    def _initialize_weights(self):
        """Initialize weights according to specified scheme."""
        with torch.no_grad():
            if self.weight_init == 'xavier':
                # Xavier/Glorot initialization: Var(W) = 2/(n_in + n_out)
                std = math.sqrt(2.0 / (self.input_dim + self.output_dim))
                nn.init.normal_(self.weight, mean=0, std=std)
                
            elif self.weight_init == 'he':
                # He initialization: Var(W) = 2/n_in (for ReLU activations)
                std = math.sqrt(2.0 / self.input_dim)
                nn.init.normal_(self.weight, mean=0, std=std)
                
            elif self.weight_init == 'orthogonal':
                # Orthogonal initialization: preserves norms
                nn.init.orthogonal_(self.weight)
                
    def forward(self, x):
        """
        Forward pass with numerical stability checks.
        
        Args:
            x: Input tensor of shape [batch_size, input_dim]
        
        Returns:
            output: Transformed tensor of shape [batch_size, output_dim] 
            stability_metrics: Dict with numerical stability information
        """
        # Input validation
        if x.dim() != 2 or x.size(1) != self.input_dim:
            raise ValueError(f"Expected input shape [*, {self.input_dim}], got {x.shape}")
            
        # Check for extreme values
        if torch.isnan(x).any():
            raise ValueError("Input contains NaN values")
            
        if torch.isinf(x).any():
            raise ValueError("Input contains infinite values")
            
        # Perform linear transformation
        output = F.linear(x, self.weight, self.bias)
        
        # Compute stability metrics
        stability_metrics = self._compute_stability_metrics(x, output)
        
        # Update statistics
        self.forward_count += 1
        
        return output, stability_metrics
    
    def _compute_stability_metrics(self, input_tensor, output_tensor):
        """Compute numerical stability metrics."""
        with torch.no_grad():
            # Input/Output statistics
            input_norm = torch.norm(input_tensor, p=2, dim=1).mean()
            output_norm = torch.norm(output_tensor, p=2, dim=1).mean()
            
            # Weight matrix statistics
            weight_norm = torch.norm(self.weight, p='fro')
            weight_max = torch.max(torch.abs(self.weight))
            weight_min = torch.min(torch.abs(self.weight[self.weight != 0]))
            
            # Condition number (expensive, so compute periodically)
            if self.forward_count % 100 == 0:  # Every 100 forward passes
                condition_num = self.get_condition_number()
            else:
                condition_num = None
                
            return {
                'input_l2_norm': input_norm.item(),
                'output_l2_norm': output_norm.item(), 
                'weight_frobenius_norm': weight_norm.item(),
                'weight_max_abs': weight_max.item(),
                'weight_min_abs': weight_min.item() if weight_min.numel() > 0 else 0.0,
                'norm_amplification': (output_norm / (input_norm + self.eps)).item(),
                'condition_number': condition_num.item() if condition_num is not None else None
            }
    
    def compute_regularization_loss(self):
        """
        Compute regularization loss based on current weights.
        
        Returns:
            reg_loss: Scalar tensor with regularization penalty
        """
        if self.regularization == 'none' or self.reg_strength == 0:
            return torch.tensor(0.0, device=self.weight.device)
        
        elif self.regularization == 'l1':
            # L1 regularization: λ * ||W||_1
            return self.reg_strength * torch.norm(self.weight, p=1)
        
        elif self.regularization == 'l2':
            # L2 regularization: λ/2 * ||W||_F^2
            return (self.reg_strength / 2.0) * torch.norm(self.weight, p='fro') ** 2
    
    def get_condition_number(self):
        """
        Estimate the condition number of the weight matrix.
        
        Returns:
            condition_number: Estimated condition number (ratio of largest to smallest singular value)
        """
        with torch.no_grad():
            try:
                # Compute SVD: W = U * S * V^T
                U, S, V = torch.svd(self.weight)
                
                # Condition number = σ_max / σ_min
                sigma_max = S[0]  # Largest singular value
                sigma_min = S[-1]  # Smallest singular value
                
                # Handle near-singular matrices
                if sigma_min < self.eps:
                    return torch.tensor(float('inf'), device=self.weight.device)
                
                condition_num = sigma_max / sigma_min
                return condition_num
                
            except RuntimeError as e:
                # SVD failed (e.g., for very large matrices or numerical issues)
                print(f"Warning: SVD failed with error {e}. Returning approximate condition number.")
                
                # Fallback: compute eigenvalues of W W^T (symmetric PSD matrix)
                eigenvalues = torch.linalg.eigvalsh(torch.mm(self.weight, self.weight.t()))
                eigenvalues = eigenvalues[eigenvalues > self.eps]
                
                if len(eigenvalues) == 0:
                    return torch.tensor(float('inf'), device=self.weight.device)
                
                return torch.sqrt(torch.max(eigenvalues) / torch.min(eigenvalues))
    
    def reset_statistics(self):
        """Reset tracking statistics."""
        self.forward_count.fill_(0)
    
    def extra_repr(self):
        """String representation for debugging."""
        return (f'input_dim={self.input_dim}, output_dim={self.output_dim}, '
                f'regularization={self.regularization}, reg_strength={self.reg_strength}, '
                f'weight_init={self.weight_init}, use_spectral_norm={self.use_spectral_norm}')


# Comprehensive Test Suite
def test_stable_linear_layer():
    """Comprehensive test suite for StableLinearLayer."""
    print("=== Testing StableLinearLayer ===")
    
    # Test 1: Basic functionality
    print("\n1. Testing basic functionality...")
    layer = StableLinearLayer(input_dim=10, output_dim=5)
    x = torch.randn(3, 10)  # Batch of 3 samples
    
    output, metrics = layer(x)
    assert output.shape == (3, 5), f"Expected shape (3, 5), got {output.shape}"
    print(f"✓ Output shape correct: {output.shape}")
    print(f"  Stability metrics: {metrics}")
    
    # Test 2: Different initializations
    print("\n2. Testing different initializations...")
    init_schemes = ['xavier', 'he', 'orthogonal']
    
    for init_scheme in init_schemes:
        layer = StableLinearLayer(input_dim=5, output_dim=5, weight_init=init_scheme)
        condition_num = layer.get_condition_number()
        print(f"  {init_scheme}: condition number = {condition_num:.4f}")
    
    # Test 3: Regularization
    print("\n3. Testing regularization...")
    layer_l1 = StableLinearLayer(input_dim=5, output_dim=3, regularization='l1', reg_strength=0.1)
    layer_l2 = StableLinearLayer(input_dim=5, output_dim=3, regularization='l2', reg_strength=0.1)
    
    reg_l1 = layer_l1.compute_regularization_loss()
    reg_l2 = layer_l2.compute_regularization_loss()
    
    print(f"  L1 regularization loss: {reg_l1.item():.6f}")
    print(f"  L2 regularization loss: {reg_l2.item():.6f}")
    
    # Test 4: Numerical stability with extreme inputs
    print("\n4. Testing numerical stability...")
    layer = StableLinearLayer(input_dim=5, output_dim=3, weight_init='orthogonal')
    
    # Normal input
    x_normal = torch.randn(2, 5)
    output_normal, metrics_normal = layer(x_normal)
    
    # Large input
    x_large = torch.randn(2, 5) * 100
    output_large, metrics_large = layer(x_large)
    
    print(f"  Normal input - norm amplification: {metrics_normal['norm_amplification']:.4f}")
    print(f"  Large input - norm amplification: {metrics_large['norm_amplification']:.4f}")
    
    # Test 5: Error handling
    print("\n5. Testing error handling...")
    layer = StableLinearLayer(input_dim=5, output_dim=3)
    
    try:
        wrong_input = torch.randn(2, 3)  # Wrong input dimension
        layer(wrong_input)
        print("  ERROR: Should have failed with wrong input dimension")
    except ValueError as e:
        print(f"  ✓ Correctly caught error: {e}")
    
    try:
        nan_input = torch.full((2, 5), float('nan'))
        layer(nan_input)
        print("  ERROR: Should have failed with NaN input")
    except ValueError as e:
        print(f"  ✓ Correctly caught NaN error: {e}")
    
    # Test 6: Performance comparison
    print("\n6. Performance comparison with standard Linear layer...")
    import time
    
    stable_layer = StableLinearLayer(input_dim=1000, output_dim=500)
    standard_layer = nn.Linear(1000, 500)
    
    x_large = torch.randn(100, 1000)
    
    # Time stable layer
    start_time = time.time()
    for _ in range(10):
        output, metrics = stable_layer(x_large)
    stable_time = time.time() - start_time
    
    # Time standard layer
    start_time = time.time()
    for _ in range(10):
        output = standard_layer(x_large)
    standard_time = time.time() - start_time
    
    print(f"  Stable layer: {stable_time:.4f}s")
    print(f"  Standard layer: {standard_time:.4f}s")
    print(f"  Overhead: {((stable_time - standard_time) / standard_time * 100):.1f}%")
    
    print("\n=== All tests completed! ===")

if __name__ == "__main__":
    test_stable_linear_layer()
```

## Design Decisions and Trade-offs

**1. Initialization Strategies:**
- **Xavier/Glorot**: Good for symmetric activations (tanh, sigmoid)
- **He**: Optimal for ReLU-like activations 
- **Orthogonal**: Best for gradient flow preservation
- **Trade-off**: Orthogonal is most stable but may limit expressiveness

**2. Numerical Stability Monitoring:**
- **Condition number**: Expensive to compute, so done periodically
- **Norm amplification**: Cheap metric for gradient explosion detection
- **Trade-off**: Monitoring adds overhead but prevents training failures

**3. Regularization Implementation:**
- **L1**: Promotes sparsity, good for feature selection
- **L2**: Smooth weight decay, good for generalization
- **Trade-off**: L1 can cause discontinuous gradients, L2 is smoother

**4. Error Handling:**
- **Input validation**: Prevents silent failures
- **NaN/Inf detection**: Catches numerical issues early
- **Trade-off**: Validation adds computational cost but improves robustness

## Key Learning Outcomes

**Technical Skills Demonstrated:**
1. **Advanced PyTorch module design** with proper inheritance
2. **Numerical stability analysis** using linear algebra concepts
3. **Multiple initialization schemes** and their mathematical foundations
4. **Regularization implementation** with different norm types
5. **Error handling** and edge case management
6. **Performance monitoring** and optimization trade-offs

**Linear Algebra Integration:**
- SVD for condition number computation
- Different matrix norms for regularization
- Understanding of matrix conditioning and stability
- Practical application of initialization theory

## Reference to Material
This question synthesizes the entire D2L.ai linear algebra chapter into a practical implementation, requiring students to apply theoretical concepts (norms, matrix conditioning, initialization) to create a robust, production-ready neural network component with advanced stability features.