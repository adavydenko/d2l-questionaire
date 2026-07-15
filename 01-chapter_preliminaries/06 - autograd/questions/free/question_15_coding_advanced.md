# Question 15: Coding Exercise - Advanced Implementation

**Difficulty Level:** Hard  
**Learning Objective:** Test advanced understanding of autograd mechanisms and ability to implement complex features  
**Question Type:** Advanced Programming Challenge  
**Estimated Time:** 90-120 minutes  

**Scope note:** Advanced synthesis question drawing on material beyond this chapter (gradient checkpointing, quantization-aware training, Gumbel-Softmax discrete relaxation, and second-order optimization via Hessian-vector products). Intended as bonus/project work rather than a timed exam item. Each part (A through D) can be assigned independently as a standalone mini-project.  

## Question:
You're working on a specialized deep learning framework that needs custom automatic differentiation features. Implement the following advanced autograd functionality:

**Part A:** Implement a gradient checkpointing mechanism to save memory during backpropagation:

```python
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

class MemoryEfficientModel(nn.Module):
    def __init__(self, num_layers=10, hidden_size=1024):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU()
            ) for _ in range(num_layers)
        ])
    
    def forward(self, x, use_checkpointing=False):
        # TODO: Implement forward pass with optional gradient checkpointing
        # When use_checkpointing=True, use PyTorch's checkpoint function
        # to trade compute for memory
        pass

    def memory_usage_comparison(self, x):
        # TODO: Compare memory usage between regular and checkpointed forward pass
        # Return dictionary with memory statistics
        pass
```

**Part B:** Implement a custom autograd function that handles a non-differentiable operation using straight-through estimation:

```python
class QuantizedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias=None, bits=8):
        # TODO: Implement forward pass with weight quantization
        # Quantize weights to specified bit-width
        # Store necessary information for backward pass
        pass
    
    @staticmethod
    def backward(ctx, grad_output):
        # TODO: Implement backward pass using straight-through estimator
        # Pretend quantization doesn't exist for gradient computation
        pass

# Usage wrapper
class QuantizedLinearLayer(nn.Module):
    def __init__(self, in_features, out_features, bits=8):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(out_features))
        self.bits = bits
    
    def forward(self, input):
        return QuantizedLinear.apply(input, self.weight, self.bias, self.bits)
```

**Part C:** Implement a differentiable discrete sampling operation using the Gumbel-Softmax trick:

```python
def gumbel_softmax_sampling(logits, temperature=1.0, hard=False, dim=-1):
    """
    TODO: Implement Gumbel-Softmax sampling
    
    Args:
        logits: [..., num_classes] unnormalized log probabilities
        temperature: temperature parameter (lower = more discrete)
        hard: if True, returned samples will be one-hot, but gradients 
              will flow through the soft samples
        dim: dimension along which softmax is applied
    
    Returns:
        Differentiable samples from the categorical distribution
    """
    pass

def test_gumbel_softmax():
    # TODO: Test the Gumbel-Softmax implementation
    # Show how temperature affects the discreteness
    # Demonstrate gradient flow through discrete sampling
    pass
```

**Part D:** Debug and optimize this inefficient gradient computation code:

```python
# This code is inefficient and has potential bugs
def inefficient_second_order_gradients(model, loss_fn, data, target):
    """Compute second-order gradients inefficiently"""
    params = list(model.parameters())
    
    # First-order gradients
    loss = loss_fn(model(data), target)
    first_grads = torch.autograd.grad(loss, params, create_graph=True)
    
    # Second-order gradients (very inefficient!)
    second_grads = []
    for i, grad in enumerate(first_grads):
        param_second_grads = []
        for j in range(grad.numel()):
            # This is extremely slow!
            second_grad = torch.autograd.grad(
                grad.flatten()[j], params, retain_graph=True
            )
            param_second_grads.append([sg.flatten() for sg in second_grad])
        second_grads.append(param_second_grads)
    
    return first_grads, second_grads

# TODO: Optimize this implementation and fix any bugs
# Provide a more efficient alternative
```

## Correct Answer:

**Part A - Gradient Checkpointing Implementation:**

```python
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import psutil
import os

class MemoryEfficientModel(nn.Module):
    def __init__(self, num_layers=10, hidden_size=1024):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU()
            ) for _ in range(num_layers)
        ])
    
    def forward(self, x, use_checkpointing=False):
        """Forward pass with optional gradient checkpointing"""
        if use_checkpointing:
            # Use checkpointing to save memory
            for layer in self.layers:
                # Checkpoint every layer - trades compute for memory
                x = checkpoint(layer, x)
        else:
            # Regular forward pass - stores all intermediate activations
            for layer in self.layers:
                x = layer(x)
        return x
    
    def memory_usage_comparison(self, x):
        """Compare memory usage between regular and checkpointed forward pass"""
        process = psutil.Process(os.getpid())
        
        # Measure regular forward pass
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Regular forward pass
        y_regular = self.forward(x, use_checkpointing=False)
        regular_loss = y_regular.sum()
        regular_memory = process.memory_info().rss / 1024 / 1024
        
        # Compute gradients for regular pass
        regular_loss.backward()
        regular_peak_memory = process.memory_info().rss / 1024 / 1024
        
        # Clear gradients and reset
        self.zero_grad()
        del y_regular, regular_loss
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        # Measure checkpointed forward pass
        checkpoint_initial = process.memory_info().rss / 1024 / 1024
        y_checkpoint = self.forward(x, use_checkpointing=True)
        checkpoint_loss = y_checkpoint.sum()
        checkpoint_memory = process.memory_info().rss / 1024 / 1024
        
        # Compute gradients for checkpointed pass
        checkpoint_loss.backward()
        checkpoint_peak_memory = process.memory_info().rss / 1024 / 1024
        
        return {
            'regular_forward_memory': regular_memory - initial_memory,
            'regular_peak_memory': regular_peak_memory - initial_memory,
            'checkpoint_forward_memory': checkpoint_memory - checkpoint_initial,
            'checkpoint_peak_memory': checkpoint_peak_memory - checkpoint_initial,
            'memory_saved': (regular_peak_memory - checkpoint_peak_memory),
            'memory_saved_percent': ((regular_peak_memory - checkpoint_peak_memory) / 
                                   regular_peak_memory) * 100
        }

# Test the implementation
def test_checkpointing():
    model = MemoryEfficientModel(num_layers=20, hidden_size=2048)
    x = torch.randn(32, 2048, requires_grad=True)  # Large batch
    
    memory_stats = model.memory_usage_comparison(x)
    
    print("Memory Usage Comparison:")
    print(f"Regular forward: {memory_stats['regular_forward_memory']:.2f} MB")
    print(f"Regular peak (with backward): {memory_stats['regular_peak_memory']:.2f} MB")
    print(f"Checkpoint forward: {memory_stats['checkpoint_forward_memory']:.2f} MB")
    print(f"Checkpoint peak (with backward): {memory_stats['checkpoint_peak_memory']:.2f} MB")
    print(f"Memory saved: {memory_stats['memory_saved']:.2f} MB ({memory_stats['memory_saved_percent']:.1f}%)")
    
    # Verify outputs are the same
    model.zero_grad()
    y1 = model(x, use_checkpointing=False)
    y1.sum().backward()
    regular_grads = [p.grad.clone() for p in model.parameters()]
    
    model.zero_grad()
    y2 = model(x, use_checkpointing=True)
    y2.sum().backward()
    checkpoint_grads = [p.grad.clone() for p in model.parameters()]
    
    # Check if outputs and gradients are identical
    print(f"\nOutputs identical: {torch.allclose(y1, y2)}")
    grads_identical = all(torch.allclose(g1, g2) for g1, g2 in zip(regular_grads, checkpoint_grads))
    print(f"Gradients identical: {grads_identical}")

test_checkpointing()
```

**Part B - Straight-Through Estimator Implementation:**

```python
class QuantizedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias=None, bits=8):
        """Forward pass with weight quantization"""
        # Save inputs for backward pass
        ctx.save_for_backward(input, weight, bias)
        
        # Quantize weights
        # Scale to use full range of quantization levels
        weight_min = weight.min()
        weight_max = weight.max()
        
        # Quantize to specified bit-width
        num_levels = 2 ** bits
        scale = (weight_max - weight_min) / (num_levels - 1)
        
        # Quantize and dequantize
        weight_quantized = torch.round((weight - weight_min) / scale) * scale + weight_min
        weight_quantized = torch.clamp(weight_quantized, weight_min, weight_max)
        
        # Standard linear operation with quantized weights
        output = torch.nn.functional.linear(input, weight_quantized, bias)
        return output
    
    @staticmethod
    def backward(ctx, grad_output):
        """Backward pass using straight-through estimator"""
        input, weight, bias = ctx.saved_tensors
        
        grad_input = grad_weight = grad_bias = None
        
        # Compute gradients as if quantization didn't happen (straight-through)
        if ctx.needs_input_grad[0]:  # input gradient
            # @ (torch.matmul) works for any batch shape: (..., out) @ (out, in) -> (..., in)
            grad_input = grad_output @ weight  # Use original weight!
        
        if ctx.needs_input_grad[1]:  # weight gradient
            # Flatten all batch dimensions, then compute (out, batch)^T @ (batch, in) -> (out, in)
            go = grad_output.reshape(-1, grad_output.shape[-1])  # (N, out_features)
            inp = input.reshape(-1, input.shape[-1])             # (N, in_features)
            grad_weight = go.t() @ inp
        
        if bias is not None and ctx.needs_input_grad[2]:  # bias gradient
            grad_bias = grad_output.sum(0)
        
        return grad_input, grad_weight, grad_bias, None  # None for bits

# Usage wrapper
class QuantizedLinearLayer(nn.Module):
    def __init__(self, in_features, out_features, bits=8):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(out_features))
        self.bits = bits
    
    def forward(self, input):
        return QuantizedLinear.apply(input, self.weight, self.bias, self.bits)

# Test the quantized layer
def test_quantized_layer():
    # Compare quantized vs regular layer
    regular_layer = nn.Linear(128, 64)
    quantized_layer = QuantizedLinearLayer(128, 64, bits=4)  # 4-bit quantization
    
    # Copy weights for fair comparison
    with torch.no_grad():
        quantized_layer.weight.copy_(regular_layer.weight)
        quantized_layer.bias.copy_(regular_layer.bias)
    
    x = torch.randn(32, 128, requires_grad=True)
    
    # Forward pass
    y_regular = regular_layer(x)
    y_quantized = quantized_layer(x)
    
    print(f"Output difference (quantization error): {(y_regular - y_quantized).abs().mean().item():.6f}")
    
    # Backward pass
    loss_regular = y_regular.sum()
    loss_quantized = y_quantized.sum()
    
    loss_regular.backward()
    regular_grad = regular_layer.weight.grad.clone()
    
    loss_quantized.backward()
    quantized_grad = quantized_layer.weight.grad.clone()
    
    # Gradients should be similar due to straight-through estimator
    grad_diff = (regular_grad - quantized_grad).abs().mean()
    print(f"Gradient difference (straight-through effect): {grad_diff.item():.6f}")
    
    # Show weight quantization effect
    print(f"Original weight range: [{regular_layer.weight.min().item():.3f}, {regular_layer.weight.max().item():.3f}]")
    print(f"Weight std before: {regular_layer.weight.std().item():.3f}")
    
test_quantized_layer()
```

**Part C - Gumbel-Softmax Implementation:**

```python
def gumbel_softmax_sampling(logits, temperature=1.0, hard=False, dim=-1):
    """
    Gumbel-Softmax sampling for differentiable discrete sampling
    
    Args:
        logits: [..., num_classes] unnormalized log probabilities
        temperature: temperature parameter (lower = more discrete)
        hard: if True, returned samples will be one-hot, but gradients 
              will flow through the soft samples
        dim: dimension along which softmax is applied
    
    Returns:
        Differentiable samples from the categorical distribution
    """
    # Sample Gumbel noise
    gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-20) + 1e-20)
    
    # Add Gumbel noise to logits and apply softmax with temperature
    gumbel_softmax = torch.softmax((logits + gumbel_noise) / temperature, dim=dim)
    
    if hard:
        # Create one-hot samples, but use soft samples for gradients
        # This is the "straight-through" version of Gumbel-Softmax
        
        # Get indices of max values
        _, max_indices = gumbel_softmax.max(dim=dim, keepdim=True)
        
        # Create one-hot vectors
        hard_samples = torch.zeros_like(gumbel_softmax)
        hard_samples.scatter_(dim, max_indices, 1.0)
        
        # Use straight-through estimator: hard samples in forward, soft in backward
        result = hard_samples + (gumbel_softmax - gumbel_softmax.detach())
        return result
    else:
        return gumbel_softmax

def test_gumbel_softmax():
    """Test the Gumbel-Softmax implementation"""
    # Test with different temperatures
    torch.manual_seed(42)
    logits = torch.randn(5, 10, requires_grad=True)  # 5 samples, 10 classes
    
    temperatures = [0.1, 0.5, 1.0, 2.0, 5.0]
    
    print("Temperature effect on Gumbel-Softmax:")
    for temp in temperatures:
        samples = gumbel_softmax_sampling(logits, temperature=temp, hard=False)
        # Measure "discreteness" - how close to one-hot
        max_probs = samples.max(dim=1)[0].mean()
        entropy = -(samples * torch.log(samples + 1e-8)).sum(dim=1).mean()
        
        print(f"Temp {temp:3.1f}: Max prob {max_probs:.3f}, Entropy {entropy:.3f}")
    
    print("\nHard vs Soft Gumbel-Softmax:")
    soft_samples = gumbel_softmax_sampling(logits, temperature=1.0, hard=False)
    hard_samples = gumbel_softmax_sampling(logits, temperature=1.0, hard=True)
    
    print(f"Soft samples (first row): {soft_samples[0]}")
    print(f"Hard samples (first row): {hard_samples[0]}")
    print(f"Hard samples are one-hot: {torch.allclose(hard_samples.sum(dim=1), torch.ones(5))}")
    
    # Test gradient flow
    print("\nGradient flow test:")
    logits_test = torch.randn(3, 4, requires_grad=True)
    
    # Soft Gumbel-Softmax
    soft_samples = gumbel_softmax_sampling(logits_test, temperature=1.0, hard=False)
    soft_loss = (soft_samples * torch.tensor([1., 2., 3., 4.])).sum()
    soft_loss.backward()
    soft_grad = logits_test.grad.clone()
    
    # Hard Gumbel-Softmax
    logits_test.grad.zero_()
    hard_samples = gumbel_softmax_sampling(logits_test, temperature=1.0, hard=True)
    hard_loss = (hard_samples * torch.tensor([1., 2., 3., 4.])).sum()
    hard_loss.backward()
    hard_grad = logits_test.grad.clone()
    
    print(f"Soft gradients exist: {not torch.allclose(soft_grad, torch.zeros_like(soft_grad))}")
    print(f"Hard gradients exist: {not torch.allclose(hard_grad, torch.zeros_like(hard_grad))}")
    print(f"Gradients are different: {not torch.allclose(soft_grad, hard_grad)}")

test_gumbel_softmax()
```

**Part D - Optimized Second-Order Gradients:**

```python
def inefficient_second_order_gradients(model, loss_fn, data, target):
    """Original inefficient implementation - DON'T USE!"""
    # This has O(n^2) complexity and is extremely slow
    pass  # Implementation shown in question

def efficient_hessian_vector_product(model, loss_fn, data, target, vector):
    """Efficient Hessian-vector product using double backward trick"""
    params = list(model.parameters())
    
    # First forward-backward pass
    loss = loss_fn(model(data), target)
    first_grads = torch.autograd.grad(
        loss, params, create_graph=True, retain_graph=True
    )
    
    # Compute Hessian-vector product: H * v
    grad_vector_product = sum(
        (grad * vec).sum() for grad, vec in zip(first_grads, vector)
    )
    
    # Second backward pass gives Hessian-vector product
    hvp = torch.autograd.grad(grad_vector_product, params, retain_graph=True)
    
    return hvp

def efficient_approximate_hessian(model, loss_fn, data, target, method='gauss_newton'):
    """Efficient approximation methods for second-order information"""
    params = list(model.parameters())
    
    if method == 'gauss_newton':
        # Gauss-Newton approximation: J^T J where J is Jacobian
        outputs = model(data)
        loss = loss_fn(outputs, target)
        
        # For classification, Gauss-Newton uses output Jacobian
        jacobian = []
        for i in range(outputs.size(0)):  # For each sample
            sample_grads = torch.autograd.grad(
                outputs[i].sum(), params, retain_graph=True
            )
            jacobian.append(torch.cat([g.flatten() for g in sample_grads]))
        
        J = torch.stack(jacobian)  # [batch_size, num_params]
        gauss_newton_hessian = J.t() @ J / outputs.size(0)
        
        return gauss_newton_hessian
    
    elif method == 'fisher':
        # Empirical Fisher Information Matrix diagonal approximation.
        # FIM = E_{x,y~p_model}[ (d log p(y|x) / d theta)^2 ]
        # We approximate this expectation by sampling one class label per
        # example from the model's predicted distribution and squaring the
        # resulting per-sample score (gradient of log-likelihood).
        outputs = model(data)
        log_probs = torch.log_softmax(outputs, dim=1)  # (N, C)
        probs = log_probs.exp().detach()               # (N, C), no grad needed here

        # Sample one class per example from the predicted distribution.
        sampled_classes = torch.multinomial(probs, num_samples=1).squeeze(1)  # (N,)

        # Accumulate squared per-sample gradients for each parameter.
        fisher_diagonal = [torch.zeros_like(p) for p in params]

        for i in range(outputs.size(0)):
            # Log-likelihood of sampled class for example i.
            log_likelihood_i = log_probs[i, sampled_classes[i]]

            # Per-sample gradient via autograd (does not touch param.grad).
            sample_grads = torch.autograd.grad(
                log_likelihood_i, params, retain_graph=True
            )
            for k, sg in enumerate(sample_grads):
                fisher_diagonal[k] += sg ** 2

        # Average over the batch.
        fisher_diagonal = [fd / outputs.size(0) for fd in fisher_diagonal]
        return fisher_diagonal
    
    else:
        raise ValueError(f"Unknown method: {method}")

def memory_efficient_hessian_eigenvalues(model, loss_fn, data, target, num_eigenvalues=10):
    """Compute top eigenvalues of Hessian using power iteration"""
    params = list(model.parameters())
    total_params = sum(p.numel() for p in params)
    
    # Random initialization for power iteration
    v = [torch.randn_like(p) for p in params]
    
    # Normalize
    norm = torch.sqrt(sum((vec ** 2).sum() for vec in v))
    v = [vec / norm for vec in v]
    
    eigenvalues = []
    eigenvectors = []
    
    for k in range(num_eigenvalues):
        # Power iteration to find dominant eigenvalue
        for _ in range(10):  # 10 iterations usually sufficient
            # Compute Hv using efficient HVP
            Hv = efficient_hessian_vector_product(model, loss_fn, data, target, v)
            
            # Orthogonalize against previous eigenvectors
            for prev_eigvec in eigenvectors:
                dot_product = sum((hv * prev).sum() for hv, prev in zip(Hv, prev_eigvec))
                Hv = [hv - dot_product * prev for hv, prev in zip(Hv, prev_eigvec)]
            
            # Normalize
            norm = torch.sqrt(sum((hv ** 2).sum() for hv in Hv))
            v = [hv / norm for hv in Hv]
        
        # Compute eigenvalue: v^T H v
        Hv = efficient_hessian_vector_product(model, loss_fn, data, target, v)
        eigenvalue = sum((vec * hv).sum() for vec, hv in zip(v, Hv))
        
        eigenvalues.append(eigenvalue.item())
        eigenvectors.append([vec.clone() for vec in v])
        
        print(f"Eigenvalue {k+1}: {eigenvalue.item():.6f}")
    
    return eigenvalues, eigenvectors

# Test the optimized implementations
def test_second_order_optimization():
    # Simple model for testing
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 5)
    )
    
    data = torch.randn(32, 10)
    target = torch.randint(0, 5, (32,))
    loss_fn = nn.CrossEntropyLoss()
    
    print("Testing efficient second-order methods:")
    
    # Test Hessian-vector product
    vector = [torch.randn_like(p) for p in model.parameters()]
    hvp = efficient_hessian_vector_product(model, loss_fn, data, target, vector)
    print(f"HVP computed successfully, shapes: {[h.shape for h in hvp]}")
    
    # Test Gauss-Newton approximation
    gn_hess = efficient_approximate_hessian(model, loss_fn, data, target, 'gauss_newton')
    print(f"Gauss-Newton Hessian shape: {gn_hess.shape}")
    print(f"Gauss-Newton condition number: {torch.linalg.cond(gn_hess).item():.2f}")
    
    # Test eigenvalue computation
    print("\nComputing top eigenvalues:")
    eigenvals, eigenvecs = memory_efficient_hessian_eigenvalues(
        model, loss_fn, data, target, num_eigenvalues=3
    )
    
    print(f"Top 3 eigenvalues: {eigenvals}")
    
test_second_order_optimization()
```

## Detailed Explanation:

**Key Advanced Concepts Demonstrated:**

1. **Gradient Checkpointing**: Trading compute for memory by recomputing intermediate values during backward pass

2. **Straight-Through Estimator**: Handling non-differentiable operations by "pretending" they're differentiable in the backward pass

3. **Gumbel-Softmax**: Making discrete sampling differentiable through continuous relaxation

4. **Efficient Second-Order Methods**: Computing Hessian information without O(n²) memory/compute requirements

**Performance Optimizations:**
- Hessian-vector products avoid computing full Hessian
- Gauss-Newton approximation reduces computational complexity
- Power iteration finds dominant eigenvalues efficiently
- Memory profiling helps quantify improvements

**Common Pitfalls and Solutions:**
- **Memory leaks**: Properly manage computational graphs with `retain_graph=True/False`
- **Numerical stability**: Add small epsilon values to avoid log(0) or division by zero
- **Gradient accumulation**: Reset gradients when needed
- **Custom autograd functions**: Properly implement forward/backward and handle edge cases

## Related Concepts/Topics:
- Memory optimization in deep learning
- Custom autograd function development
- Discrete optimization techniques
- Second-order optimization methods
- Computational graph manipulation
- Numerical linear algebra in ML

## Reference:
Builds on the chapter's advanced topics including detachment, dynamic control flow, and computational efficiency considerations in automatic differentiation systems.