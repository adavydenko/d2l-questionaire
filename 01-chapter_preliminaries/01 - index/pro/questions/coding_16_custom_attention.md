# Question 16: Custom Tensor Operation Implementation (Coding)

## Question Metadata
- **Question Number**: 16
- **Question Type**: Implementation Design with Gradient Support
- **Difficulty Level**: Medium to Hard (Coding)
- **Learning Objective**: Test ability to implement custom operations integrating linear algebra, calculus, and automatic differentiation concepts
- **Bloom's Taxonomy Level**: Create/Apply
- **Related Topics**: Linear Algebra (2.3), Calculus (2.4), Automatic Differentiation (2.5), Data Manipulation (2.1)
- **Estimated Time to Answer**: 25-30 minutes

## Question

### Challenge: Weighted Attention Mechanism Implementation

You need to implement a custom "Weighted Attention" operation that will be used in a neural network. This operation combines multiple preliminary concepts and must be compatible with automatic differentiation for training.

### Operation Specification:

The Weighted Attention operation takes three inputs:
- **Query (Q)**: Shape (batch_size, seq_len, d_model)
- **Key (K)**: Shape (batch_size, seq_len, d_model)  
- **Value (V)**: Shape (batch_size, seq_len, d_model)
- **Weights (W)**: Shape (seq_len, seq_len) - learnable position-dependent weights

And computes:
1. **Attention scores**: `scores = (Q @ K^T) / sqrt(d_model)`
2. **Weighted scores**: `weighted_scores = scores * W` (element-wise)
3. **Attention weights**: `attention = softmax(weighted_scores, dim=-1)`
4. **Output**: `output = attention @ V`

### Part A: Core Implementation (40%)

**Requirements:**
1. Implement the operation as a PyTorch `nn.Module`
2. Support **automatic differentiation** (gradients should flow properly)
3. Handle **numerical stability** (avoid overflow/underflow)
4. Support **batched operations** efficiently
5. Include **proper error checking** for input shapes

**Template to Complete:**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class WeightedAttention(nn.Module):
    def __init__(self, seq_len, d_model):
        super(WeightedAttention, self).__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.scale = math.sqrt(d_model)
        
        # TODO: Initialize learnable weights W
        # Hint: Consider initialization strategy
        
    def forward(self, query, key, value):
        # TODO: Implement the forward pass
        # 1. Input validation
        # 2. Compute attention scores
        # 3. Apply position weights
        # 4. Compute attention weights (with numerical stability)
        # 5. Apply attention to values
        
        pass
    
    def extra_repr(self):
        # TODO: Provide string representation for debugging
        pass
```

### Part B: Advanced Features (35%)

**Extend your implementation with:**

1. **Memory-efficient computation**: Implement a version that reduces memory usage for large sequences

2. **Attention visualization**: Add a method to extract attention weights for visualization

3. **Masking support**: Support for padding masks and causal (future) masking

4. **Gradient analysis**: Implement a method to analyze gradient flow through the attention mechanism

### Part C: Testing and Validation (25%)

**Create comprehensive tests:**

1. **Correctness test**: Verify output shapes and basic functionality
2. **Gradient test**: Ensure gradients flow correctly through all parameters
3. **Numerical stability test**: Test behavior with extreme input values
4. **Performance comparison**: Compare with a baseline implementation
5. **Edge case handling**: Test with various input configurations

## Expected Solution

### Part A: Core Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class WeightedAttention(nn.Module):
    def __init__(self, seq_len, d_model, init_method='xavier'):
        super(WeightedAttention, self).__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.scale = 1.0 / math.sqrt(d_model)  # Scaling factor for stability
        
        # Initialize learnable position weights
        self.position_weights = nn.Parameter(
            torch.empty(seq_len, seq_len)
        )
        self._init_weights(init_method)
        
    def _init_weights(self, method='xavier'):
        """Initialize position weights with specified method"""
        if method == 'xavier':
            nn.init.xavier_uniform_(self.position_weights)
        elif method == 'zeros':
            nn.init.zeros_(self.position_weights)
        elif method == 'ones':
            nn.init.ones_(self.position_weights)
        else:
            nn.init.normal_(self.position_weights, mean=0.0, std=0.1)
    
    def forward(self, query, key, value, mask=None):
        # Input validation
        batch_size, seq_len, d_model = query.shape
        
        if key.shape != query.shape:
            raise ValueError(f"Key shape {key.shape} doesn't match query shape {query.shape}")
        if value.shape != query.shape:
            raise ValueError(f"Value shape {value.shape} doesn't match query shape {query.shape}")
        if seq_len != self.seq_len:
            raise ValueError(f"Sequence length {seq_len} doesn't match expected {self.seq_len}")
        if d_model != self.d_model:
            raise ValueError(f"Model dimension {d_model} doesn't match expected {self.d_model}")
        
        # 1. Compute attention scores: Q @ K^T / sqrt(d_model)
        # Use torch.matmul for batch matrix multiplication
        scores = torch.matmul(query, key.transpose(-2, -1))  # (batch, seq_len, seq_len)
        scores = scores * self.scale  # Apply scaling
        
        # 2. Apply position weights (element-wise multiplication)
        # Broadcast position_weights across batch dimension
        weighted_scores = scores * self.position_weights.unsqueeze(0)  # (batch, seq_len, seq_len)
        
        # 3. Apply mask if provided (set masked positions to large negative value)
        if mask is not None:
            # mask should be (batch, seq_len, seq_len) or broadcastable
            weighted_scores = weighted_scores.masked_fill(mask == 0, -1e9)
        
        # 4. Compute attention weights with numerical stability
        # Subtract max for numerical stability before softmax
        max_scores = torch.max(weighted_scores, dim=-1, keepdim=True)[0]
        stable_scores = weighted_scores - max_scores
        attention_weights = F.softmax(stable_scores, dim=-1)
        
        # 5. Apply attention to values
        output = torch.matmul(attention_weights, value)  # (batch, seq_len, d_model)
        
        return output, attention_weights
    
    def extra_repr(self):
        return f'seq_len={self.seq_len}, d_model={self.d_model}, scale={self.scale:.4f}'
```

### Part B: Advanced Features

```python
class AdvancedWeightedAttention(WeightedAttention):
    def __init__(self, seq_len, d_model, init_method='xavier', dropout=0.1):
        super().__init__(seq_len, d_model, init_method)
        self.dropout = nn.Dropout(dropout)
        
    def forward_memory_efficient(self, query, key, value, mask=None, chunk_size=64):
        """Memory-efficient forward pass for long sequences"""
        batch_size, seq_len, d_model = query.shape
        
        if seq_len <= chunk_size:
            return self.forward(query, key, value, mask)
        
        # Process in chunks to reduce memory usage
        outputs = []
        attention_weights_list = []
        
        for i in range(0, seq_len, chunk_size):
            end_i = min(i + chunk_size, seq_len)
            
            # Extract chunks
            q_chunk = query[:, i:end_i, :]
            k_chunk = key  # Keep full key for attention computation
            v_chunk = value
            
            # Compute attention for this chunk
            scores = torch.matmul(q_chunk, k_chunk.transpose(-2, -1)) * self.scale
            
            # Apply position weights for this chunk
            pos_weights_chunk = self.position_weights[i:end_i, :]
            weighted_scores = scores * pos_weights_chunk.unsqueeze(0)
            
            if mask is not None:
                mask_chunk = mask[:, i:end_i, :]
                weighted_scores = weighted_scores.masked_fill(mask_chunk == 0, -1e9)
            
            # Compute attention weights
            max_scores = torch.max(weighted_scores, dim=-1, keepdim=True)[0]
            stable_scores = weighted_scores - max_scores
            attention_weights = F.softmax(stable_scores, dim=-1)
            attention_weights = self.dropout(attention_weights)
            
            # Apply to values
            chunk_output = torch.matmul(attention_weights, v_chunk)
            
            outputs.append(chunk_output)
            attention_weights_list.append(attention_weights)
        
        # Concatenate chunks
        final_output = torch.cat(outputs, dim=1)
        final_attention = torch.cat(attention_weights_list, dim=1)
        
        return final_output, final_attention
    
    def get_attention_weights(self, query, key, value, mask=None):
        """Extract attention weights for visualization"""
        with torch.no_grad():
            _, attention_weights = self.forward(query, key, value, mask)
            return attention_weights.cpu().numpy()
    
    def create_causal_mask(self, seq_len, device=None):
        """Create causal (lower triangular) mask"""
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.unsqueeze(0)  # Add batch dimension
    
    def create_padding_mask(self, seq_lengths, max_len=None, device=None):
        """Create padding mask from sequence lengths"""
        batch_size = len(seq_lengths)
        max_len = max_len or max(seq_lengths)
        
        # Create mask matrix
        mask = torch.zeros(batch_size, max_len, max_len, device=device)
        
        for i, length in enumerate(seq_lengths):
            mask[i, :length, :length] = 1
        
        return mask
    
    def analyze_gradients(self, query, key, value, target_output):
        """Analyze gradient flow through attention mechanism"""
        # Enable gradient computation
        query.requires_grad_(True)
        key.requires_grad_(True) 
        value.requires_grad_(True)
        
        output, attention_weights = self.forward(query, key, value)
        
        # Dummy loss for gradient computation
        loss = F.mse_loss(output, target_output)
        loss.backward()
        
        gradient_info = {
            'query_grad_norm': torch.norm(query.grad).item(),
            'key_grad_norm': torch.norm(key.grad).item(),
            'value_grad_norm': torch.norm(value.grad).item(),
            'position_weights_grad_norm': torch.norm(self.position_weights.grad).item(),
            'max_attention_weight': torch.max(attention_weights).item(),
            'min_attention_weight': torch.min(attention_weights).item(),
            'attention_entropy': self._compute_attention_entropy(attention_weights)
        }
        
        return gradient_info
    
    def _compute_attention_entropy(self, attention_weights):
        """Compute entropy of attention distribution"""
        # Add small epsilon to avoid log(0)
        eps = 1e-8
        entropy = -torch.sum(attention_weights * torch.log(attention_weights + eps), dim=-1)
        return torch.mean(entropy).item()
```

### Part C: Testing and Validation

```python
import unittest
import numpy as np

class TestWeightedAttention(unittest.TestCase):
    def setUp(self):
        self.batch_size = 4
        self.seq_len = 8
        self.d_model = 16
        self.attention = WeightedAttention(self.seq_len, self.d_model)
        
        # Create test tensors
        self.query = torch.randn(self.batch_size, self.seq_len, self.d_model)
        self.key = torch.randn(self.batch_size, self.seq_len, self.d_model)
        self.value = torch.randn(self.batch_size, self.seq_len, self.d_model)
    
    def test_output_shape(self):
        """Test 1: Correctness - Verify output shapes"""
        output, attention_weights = self.attention(self.query, self.key, self.value)
        
        expected_output_shape = (self.batch_size, self.seq_len, self.d_model)
        expected_attention_shape = (self.batch_size, self.seq_len, self.seq_len)
        
        self.assertEqual(output.shape, expected_output_shape)
        self.assertEqual(attention_weights.shape, expected_attention_shape)
    
    def test_attention_weights_sum_to_one(self):
        """Test attention weights sum to 1 along last dimension"""
        _, attention_weights = self.attention(self.query, self.key, self.value)
        
        # Sum along last dimension should be ~1
        attention_sums = torch.sum(attention_weights, dim=-1)
        expected = torch.ones_like(attention_sums)
        
        self.assertTrue(torch.allclose(attention_sums, expected, atol=1e-6))
    
    def test_gradient_flow(self):
        """Test 2: Gradient Test - Ensure gradients flow correctly"""
        # Enable gradients
        query = self.query.clone().requires_grad_(True)
        key = self.key.clone().requires_grad_(True)
        value = self.value.clone().requires_grad_(True)
        
        output, _ = self.attention(query, key, value)
        
        # Create dummy target and compute loss
        target = torch.randn_like(output)
        loss = F.mse_loss(output, target)
        loss.backward()
        
        # Check that gradients exist and are non-zero
        self.assertIsNotNone(query.grad)
        self.assertIsNotNone(key.grad)
        self.assertIsNotNone(value.grad)
        self.assertIsNotNone(self.attention.position_weights.grad)
        
        # Check gradients are not all zero
        self.assertTrue(torch.sum(torch.abs(query.grad)) > 1e-8)
        self.assertTrue(torch.sum(torch.abs(key.grad)) > 1e-8)
        self.assertTrue(torch.sum(torch.abs(value.grad)) > 1e-8)
        self.assertTrue(torch.sum(torch.abs(self.attention.position_weights.grad)) > 1e-8)
    
    def test_numerical_stability_extreme_values(self):
        """Test 3: Numerical Stability - Test with extreme input values"""
        # Test with very large values
        large_query = torch.ones_like(self.query) * 100
        large_key = torch.ones_like(self.key) * 100
        large_value = torch.ones_like(self.value) * 100
        
        try:
            output, attention_weights = self.attention(large_query, large_key, large_value)
            
            # Check for NaN or Inf
            self.assertFalse(torch.isnan(output).any())
            self.assertFalse(torch.isinf(output).any())
            self.assertFalse(torch.isnan(attention_weights).any())
            self.assertFalse(torch.isinf(attention_weights).any())
            
        except Exception as e:
            self.fail(f"Numerical stability test failed with extreme values: {e}")
        
        # Test with very small values
        small_query = torch.ones_like(self.query) * 1e-6
        small_key = torch.ones_like(self.key) * 1e-6
        small_value = torch.ones_like(self.value) * 1e-6
        
        try:
            output, attention_weights = self.attention(small_query, small_key, small_value)
            
            self.assertFalse(torch.isnan(output).any())
            self.assertFalse(torch.isinf(output).any())
            
        except Exception as e:
            self.fail(f"Numerical stability test failed with small values: {e}")
    
    def test_performance_comparison(self):
        """Test 4: Performance Comparison with baseline"""
        import time
        
        # Baseline: Standard scaled dot-product attention
        def baseline_attention(q, k, v):
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_model)
            attention = F.softmax(scores, dim=-1)
            return torch.matmul(attention, v)
        
        # Warm up
        for _ in range(10):
            _ = self.attention(self.query, self.key, self.value)
            _ = baseline_attention(self.query, self.key, self.value)
        
        # Time custom implementation
        start_time = time.time()
        for _ in range(100):
            output_custom, _ = self.attention(self.query, self.key, self.value)
        custom_time = time.time() - start_time
        
        # Time baseline
        start_time = time.time()
        for _ in range(100):
            output_baseline = baseline_attention(self.query, self.key, self.value)
        baseline_time = time.time() - start_time
        
        print(f"Custom attention time: {custom_time:.4f}s")
        print(f"Baseline attention time: {baseline_time:.4f}s")
        print(f"Slowdown factor: {custom_time / baseline_time:.2f}x")
        
        # Should be reasonable (within 5x of baseline)
        self.assertLess(custom_time / baseline_time, 5.0)
    
    def test_edge_cases(self):
        """Test 5: Edge Case Handling"""
        # Test with batch size 1
        single_query = self.query[:1]
        single_key = self.key[:1]
        single_value = self.value[:1]
        
        output, attention = self.attention(single_query, single_key, single_value)
        self.assertEqual(output.shape, (1, self.seq_len, self.d_model))
        
        # Test shape mismatch error handling
        wrong_shape_key = torch.randn(self.batch_size, self.seq_len + 1, self.d_model)
        
        with self.assertRaises(ValueError):
            self.attention(self.query, wrong_shape_key, self.value)
        
        # Test with mask
        mask = torch.tril(torch.ones(self.batch_size, self.seq_len, self.seq_len))
        output, attention = self.attention(self.query, self.key, self.value, mask=mask)
        
        # Check that masked positions have near-zero attention
        masked_positions = (mask == 0)
        masked_attention_values = attention[masked_positions]
        self.assertTrue(torch.all(masked_attention_values < 1e-5))
    
    def test_initialization_methods(self):
        """Test different weight initialization methods"""
        init_methods = ['xavier', 'zeros', 'ones', 'normal']
        
        for method in init_methods:
            attention = WeightedAttention(self.seq_len, self.d_model, init_method=method)
            
            # Check that weights were initialized
            self.assertFalse(torch.allclose(
                attention.position_weights, 
                torch.zeros_like(attention.position_weights)
            ) and method != 'zeros')
            
            # Test forward pass works
            output, _ = attention(self.query, self.key, self.value)
            self.assertEqual(output.shape, (self.batch_size, self.seq_len, self.d_model))

# Run tests
if __name__ == "__main__":
    # Run specific test
    suite = unittest.TestLoader().loadTestsFromTestCase(TestWeightedAttention)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Example usage demonstration
    print("\n=== Example Usage ===")
    
    # Create attention module
    attention = AdvancedWeightedAttention(seq_len=10, d_model=64)
    
    # Create sample data
    batch_size = 2
    query = torch.randn(batch_size, 10, 64)
    key = torch.randn(batch_size, 10, 64)
    value = torch.randn(batch_size, 10, 64)
    
    # Forward pass
    output, attention_weights = attention(query, key, value)
    print(f"Output shape: {output.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")
    
    # Memory-efficient forward
    output_efficient, _ = attention.forward_memory_efficient(query, key, value, chunk_size=5)
    print(f"Memory-efficient output shape: {output_efficient.shape}")
    
    # Create and apply causal mask
    causal_mask = attention.create_causal_mask(10, device=query.device)
    masked_output, masked_attention = attention(query, key, value, mask=causal_mask)
    print(f"Masked output shape: {masked_output.shape}")
    
    # Gradient analysis
    target = torch.randn_like(output)
    grad_info = attention.analyze_gradients(query, key, value, target)
    print(f"Gradient analysis: {grad_info}")
```

## Learning Connections
This coding question integrates:
- **Data Manipulation (2.1)**: Efficient tensor operations, memory management
- **Linear Algebra (2.3)**: Matrix multiplication, broadcasting, batch operations
- **Calculus (2.4)**: Understanding of softmax derivatives, gradient flow
- **Automatic Differentiation (2.5)**: Gradient computation, PyTorch autograd integration
- **Probability and Statistics (2.6)**: Softmax as probability distribution, attention as weighted average

## Professional Skills Developed
- **Custom Operation Design**: Creating reusable, efficient neural network components
- **Numerical Stability**: Handling edge cases and numerical precision issues
- **Testing Methodology**: Comprehensive validation of deep learning components
- **Performance Optimization**: Memory-efficient implementations for large-scale systems
- **Framework Integration**: Working within existing automatic differentiation systems
- **API Design**: Creating user-friendly, well-documented interfaces

## Industry Applications
- **Transformer Models**: Foundation for attention mechanisms in BERT, GPT, etc.
- **Computer Vision**: Self-attention in Vision Transformers
- **Natural Language Processing**: Custom attention for specific linguistic tasks
- **Multimodal AI**: Cross-attention between different data modalities
- **Research and Development**: Novel attention mechanisms for specialized applications

---
*Author: MiniMax Agent*  
*Course: Introduction to Deep Learning*  
*Chapter: 2. Preliminaries - Advanced Implementation*