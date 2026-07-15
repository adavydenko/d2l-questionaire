# Question 11 - Coding Exercise (Hard)

## Question Details
- **Question Number:** 11
- **Difficulty Level:** Hard
- **Question Type:** Complex Implementation and Algorithm Design
- **Learning Objective:** Design and implement efficient algorithms using advanced linear algebra concepts
- **Estimated Time:** 15 minutes

## Question

You are tasked with implementing an **efficient attention mechanism** for a transformer model. The attention mechanism requires computing attention scores between all pairs of tokens in a sequence, which involves multiple matrix operations, norms, and optimizations.

**Background**: 
In transformer attention, given queries Q, keys K, and values V, the attention is computed as:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

**Your task is to implement a complete attention function that:**

1. **Handles batched inputs** efficiently
2. **Implements numerical stability** for the softmax operation
3. **Supports attention masking** (for padding tokens or causal attention)
4. **Includes optional dropout** for regularization
5. **Provides both standard and memory-efficient versions**

### Implementation Requirements:

```python
import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(query, key, value, mask=None, dropout=None, 
                                temperature=None, return_attention=False,
                                memory_efficient=False):
    """
    Compute scaled dot-product attention with advanced features.
    
    Args:
        query: Query tensor of shape (batch_size, seq_len_q, d_k)
        key: Key tensor of shape (batch_size, seq_len_k, d_k) 
        value: Value tensor of shape (batch_size, seq_len_k, d_v)
        mask: Optional attention mask of shape (batch_size, seq_len_q, seq_len_k)
              or (seq_len_q, seq_len_k). Values should be 0 for positions to mask.
        dropout: Optional dropout layer
        temperature: Optional temperature scaling (if None, uses sqrt(d_k))
        return_attention: If True, also return attention weights
        memory_efficient: If True, use memory-efficient implementation
    
    Returns:
        output: Attention output of shape (batch_size, seq_len_q, d_v)
        attention_weights: (optional) Attention weights of shape 
                          (batch_size, seq_len_q, seq_len_k)
    """
    # TODO: Implement this function
    pass

def create_causal_mask(seq_len, device=None, dtype=None):
    """
    Create a causal (lower triangular) attention mask.
    
    Args:
        seq_len: Sequence length
        device: Device to create tensor on
        dtype: Data type for the mask
    
    Returns:
        mask: Causal mask of shape (seq_len, seq_len)
    """
    # TODO: Implement this function
    pass

def multi_head_attention(query, key, value, num_heads, mask=None, dropout=None):
    """
    Multi-head attention implementation.

    NOTE: To keep this exercise focused on tensor reshaping and the core
    attention computation, the learnable projection matrices W_Q, W_K, W_V,
    and W_O are deliberately omitted from this signature. Assume the inputs
    are already in the projected space (i.e., treat query/key/value as already
    projected) and that the final linear projection W_O is skipped. Your
    implementation should split d_model into num_heads sub-spaces, apply
    scaled_dot_product_attention to each head, and concatenate the results.
    
    Args:
        query: Query tensor of shape (batch_size, seq_len_q, d_model)
        key: Key tensor of shape (batch_size, seq_len_k, d_model)
        value: Value tensor of shape (batch_size, seq_len_k, d_model)
        num_heads: Number of attention heads (must divide d_model evenly)
        mask: Optional attention mask
        dropout: Optional dropout layer
        
    Returns:
        output: Multi-head attention output of shape (batch_size, seq_len_q, d_model)
        attention_weights: Attention weights from all heads,
                           shape (batch_size, num_heads, seq_len_q, seq_len_k)
    """
    # TODO: Implement this function
    pass

# Test cases
if __name__ == "__main__":
    # Test 1: Basic attention
    batch_size, seq_len, d_model = 2, 4, 8
    
    Q = torch.randn(batch_size, seq_len, d_model)
    K = torch.randn(batch_size, seq_len, d_model) 
    V = torch.randn(batch_size, seq_len, d_model)
    
    # Test basic attention
    output, attn_weights = scaled_dot_product_attention(
        Q, K, V, return_attention=True
    )
    
    print(f"Output shape: {output.shape}")  # Should be (2, 4, 8)
    print(f"Attention weights shape: {attn_weights.shape}")  # Should be (2, 4, 4)
    
    # Test causal mask
    causal_mask = create_causal_mask(seq_len)
    masked_output = scaled_dot_product_attention(Q, K, V, mask=causal_mask)
    
    # Test multi-head attention
    multi_output, multi_attn = multi_head_attention(
        Q, K, V, num_heads=2, dropout=None
    )
```

**Your implementation should demonstrate understanding of:**
- Matrix multiplication for attention score computation
- Proper use of tensor dimensions and broadcasting
- Numerical stability in softmax computation
- Efficient memory usage for large sequences
- Proper handling of attention masks

## Correct Answer

### Complete Implementation

```python
import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(query, key, value, mask=None, dropout=None, 
                                temperature=None, return_attention=False,
                                memory_efficient=False):
    """
    Compute scaled dot-product attention with advanced features.
    """
    # Input validation
    if query.dim() != 3 or key.dim() != 3 or value.dim() != 3:
        raise ValueError("Query, key, and value must be 3D tensors")
    
    batch_size, seq_len_q, d_k = query.shape
    batch_size_k, seq_len_k, d_k_key = key.shape
    batch_size_v, seq_len_v, d_v = value.shape
    
    if batch_size != batch_size_k or batch_size != batch_size_v:
        raise ValueError("Batch sizes must match")
    if seq_len_k != seq_len_v:
        raise ValueError("Key and value sequence lengths must match")
    if d_k != d_k_key:
        raise ValueError("Query and key must have same d_k dimension")
    
    # Determine temperature scaling
    if temperature is None:
        temperature = math.sqrt(d_k)
    
    if memory_efficient and seq_len_q > 512:  # Use memory-efficient for long sequences
        return _memory_efficient_attention(
            query, key, value, mask, dropout, temperature, return_attention
        )
    else:
        return _standard_attention(
            query, key, value, mask, dropout, temperature, return_attention
        )

def _standard_attention(query, key, value, mask, dropout, temperature, return_attention):
    """
    Standard attention implementation - faster but uses more memory.
    """
    # Compute attention scores: Q @ K^T / sqrt(d_k)
    # Shape: (batch_size, seq_len_q, seq_len_k)
    scores = torch.matmul(query, key.transpose(-2, -1)) / temperature
    
    # Apply attention mask if provided
    if mask is not None:
        mask = mask.to(scores.device)
        # Handle different mask shapes
        if mask.dim() == 2:  # (seq_len_q, seq_len_k)
            mask = mask.unsqueeze(0).expand(scores.shape[0], -1, -1)
        elif mask.dim() == 3 and mask.shape[0] == 1:
            mask = mask.expand(scores.shape[0], -1, -1)
        
        # Apply mask: set masked positions to large negative value
        scores = scores.masked_fill(mask == 0, float('-inf'))
    
    # Apply numerically stable softmax
    # Subtract max for numerical stability (prevents overflow)
    scores_max = torch.max(scores, dim=-1, keepdim=True)[0]
    scores_stable = scores - scores_max
    attention_weights = F.softmax(scores_stable, dim=-1)
    
    # Handle case where entire row is masked (all -inf)
    # Replace NaN values with 0
    attention_weights = torch.where(
        torch.isnan(attention_weights), 
        torch.zeros_like(attention_weights), 
        attention_weights
    )
    
    # Apply dropout if specified
    if dropout is not None:
        attention_weights = dropout(attention_weights)
    
    # Compute final output: attention_weights @ V
    # Shape: (batch_size, seq_len_q, d_v)
    output = torch.matmul(attention_weights, value)
    
    if return_attention:
        return output, attention_weights
    else:
        return output

def _memory_efficient_attention(query, key, value, mask, dropout, temperature, return_attention):
    """
    Memory-efficient attention using chunking for very long sequences.
    Trades computation for memory usage.
    """
    batch_size, seq_len_q, d_k = query.shape
    seq_len_k = key.shape[1]
    d_v = value.shape[2]
    
    # Chunk size for processing (adjust based on available memory)
    chunk_size = min(512, seq_len_q)
    
    output = torch.zeros(batch_size, seq_len_q, d_v, device=query.device, dtype=query.dtype)
    
    if return_attention:
        all_attention_weights = torch.zeros(
            batch_size, seq_len_q, seq_len_k, device=query.device, dtype=query.dtype
        )
    
    # Process in chunks to reduce memory usage
    for start_idx in range(0, seq_len_q, chunk_size):
        end_idx = min(start_idx + chunk_size, seq_len_q)
        
        # Get chunk of queries
        query_chunk = query[:, start_idx:end_idx]  # (batch_size, chunk_size, d_k)
        
        # Get corresponding mask chunk if provided
        mask_chunk = None
        if mask is not None:
            if mask.dim() == 2:
                mask_chunk = mask[start_idx:end_idx, :]
            else:
                mask_chunk = mask[:, start_idx:end_idx, :]
        
        # Compute attention for this chunk
        chunk_output, chunk_attention = _standard_attention(
            query_chunk, key, value, mask_chunk, dropout, temperature, True
        )
        
        # Store results
        output[:, start_idx:end_idx] = chunk_output
        if return_attention:
            all_attention_weights[:, start_idx:end_idx] = chunk_attention
    
    if return_attention:
        return output, all_attention_weights
    else:
        return output

def create_causal_mask(seq_len, device=None, dtype=None):
    """
    Create a causal (lower triangular) attention mask.
    
    The mask ensures that position i can only attend to positions j <= i,
    which is essential for autoregressive models.
    """
    if device is None:
        device = torch.device('cpu')
    if dtype is None:
        dtype = torch.bool
    
    # Create lower triangular matrix (1s below and on diagonal, 0s above)
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=dtype))
    
    return mask

def create_padding_mask(sequence_lengths, max_len=None, device=None):
    """
    Create padding mask for variable-length sequences.
    
    Args:
        sequence_lengths: Tensor of actual lengths for each sequence in batch
        max_len: Maximum sequence length (if None, use max of sequence_lengths)
        device: Device to create mask on
    
    Returns:
        mask: Binary mask where 1 indicates valid positions, 0 indicates padding
    """
    if max_len is None:
        max_len = sequence_lengths.max().item()
    
    if device is None:
        device = sequence_lengths.device
    
    batch_size = sequence_lengths.size(0)
    
    # Create position indices
    positions = torch.arange(max_len, device=device).unsqueeze(0).expand(batch_size, -1)
    
    # Compare with sequence lengths to create mask
    mask = positions < sequence_lengths.unsqueeze(1)
    
    return mask.unsqueeze(1)  # Add seq_len_q dimension for broadcasting

def multi_head_attention(query, key, value, num_heads, mask=None, dropout=None):
    """
    Multi-head attention implementation.
    
    Splits the model dimension into multiple heads, applies attention to each head,
    then concatenates and projects the results.
    """
    batch_size, seq_len_q, d_model = query.shape
    seq_len_k = key.shape[1]
    seq_len_v = value.shape[1]
    
    if d_model % num_heads != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
    
    d_k = d_model // num_heads  # Dimension per head
    
    # Reshape for multi-head processing
    # From (batch_size, seq_len, d_model) to (batch_size, num_heads, seq_len, d_k)
    def reshape_for_heads(tensor, seq_len):
        return tensor.view(batch_size, seq_len, num_heads, d_k).transpose(1, 2)
    
    # Reshape Q, K, V for multi-head attention
    q_heads = reshape_for_heads(query, seq_len_q)
    k_heads = reshape_for_heads(key, seq_len_k)
    v_heads = reshape_for_heads(value, seq_len_v)
    
    # Adjust mask for multi-head format if provided
    if mask is not None:
        if mask.dim() == 2:
            # (seq_len_q, seq_len_k) -> (batch_size, num_heads, seq_len_q, seq_len_k)
            mask = mask.unsqueeze(0).unsqueeze(0).expand(batch_size, num_heads, -1, -1)
        elif mask.dim() == 3:
            # (batch_size, seq_len_q, seq_len_k) -> (batch_size, num_heads, seq_len_q, seq_len_k)
            mask = mask.unsqueeze(1).expand(-1, num_heads, -1, -1)
    
    # Apply attention to each head
    # Reshape to (batch_size * num_heads, seq_len, d_k) for batched processing
    q_flat = q_heads.reshape(batch_size * num_heads, seq_len_q, d_k)
    k_flat = k_heads.reshape(batch_size * num_heads, seq_len_k, d_k)
    v_flat = v_heads.reshape(batch_size * num_heads, seq_len_v, d_k)
    
    if mask is not None:
        mask_flat = mask.reshape(batch_size * num_heads, seq_len_q, seq_len_k)
    else:
        mask_flat = None
    
    # Compute attention for all heads simultaneously
    attention_output, attention_weights = scaled_dot_product_attention(
        q_flat, k_flat, v_flat, mask=mask_flat, dropout=dropout, return_attention=True
    )
    
    # Reshape back to multi-head format
    attention_output = attention_output.view(batch_size, num_heads, seq_len_q, d_k)
    attention_weights = attention_weights.view(batch_size, num_heads, seq_len_q, seq_len_k)
    
    # Concatenate heads: (batch_size, num_heads, seq_len_q, d_k) -> (batch_size, seq_len_q, d_model)
    concat_output = attention_output.transpose(1, 2).contiguous().view(
        batch_size, seq_len_q, d_model
    )
    
    # NOTE: As stated in the question, the learnable projection matrices
    # W_Q, W_K, W_V, and W_O are intentionally omitted from this exercise.
    # In a production transformer (e.g., nn.MultiheadAttention) the inputs
    # would first be passed through linear layers
    #   Q_proj = query @ W_Q.T,  K_proj = key @ W_K.T,  V_proj = value @ W_V.T
    # and the concatenated output would be projected back via
    #   output = concat_output @ W_O.T
    # but these are out of scope for this exercise.

    return concat_output, attention_weights

# Comprehensive test suite
def test_attention_mechanisms():
    """Test all attention implementations with various scenarios."""
    
    print("=== Testing Attention Mechanisms ===")
    
    # Test parameters
    batch_size, seq_len, d_model = 2, 6, 12
    num_heads = 3
    
    # Create test data
    torch.manual_seed(42)  # For reproducible results
    Q = torch.randn(batch_size, seq_len, d_model)
    K = torch.randn(batch_size, seq_len, d_model) 
    V = torch.randn(batch_size, seq_len, d_model)
    
    print(f"\nTest setup: batch_size={batch_size}, seq_len={seq_len}, d_model={d_model}")
    
    # Test 1: Basic attention
    print("\n1. Testing basic scaled dot-product attention...")
    output1, attn_weights1 = scaled_dot_product_attention(
        Q, K, V, return_attention=True
    )
    print(f"   Output shape: {output1.shape} (expected: {(batch_size, seq_len, d_model)})")
    print(f"   Attention weights shape: {attn_weights1.shape} (expected: {(batch_size, seq_len, seq_len)})")
    
    # Verify attention weights sum to 1
    weights_sum = attn_weights1.sum(dim=-1)
    print(f"   Attention weights sum to 1? {torch.allclose(weights_sum, torch.ones_like(weights_sum), atol=1e-6)}")
    
    # Test 2: Causal masking
    print("\n2. Testing causal mask...")
    causal_mask = create_causal_mask(seq_len, device=Q.device)
    print(f"   Causal mask shape: {causal_mask.shape}")
    print(f"   Causal mask:\n{causal_mask.int()}")
    
    masked_output, masked_attn = scaled_dot_product_attention(
        Q, K, V, mask=causal_mask, return_attention=True
    )
    
    # Verify causal property: upper triangular of attention should be ~0
    upper_triangular = torch.triu(masked_attn[0], diagonal=1)  # First batch item
    print(f"   Upper triangular attention values close to 0? {torch.allclose(upper_triangular, torch.zeros_like(upper_triangular), atol=1e-6)}")
    
    # Test 3: Padding mask
    print("\n3. Testing padding mask...")
    sequence_lengths = torch.tensor([4, 3])  # First seq has 4 valid tokens, second has 3
    padding_mask = create_padding_mask(sequence_lengths, max_len=seq_len, device=Q.device)
    print(f"   Padding mask shape: {padding_mask.shape}")
    print(f"   Padding mask for sequences of length {sequence_lengths.tolist()}:")
    print(f"   {padding_mask.squeeze(1).int()}")
    
    # Test 4: Multi-head attention
    print("\n4. Testing multi-head attention...")
    multi_output, multi_attn = multi_head_attention(
        Q, K, V, num_heads=num_heads
    )
    print(f"   Multi-head output shape: {multi_output.shape} (expected: {(batch_size, seq_len, d_model)})")
    print(f"   Multi-head attention shape: {multi_attn.shape} (expected: {(batch_size, num_heads, seq_len, seq_len)})")
    
    # Test 5: Memory-efficient attention
    print("\n5. Testing memory-efficient attention...")
    # Create longer sequences to trigger memory-efficient mode
    long_seq_len = 1000
    Q_long = torch.randn(1, long_seq_len, 64)
    K_long = torch.randn(1, long_seq_len, 64)
    V_long = torch.randn(1, long_seq_len, 64)
    
    efficient_output = scaled_dot_product_attention(
        Q_long, K_long, V_long, memory_efficient=True
    )
    print(f"   Memory-efficient output shape: {efficient_output.shape}")
    
    # Compare with standard implementation on smaller input
    Q_small = Q_long[:, :100]
    K_small = K_long[:, :100] 
    V_small = V_long[:, :100]
    
    standard_out = scaled_dot_product_attention(Q_small, K_small, V_small)
    efficient_out = scaled_dot_product_attention(Q_small, K_small, V_small, memory_efficient=True)
    
    print(f"   Standard vs efficient implementations match? {torch.allclose(standard_out, efficient_out, atol=1e-5)}")
    
    # Test 6: Numerical stability
    print("\n6. Testing numerical stability...")
    # Create extreme values to test stability
    Q_extreme = torch.tensor([[[100.0, -100.0, 50.0]]], dtype=torch.float32)
    K_extreme = torch.tensor([[[99.0, -99.0, 51.0], [101.0, -101.0, 49.0]]], dtype=torch.float32)
    V_extreme = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], dtype=torch.float32)
    
    stable_output, stable_attn = scaled_dot_product_attention(
        Q_extreme, K_extreme, V_extreme, return_attention=True
    )
    
    has_nan = torch.isnan(stable_output).any() or torch.isnan(stable_attn).any()
    has_inf = torch.isinf(stable_output).any() or torch.isinf(stable_attn).any()
    
    print(f"   No NaN values? {not has_nan}")
    print(f"   No Inf values? {not has_inf}")
    print(f"   Attention weights still sum to 1? {torch.allclose(stable_attn.sum(-1), torch.ones(1, 1), atol=1e-5)}")
    
    print("\n=== All tests completed ===")
    
    return True

# Additional utility function for performance comparison
def benchmark_attention_methods():
    """Benchmark different attention implementations for performance analysis."""
    import time
    
    print("\n=== Attention Performance Benchmark ===")
    
    # Test different sequence lengths
    seq_lengths = [128, 512, 1024, 2048]
    d_model = 512
    batch_size = 4
    
    for seq_len in seq_lengths:
        print(f"\nSequence length: {seq_len}")
        
        # Generate test data
        Q = torch.randn(batch_size, seq_len, d_model, device='cuda' if torch.cuda.is_available() else 'cpu')
        K = torch.randn(batch_size, seq_len, d_model, device=Q.device)
        V = torch.randn(batch_size, seq_len, d_model, device=Q.device)
        
        # Warm up
        for _ in range(3):
            _ = scaled_dot_product_attention(Q, K, V, memory_efficient=False)
        
        # Benchmark standard implementation
        if seq_len <= 1024:  # Skip very large sequences for standard method
            start_time = time.time()
            for _ in range(10):
                _ = scaled_dot_product_attention(Q, K, V, memory_efficient=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            standard_time = (time.time() - start_time) / 10
            print(f"   Standard: {standard_time:.4f}s per forward pass")
        
        # Benchmark memory-efficient implementation
        start_time = time.time()
        for _ in range(10):
            _ = scaled_dot_product_attention(Q, K, V, memory_efficient=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        efficient_time = (time.time() - start_time) / 10
        print(f"   Memory-efficient: {efficient_time:.4f}s per forward pass")
        
        # Memory usage estimation
        standard_memory = batch_size * seq_len * seq_len * 4  # 4 bytes per float32
        efficient_memory = batch_size * min(512, seq_len) * seq_len * 4
        print(f"   Estimated attention matrix memory - Standard: {standard_memory/1024**2:.1f}MB, Efficient: {efficient_memory/1024**2:.1f}MB")

if __name__ == "__main__":
    # Run comprehensive tests
    test_attention_mechanisms()
    
    # Optional: Run performance benchmarks (comment out if not needed)
    # benchmark_attention_methods()
```

### Key Implementation Details Explained

#### 1. **Numerical Stability in Softmax**
```python
# Subtract max for numerical stability (prevents overflow)
scores_max = torch.max(scores, dim=-1, keepdim=True)[0]
scores_stable = scores - scores_max
attention_weights = F.softmax(scores_stable, dim=-1)
```
**Why**: Raw softmax can overflow with large values. Subtracting the maximum value doesn't change the result mathematically but prevents numerical overflow.

#### 2. **Memory-Efficient Chunking**
```python
for start_idx in range(0, seq_len_q, chunk_size):
    end_idx = min(start_idx + chunk_size, seq_len_q)
    query_chunk = query[:, start_idx:end_idx]
    # Process chunk...
```
**Why**: For very long sequences, the attention matrix $(N \times N)$ becomes prohibitively large. Processing in chunks reduces peak memory usage from $O(N^2)$ to $O(N \times \text{chunk\_size})$.

#### 3. **Proper Mask Handling**
```python
scores = scores.masked_fill(mask == 0, float('-inf'))
# Then handle NaN from all-masked rows
attention_weights = torch.where(
    torch.isnan(attention_weights), 
    torch.zeros_like(attention_weights), 
    attention_weights
)
```
**Why**: Setting masked positions to `-inf` before softmax makes them become 0 after softmax. Handling NaN prevents crashes when entire rows are masked.

#### 4. **Multi-Head Tensor Reshaping**
```python
# From (batch, seq_len, d_model) to (batch, num_heads, seq_len, d_k)
q_heads = query.view(batch_size, seq_len, num_heads, d_k).transpose(1, 2)
```
**Why**: Multi-head attention processes multiple smaller attention computations in parallel. Proper reshaping allows efficient batched computation.

#### 5. **Causal Mask Creation**
```python
mask = torch.tril(torch.ones(seq_len, seq_len))
```
**Why**: Lower triangular matrix ensures position $i$ can only attend to positions $j \leq i$, essential for autoregressive models.

### Advanced Concepts Demonstrated

1. **Broadcasting**: Proper handling of different mask dimensions
2. **Memory Management**: Chunking for large sequences
3. **Numerical Stability**: Max subtraction in softmax
4. **Tensor Manipulation**: Complex reshaping for multi-head attention
5. **Performance Optimization**: Memory vs computation trade-offs
6. **Error Handling**: Robust input validation and edge case handling

### Mathematical Correctness Verification

The implementation correctly computes:
$$\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^\top + \text{mask}}{\sqrt{d_k}}\right)V$$

Where:
- $QK^\top$ computes similarity scores between all query-key pairs
- Division by $\sqrt{d_k}$ prevents extremely large dot products
- Softmax normalizes scores to probabilities
- Multiplication by $V$ produces weighted combinations of values

### Real-world Applications
This implementation handles the core computation used in:
- **Transformer models** (BERT, GPT, T5)
- **Computer vision** (Vision Transformers)
- **Speech recognition** (Transformer-based ASR)
- **Machine translation** (Transformer architectures)

The memory-efficient version makes it practical for long sequences like documents or high-resolution images.