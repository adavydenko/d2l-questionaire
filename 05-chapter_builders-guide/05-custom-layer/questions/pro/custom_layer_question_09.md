# Custom Layer - Question 9

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 9: Synthesis/Analysis (Hard)

**Question Type:** Architecture Design Challenge  
**Difficulty Level:** Hard  
**Learning Objective:** Synthesize knowledge to design complex custom layers with multiple requirements  
**Estimated Time:** 15 minutes  
**Related Concepts:** Layer composition, parameter sharing, computational efficiency, gradient flow, architectural patterns

### Question Text:
Design a custom "Multi-Scale Attention" layer that meets the following complex requirements.

**Scale convention used in this question:** The three scales — 1, 3, and 5 — refer to the *local context window size* applied to the value representations in the *sequence (time/token) dimension*, not to spatial image dimensions. Concretely, a scale of 1 means each value token attends only to itself (no local smoothing); a scale of 3 means a local window of 3 consecutive tokens; a scale of 5 means a window of 5 consecutive tokens. The recommended mechanism for implementing this is a depthwise 1-D convolution (or a sliding-window average) over the value sequence after the linear value projection. All three scales produce the same output sequence length (use appropriate padding).

**Functional Requirements:**
1. Apply attention at three different scales (window sizes 1, 3, and 5 over the value sequence) simultaneously
2. Share query and key transformations across all scales but use scale-specific value transformations  
3. Include learnable temperature parameters for each scale
4. Support both self-attention and cross-attention modes
5. Include residual connections and layer normalization

**Technical Constraints:**
- Memory efficient (avoid unnecessary parameter duplication)
- Support variable sequence lengths
- Maintain gradient flow to all components
- Compatible with both training and inference modes
- Scalable to different input dimensions

Provide a detailed architecture design including parameter management strategy, forward propagation flow, and justify your design decisions. What are the potential challenges and how would you address them?

**Correct Answer:** Open-ended design problem — multiple valid solutions. Grade against the rubric below; the reference design that follows is one strong solution, not the only acceptable one.

**Grading Rubric (20 points):**

| Criterion | Points | What to look for |
|---|---|---|
| Functional requirements coverage | 6 | Three scales handled (2); shared Q/K with scale-specific V (2); learnable per-scale temperatures (1); self- and cross-attention modes (1) |
| Technical correctness | 6 | Tensor shapes consistent through the forward pass (2); residual + layer norm applied correctly, including in cross-attention where output must match the *query* sequence (2); no gradient-breaking operations such as `detach()` or non-parameter tensors that should be learnable (2) |
| Memory/efficiency awareness | 3 | Explicit parameter-sharing strategy, no unnecessary duplication (2); variable sequence lengths supported without hard-coded sizes (1) |
| Design justification | 3 | Each major decision (sharing, scale combination, normalization placement) justified with a technical reason, not just restated (3) |
| Challenges and mitigations | 2 | At least two realistic challenges (e.g. O(n²)·scales cost, scale interference) each paired with a concrete mitigation (2) |

Scoring guide: 17–20 excellent, 13–16 good (minor shape or justification gaps), 9–12 adequate (a functional requirement missed or a correctness flaw), below 9 insufficient (multiple requirements unmet or the design would not train).

**Detailed Explanation:**

**Proposed Architecture Design:**

```python
class MultiScaleAttention(nn.Module):
    def __init__(self, d_model, num_heads=8, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Shared Q,K transformations (memory efficient)
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        
        # Scale-specific V transformations and temperatures
        self.scales = [1, 3, 5]
        self.value_projections = nn.ModuleDict({
            f'scale_{s}': nn.Linear(d_model, d_model) 
            for s in self.scales
        })
        
        # Learnable temperature parameters
        self.temperatures = nn.ParameterDict({
            f'scale_{s}': nn.Parameter(torch.ones(1) * (self.d_k ** 0.5))
            for s in self.scales  
        })
        
        # Output projection and regularization
        self.output_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Layer normalization for residual connections
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Scale combination weights (learnable)
        self.scale_weights = nn.Parameter(torch.ones(len(self.scales)))
        
    def forward(self, query, key=None, value=None, mask=None):
        batch_size, seq_len, d_model = query.shape
        
        # Support self-attention (key=value=None) and cross-attention
        if key is None:
            key = query
        if value is None:
            value = key
            
        key_len = key.shape[1]

        # Shared Q,K transformations
        # Reshape to (batch, num_heads, seq_len, d_k) for batched matmul
        Q = self.query_proj(query).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.key_proj(key).view(batch_size, key_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Multi-scale attention computation
        scale_outputs = []
        scale_weights = F.softmax(self.scale_weights, dim=0)  # Normalize scale weights
        
        for i, scale in enumerate(self.scales):
            # Scale-specific value transformation
            # shape: (batch, num_heads, key_len, d_k)
            V_scale = self.value_projections[f'scale_{scale}'](value)
            V_scale = V_scale.view(batch_size, key_len, self.num_heads, self.d_k).transpose(1, 2)
            
            # Apply scale-specific convolution to V (simulate multi-scale)
            if scale > 1:
                V_scale = self._apply_scale_conv(V_scale, scale)
            
            # Attention computation with learnable temperature
            # Q: (batch, num_heads, seq_len, d_k)
            # K: (batch, num_heads, key_len, d_k)
            # scores: (batch, num_heads, seq_len, key_len)
            temp = self.temperatures[f'scale_{scale}']
            attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / temp
            
            if mask is not None:
                attention_scores.masked_fill_(mask == 0, -1e9)
                
            attention_weights = F.softmax(attention_scores, dim=-1)
            attention_weights = self.dropout(attention_weights)
            
            # Apply attention: (batch, num_heads, seq_len, d_k)
            scale_output = torch.matmul(attention_weights, V_scale)
            # Merge heads back: (batch, seq_len, d_model)
            scale_output = scale_output.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
            
            # Weight by learned scale importance
            scale_outputs.append(scale_output * scale_weights[i])
        
        # Combine multi-scale outputs
        combined_output = sum(scale_outputs)
        
        # Output projection
        output = self.output_proj(combined_output)
        
        # Residual connection and layer normalization.
        # Note: residual is applied to `query` (shape: batch x seq_len x d_model).
        # This is valid for both self-attention and cross-attention because `output`
        # always has shape (batch, seq_len, d_model) matching the query sequence.
        output = self.layer_norm(query + self.dropout(output))
        
        return output
    
    def _apply_scale_conv(self, V, scale):
        """Apply a 1D depthwise convolution over the sequence dimension per head.

        V shape: (batch, num_heads, seq_len, d_k)
        The convolution uses padding=(scale//2) to preserve sequence length and
        dilation=scale to cover a larger receptive field for larger scales.
        """
        batch, heads, seq_len, d_k = V.shape
        # Merge batch and head dims, treat d_k as channels for conv1d
        # conv1d expects (N, C, L)
        V_flat = V.reshape(batch * heads, d_k, seq_len)
        padding = scale // 2
        # Grouped conv (groups=d_k) acts as depthwise conv; no extra params needed
        weight = torch.ones(d_k, 1, scale, device=V.device, dtype=V.dtype) / scale
        V_conv = F.conv1d(V_flat, weight, padding=padding, groups=d_k)
        # Trim or pad to original seq_len in case of rounding
        V_conv = V_conv[..., :seq_len]
        return V_conv.reshape(batch, heads, seq_len, d_k)
```

**Design Decisions Justification:**

**1. Parameter Sharing Strategy:**
- **Shared Q,K projections**: Reduces parameters while maintaining attention mechanism integrity
- **Scale-specific V projections**: Allows different scales to focus on different aspects of the input
- **Learnable scale weights**: Enables the model to learn optimal combination of scales

**2. Memory Efficiency:**
- Use `nn.ModuleDict` and `nn.ParameterDict` for dynamic parameter organization
- Share computations where possible (Q,K projections)
- Efficient tensor operations with proper view() and transpose() usage; heads are merged back with contiguous().view() after the attention step

**3. Gradient Flow:**
- All parameters wrapped in nn.Parameter or nn.Module subclasses
- Residual connections preserve gradient flow
- No detach() operations that would break gradients

**4. Flexibility:**
- Support both self-attention and cross-attention via optional parameters; the residual connection is always applied to the query tensor, which has the same sequence length as the output regardless of the key/value sequence length
- Configurable number of heads and model dimensions
- Extensible to different scales

**Potential Challenges and Solutions:**

**Challenge 1: Memory Usage**
- *Issue*: Multiple value projections and attention computations
- *Solution*: Implement gradient checkpointing for training, use efficient attention variants (FlashAttention)

**Challenge 2: Computational Complexity**
- *Issue*: O(n²) complexity multiplied by number of scales
- *Solution*: Use linear attention approximations for longer sequences, implement efficient batching

**Challenge 3: Scale Interaction**
- *Issue*: Different scales might interfere with each other
- *Solution*: Learnable scale weights with proper normalization, consider gating mechanisms

**Challenge 4: Hyperparameter Tuning**
- *Issue*: Many hyperparameters (temperatures, scale weights, etc.)
- *Solution*: Good initialization strategies, ablation studies, automated hyperparameter optimization

**Alternative Design Considerations:**
1. **Hierarchical processing**: Process scales sequentially rather than parallel
2. **Attention pooling**: Use attention to combine scale outputs rather than learned weights
3. **Dynamic scaling**: Adapt scales based on input characteristics
4. **Efficiency variants**: Use approximate attention mechanisms for production deployment

This design balances functionality, efficiency, and maintainability while meeting all specified requirements.

---
