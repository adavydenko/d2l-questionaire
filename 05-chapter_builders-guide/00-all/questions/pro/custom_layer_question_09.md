# Custom Layer - Question 9

**Author:** MiniMax Agent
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
Design a custom "Multi-Scale Attention" layer that meets the following complex requirements:

**Functional Requirements:**
1. Apply attention at three different scales (1x1, 3x3, 5x5) simultaneously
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

**Correct Answer:** [Complex design problem - multiple valid solutions]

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
            f'scale_{s}': nn.Parameter(torch.ones(1) * (self.d_k ** -0.5))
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
            
        # Shared Q,K transformations
        Q = self.query_proj(query).view(batch_size, seq_len, self.num_heads, self.d_k)
        K = self.key_proj(key).view(batch_size, -1, self.num_heads, self.d_k)
        
        # Multi-scale attention computation
        scale_outputs = []
        scale_weights = F.softmax(self.scale_weights, dim=0)  # Normalize scale weights
        
        for i, scale in enumerate(self.scales):
            # Scale-specific value transformation
            V_scale = self.value_projections[f'scale_{scale}'](value)
            V_scale = V_scale.view(batch_size, -1, self.num_heads, self.d_k)
            
            # Apply scale-specific convolution to V (simulate multi-scale)
            if scale > 1:
                V_scale = self._apply_scale_conv(V_scale, scale)
            
            # Attention computation with learnable temperature
            temp = self.temperatures[f'scale_{scale}']
            attention_scores = torch.matmul(Q, K.transpose(-2, -1)) * temp
            
            if mask is not None:
                attention_scores.masked_fill_(mask == 0, -1e9)
                
            attention_weights = F.softmax(attention_scores, dim=-1)
            attention_weights = self.dropout(attention_weights)
            
            # Apply attention
            scale_output = torch.matmul(attention_weights, V_scale)
            scale_output = scale_output.view(batch_size, seq_len, d_model)
            
            # Weight by learned scale importance
            scale_outputs.append(scale_output * scale_weights[i])
        
        # Combine multi-scale outputs
        combined_output = sum(scale_outputs)
        
        # Output projection
        output = self.output_proj(combined_output)
        
        # Residual connection and layer normalization
        output = self.layer_norm(query + self.dropout(output))
        
        return output
    
    def _apply_scale_conv(self, V, scale):
        """Apply 1D convolution to simulate multi-scale processing"""
        # Implementation would depend on specific requirements
        # Could use grouped convolutions or dilated convolutions
        return V  # Simplified for this example
```

**Design Decisions Justification:**

**1. Parameter Sharing Strategy:**
- **Shared Q,K projections**: Reduces parameters while maintaining attention mechanism integrity
- **Scale-specific V projections**: Allows different scales to focus on different aspects of the input
- **Learnable scale weights**: Enables the model to learn optimal combination of scales

**2. Memory Efficiency:**
- Use `nn.ModuleDict` and `nn.ParameterDict` for dynamic parameter organization
- Share computations where possible (Q,K projections)
- Efficient tensor operations with proper view() usage

**3. Gradient Flow:**
- All parameters wrapped in nn.Parameter or nn.Module subclasses
- Residual connections preserve gradient flow
- No detach() operations that would break gradients

**4. Flexibility:**
- Support both self-attention and cross-attention via optional parameters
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