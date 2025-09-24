# Custom Layer - Question 7

**Author:** MiniMax Agent
**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 7: Application (Medium)

**Question Type:** Debugging Scenario  
**Difficulty Level:** Medium  
**Learning Objective:** Troubleshoot common issues in custom layer implementation  
**Estimated Time:** 7 minutes  
**Related Concepts:** Parameter registration, device management, debugging techniques, tensor operations

### Question Text:
A student implemented a custom embedding layer but encounters the following error during training: "RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!" The implementation is shown below. What is the most likely cause and solution?

```python
class CustomEmbedding(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.weight = torch.randn(vocab_size, embed_dim)
        
    def forward(self, input_ids):
        return self.weight[input_ids]
```

**Answer Options:**
A) The input_ids tensor is on the wrong device; it should be moved to CPU before indexing  
B) The weight tensor is not properly registered as a parameter, so it remains on CPU when the model is moved to GPU  
C) The indexing operation [input_ids] doesn't support GPU tensors and should be replaced with torch.index_select()  
D) The model needs to be explicitly moved to GPU after each forward pass using .cuda()

**Correct Answer:** B

**Detailed Explanation:**
The issue is that `self.weight` is created as a regular tensor, not as a parameter. When the model is moved to GPU (typically via `model.cuda()` or `model.to(device)`), only registered parameters are automatically moved. Regular tensors remain on their original device.

**The problem sequence:**
1. Model is created (weight tensor on CPU)
2. Model is moved to GPU: `model.cuda()` 
3. Only registered parameters move to GPU, `self.weight` stays on CPU
4. During forward pass: `input_ids` (on GPU) tries to index `self.weight` (on CPU)
5. Device mismatch error occurs

**Solution:**
```python
class CustomEmbedding(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.vocab_size = vocab_size  
        self.embed_dim = embed_dim
        self.weight = nn.Parameter(torch.randn(vocab_size, embed_dim))  # Fix: Wrap with nn.Parameter
        
    def forward(self, input_ids):
        return self.weight[input_ids]
```

**Why other options are incorrect:**

- **Option A**: Moving inputs to CPU would solve the device mismatch but is inefficient and defeats the purpose of GPU acceleration

- **Option C**: The indexing operation works fine on GPU tensors. `torch.index_select()` is an alternative but not necessary here

- **Option D**: Models don't need to be moved to GPU after each forward pass. Device placement is persistent

**Key lesson**: Always use `nn.Parameter()` for learnable tensors to ensure proper integration with PyTorch's parameter management system.

---