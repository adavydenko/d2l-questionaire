# Parameters - Question 4

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 4: Parameter Sharing Implementation

**Question Type**: Application Problem  
**Difficulty Level**: Application (Medium)  
**Learning Objective**: Implement and understand tied parameters across different parts of a model  
**Estimated Time**: 12 minutes  

**Question Text**:
You're building an autoencoder where you want the decoder weights to be the transpose of the encoder weights (tied parameters). Given an encoder layer `encoder = nn.Linear(784, 128)`, how would you implement a decoder layer that shares parameters with the encoder? Explain why this parameter sharing is beneficial and what happens to gradients during backpropagation.

**Correct Answer**:
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# Implementation using the functional form to achieve true parameter sharing
encoder = nn.Linear(784, 128)
decoder_bias = nn.Parameter(torch.zeros(784))

# In the forward pass, reference encoder.weight directly — no copy is made:
# encoded = encoder(x)                                 # shape: (batch, 128)
# decoded = F.linear(encoded, encoder.weight.t(), decoder_bias)  # shape: (batch, 784)
```

**Why `decoder.weight = nn.Parameter(encoder.weight.t())` does NOT work**:
Assigning to `decoder.weight` creates a **new, independent** `nn.Parameter` initialised with a copy of the transposed values. After this assignment the two parameters are completely separate objects; gradients will not be accumulated into a single tensor, so the weights will diverge during training and the goal of tied parameters is not achieved.

**The correct approach** is to reference `encoder.weight` directly inside the forward pass via `F.linear`. Because no new parameter is created, PyTorch's autograd graph flows through `encoder.weight` from both the encoder and decoder paths, and gradients from both paths are summed into `encoder.weight.grad` automatically.

**Benefits of parameter sharing**:
1. **Reduced parameters**: Cuts the number of learnable parameters in half
2. **Regularization effect**: Forces the model to learn more generalizable representations
3. **Memory efficiency**: Lower memory footprint for large models
4. **Faster training**: Fewer parameters to update

**Gradient behavior**: Because `encoder.weight` is referenced (not copied) in the decoder path, PyTorch accumulates gradients from both paths into a single `.grad` tensor on `encoder.weight`. If the loss gradient reaching the encoder linear op is `grad_enc` and the gradient reaching the `F.linear` decoder op is `grad_dec`, the total gradient accumulated on `encoder.weight` will be `grad_enc + grad_dec.t()` (the transpose arises because the decoder uses the weight transposed relative to the encoder).

**Detailed Explanation**:
True parameter sharing requires that the same `nn.Parameter` object appears in the autograd graph at both network stages. Using `F.linear(input, encoder.weight.t(), decoder_bias)` achieves this: `encoder.weight` is the single source of truth, and PyTorch's autograd engine sums the incoming gradients from every path that involves that tensor. A simple attribute assignment such as `decoder.weight = nn.Parameter(encoder.weight.t())` does not share the parameter — it creates a distinct leaf tensor, breaking the gradient connection between the two uses.

**Related Concepts**: Parameter sharing, tied weights, autoencoder architecture, gradient accumulation, regularization

---
