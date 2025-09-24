# Parameters - Question 4

**Author:** MiniMax Agent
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
# Implementation
encoder = nn.Linear(784, 128)
# Create decoder that uses transposed encoder weights
decoder = nn.Linear(128, 784)
decoder.weight = nn.Parameter(encoder.weight.t())  # Transpose and share
decoder.bias = nn.Parameter(torch.zeros(784))  # Separate bias

# Alternative approach using functional form:
# In forward pass: output = F.linear(input, encoder.weight.t(), decoder.bias)
```

**Benefits of parameter sharing**:
1. **Reduced parameters**: Cuts the number of learnable parameters in half
2. **Regularization effect**: Forces the model to learn more generalizable representations
3. **Memory efficiency**: Lower memory footprint for large models
4. **Faster training**: Fewer parameters to update

**Gradient behavior**: During backpropagation, gradients from both encoder and decoder layers are accumulated for the shared weight parameter. If the encoder receives gradient `grad_enc` and the decoder receives gradient `grad_dec`, the final gradient for the shared weight will be `grad_enc + grad_dec.t()` (accounting for the transpose).

**Detailed Explanation**:
Parameter sharing creates a constraint that forces the model to learn symmetric representations. In autoencoders, this is particularly useful because it embeds the assumption that the encoding and decoding processes should be related transformations. The shared parameters receive gradients from multiple paths through the network, which can lead to more stable training and better generalization.

**Related Concepts**: Parameter sharing, tied weights, autoencoder architecture, gradient accumulation, regularization

---