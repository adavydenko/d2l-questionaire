# Question 6: Practical Application

**Question Type:** Short Answer with Code  
**Difficulty Level:** Medium  
**Learning Objective:** Test ability to implement custom layers with learnable parameters and understand parameter registration

## Question Text

A colleague has written the following custom PyTorch layer that is intended to apply a learned per-feature scale and shift (similar to a simplified layer normalization affine transform) to a fixed-size input:

```python
class LearnedAffine(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.gamma = torch.ones(num_features)
        self.beta = torch.zeros(num_features)

    def forward(self, X):
        return self.gamma * X + self.beta
```

1. Identify the bug in this implementation that will prevent `gamma` and `beta` from being updated during training.
2. Show the corrected implementation.
3. After the fix, write a one-line check (using a built-in `nn.Module` method) that confirms the layer has exactly `2 * num_features` trainable scalar values.

## Expected Answer

1. **Bug:** `self.gamma` and `self.beta` are stored as plain `torch.Tensor` attributes, not as `nn.Parameter` objects. Plain tensors are not registered in the module's parameter list, so the optimizer will never receive gradients for them and they will not be updated during training.

2. **Corrected implementation:**
```python
class LearnedAffine(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

    def forward(self, X):
        return self.gamma * X + self.beta
```

3. **One-line check:**
```python
assert sum(p.numel() for p in layer.parameters()) == 2 * num_features
```
   Alternatively: `print(sum(p.numel() for p in layer.parameters()))` and confirm it prints `2 * num_features`.

## Detailed Explanation

This question highlights the distinction between plain tensors and registered parameters in `nn.Module`. Wrapping a tensor in `nn.Parameter` accomplishes two things:
- It sets `requires_grad=True` by default, enabling gradient computation.
- It registers the tensor with the module so that `model.parameters()` (and therefore the optimizer) can find it.

Forgetting `nn.Parameter` is a common silent bug: the forward pass runs without error, but the weights never change, which can look like a convergence problem rather than an implementation error.

## Estimated Time to Answer
6-8 minutes

## Related Concepts/Topics
- `nn.Parameter` vs plain tensors
- Parameter registration in `nn.Module`
- `model.parameters()` and optimizer integration
- Learned affine transforms (scale and shift)
- Diagnosing silent training bugs