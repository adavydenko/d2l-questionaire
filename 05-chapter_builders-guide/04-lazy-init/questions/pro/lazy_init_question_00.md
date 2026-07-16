# Lazy Init - Question 0

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 0: Parameter Materialization and Gradient Flow (Hard)

**Question Type**: Multiple Choice  
**Difficulty Level**: Hard  
**Learning Objective**: Students will understand the internal mechanics of lazy initialization, specifically how uninitialized parameters behave with respect to gradient computation and when materialization occurs in PyTorch.  
**Estimated Time**: 8 minutes  

### Question Text

Consider the following PyTorch code:

```python
import torch
import torch.nn as nn

net = nn.Sequential(
    nn.LazyLinear(64),
    nn.ReLU(),
    nn.LazyLinear(10)
)

# Inspect state before any forward pass
first_layer = net[0]
print(type(first_layer.weight))       # Line A
print(first_layer.weight.shape)       # Line B

x = torch.randn(4, 20)
out = net(x)

print(type(first_layer.weight))       # Line C
print(first_layer.weight.shape)       # Line D
```

Which of the following correctly describes the output of Lines A, B, C, and D?

**A)**
- Line A: `<class 'torch.nn.parameter.Parameter'>`
- Line B: `torch.Size([64, 20])`
- Line C: `<class 'torch.nn.parameter.Parameter'>`
- Line D: `torch.Size([64, 20])`

**B)**
- Line A: `<class 'torch.nn.parameter.UninitializedParameter'>`
- Line B: raises `RuntimeError` because the shape is not yet known
- Line C: `<class 'torch.nn.parameter.Parameter'>`
- Line D: `torch.Size([64, 20])`

**C)**
- Line A: `<class 'torch.nn.parameter.UninitializedParameter'>`
- Line B: `torch.Size([64, 0])`
- Line C: `<class 'torch.nn.parameter.UninitializedParameter'>`
- Line D: `torch.Size([64, 20])`

**D)**
- Line A: `<class 'torch.nn.parameter.UninitializedParameter'>`
- Line B: `torch.Size([0])`
- Line C: `<class 'torch.nn.parameter.Parameter'>`
- Line D: `torch.Size([64, 20])`

### Correct Answer
**B)** Line A prints `UninitializedParameter`, Line B raises a `RuntimeError`, Line C prints `Parameter`, and Line D prints `torch.Size([64, 20])`.

### Detailed Explanation

**Before the forward pass (Lines A and B):**

`nn.LazyLinear` stores its weight as an `nn.UninitializedParameter` — a subclass of `nn.Parameter` that acts as a placeholder. At this point the input dimension is unknown, so the weight tensor has no valid shape. Calling `.shape` on an `UninitializedParameter` raises a `RuntimeError` (specifically something like `"Uninitialized parameters don't have a size until they are materialized"`), because the underlying storage has not been allocated yet.

**After the forward pass (Lines C and D):**

During the first call to `net(x)`, `LazyLinear` intercepts the input, reads `x.shape[-1]` (which is 20), creates a concrete weight tensor of shape `(out_features, in_features) = (64, 20)`, replaces the `UninitializedParameter` with a standard `nn.Parameter`, and applies Xavier uniform initialization. From this point on the layer behaves identically to a regular `nn.Linear(20, 64)`.

**Why the other options are wrong:**

- **A)** is wrong because before the forward pass the weight is *not* a plain `Parameter`; it is an `UninitializedParameter`, and its shape is not available.
- **C)** is wrong because after the forward pass the parameter *has* been materialized into a standard `Parameter`; it is no longer an `UninitializedParameter`.
- **D)** is wrong about Line B: the shape is not `torch.Size([0])`. `UninitializedParameter` does not expose a zero-size shape; accessing `.shape` before materialization raises an error.

**Key takeaway:** The transition from `UninitializedParameter` to `Parameter` happens exactly once — on the first forward pass — and is irreversible. After materialization the module is functionally equivalent to its non-lazy counterpart.

**Related Concepts**: `nn.UninitializedParameter`, parameter materialization, `nn.LazyLinear`, shape inference, forward pass mechanics

---
