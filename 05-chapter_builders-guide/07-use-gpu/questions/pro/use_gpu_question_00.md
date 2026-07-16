# Use Gpu - Question 0

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science
**Difficulty:** Pro (Synthesis/Analysis)

---

## Question Text

You are training a neural network in PyTorch on a machine with one GPU. Consider the following code snippet:

```python
import torch
import torch.nn as nn

model = nn.Linear(512, 256)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

x = torch.randn(32, 512)
y = model(x)
```

Assuming a GPU is available, what happens when `model(x)` is called, and what is the correct fix?

## Answer Options

A) The code runs successfully because PyTorch automatically moves input tensors to the same device as the model.

B) A `RuntimeError` is raised because `x` is on CPU while the model parameters are on GPU; the fix is to add `x = x.to(device)` before calling `model(x)`.

C) A `RuntimeError` is raised because `nn.Linear` does not support CUDA; the fix is to use a CUDA-compatible layer.

D) The code runs successfully because `torch.randn` always creates tensors on GPU when one is available.

## Correct Answer

**B**

## Detailed Explanation

When `model.to(device)` is called, all parameters and buffers of the model are moved to the GPU. However, `torch.randn(32, 512)` creates a tensor on the CPU by default, regardless of GPU availability. PyTorch does **not** automatically migrate input tensors to the model's device at inference time — all tensors involved in an operation must reside on the same device, or a `RuntimeError` is raised.

The correct fix is to explicitly move the input to the same device:

```python
x = torch.randn(32, 512).to(device)
# or equivalently:
x = torch.randn(32, 512, device=device)
y = model(x)
```

**Why the other options are wrong:**

- **A** is incorrect: PyTorch never silently moves tensors between devices. Silent cross-device copies would hide performance bugs and are by design disallowed.
- **C** is incorrect: `nn.Linear` fully supports CUDA; the error is about device mismatch, not layer compatibility.
- **D** is incorrect: `torch.randn` (and all tensor creation functions) default to CPU unless a `device` argument is explicitly supplied or the call is made inside a `torch.cuda.device` context.

**Key takeaway:** In PyTorch, the programmer is responsible for ensuring that all tensors and model parameters are on the same device before any computation. A common pattern is to define `device` early and pass it as an argument to every tensor creation call, or to call `.to(device)` on every input batch in the training/inference loop.
