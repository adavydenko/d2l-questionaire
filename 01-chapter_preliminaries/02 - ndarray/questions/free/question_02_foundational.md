# Question 2: Tensor Creation — Predict the Output

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Students can predict the output and shape of basic tensor creation expressions  
**Estimated Time:** 3 minutes  

## Question Text

A student runs the following PyTorch snippet:

```python
import torch
a = torch.arange(6).reshape(2, 3)
b = torch.zeros_like(a)
c = torch.ones(2, 1)
print(a.shape, b.shape, c.shape)
print(b.sum(), c.sum())
```

What does the code print?

A) `torch.Size([2, 3]) torch.Size([2, 3]) torch.Size([2, 1])` / `tensor(0) tensor(2.)`  
B) `torch.Size([6]) torch.Size([6]) torch.Size([2, 1])` / `tensor(0) tensor(2.)`  
C) `torch.Size([2, 3]) torch.Size([2, 3]) torch.Size([2, 1])` / `tensor(0) tensor(6.)`  
D) An error is raised because `zeros_like` is not a valid function  

## Answer Options
- **Correct Answer:** A) `torch.Size([2, 3]) torch.Size([2, 3]) torch.Size([2, 1])` / `tensor(0) tensor(2.)`

## Detailed Explanation

**Step-by-step trace:**

1. `torch.arange(6)` produces `[0, 1, 2, 3, 4, 5]`; `.reshape(2, 3)` gives a (2, 3) tensor `a`.
2. `torch.zeros_like(a)` creates a tensor of all zeros with **the same shape as `a`**, so shape (2, 3) and `b.sum()` = 0.
3. `torch.ones(2, 1)` creates a (2, 1) tensor of all ones; `c.sum()` = 2 (two ones).

**Why other options are wrong:**
- **B)** `reshape(2, 3)` is applied before `zeros_like`, so the shape is (2, 3), not (6,).
- **C)** `c` has shape (2, 1) with 2 elements each equal to 1, so `c.sum()` = 2, not 6.
- **D)** `zeros_like` is a standard function that creates a zero tensor matching the input's shape and dtype.

## Related Concepts/Topics
- Tensor creation functions (`arange`, `zeros`, `zeros_like`, `ones`)
- Shape preservation with `*_like` helpers
- Interpreting `.sum()` on constant tensors
- Distinguishing shape from number of elements

## References
Section 2.1.1 "Getting Started" - Tensor creation methods