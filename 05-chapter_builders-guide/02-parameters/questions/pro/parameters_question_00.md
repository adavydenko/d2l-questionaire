# Parameters - Question 0

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

## Question 0: Tied Weights and state_dict Behaviour

**Question Type**: Multiple Choice  
**Difficulty Level**: Synthesis/Analysis (Hard)  
**Learning Objective**: Predict how PyTorch represents shared (tied) parameters in a model's state dictionary and understand the implications for parameter counting  
**Estimated Time**: 8 minutes  
**Related Concepts**: Parameter sharing, state_dict, named_parameters, memory aliasing

**Question Text**:

Consider the following PyTorch model in which the encoder's embedding weight is tied to the decoder's output projection weight (a common technique in language models):

```python
import torch
import torch.nn as nn

class TiedModel(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.decoder   = nn.Linear(embed_dim, vocab_size, bias=False)
        # Tie weights: decoder weight is the same tensor as embedding weight
        self.decoder.weight = self.embedding.weight

    def forward(self, x):
        return self.decoder(self.embedding(x).float())

model = TiedModel(vocab_size=100, embed_dim=16)
sd = model.state_dict()
```

Which of the following statements correctly describes the contents and behaviour of `sd`? Select the single best answer from options A–D below.

**Answer Options**:

A) `sd` contains two separate keys — `"embedding.weight"` and `"decoder.weight"` — that store two independent copies of the weight tensor, so modifying one after `load_state_dict` will not affect the other.

B) `sd` contains two keys — `"embedding.weight"` and `"decoder.weight"` — that currently point to the same storage, so modifying `model.embedding.weight` in-place after the state dict is saved will also corrupt the saved values in `sd`.

C) `sd` contains only one key (`"embedding.weight"`), because PyTorch's `state_dict()` deduplicates tied parameters and omits the alias.

D) The assignment `self.decoder.weight = self.embedding.weight` raises an `AttributeError` at model construction time because `nn.Linear.weight` is a read-only `nn.Parameter`.

**Correct Answer**: B

**Detailed Explanation**:

`model.state_dict()` collects parameters by iterating over `named_parameters()` and `named_buffers()`. It does **not** deduplicate aliased tensors: both `"embedding.weight"` and `"decoder.weight"` appear as separate keys in `sd`, even though they reference the same underlying storage.

By default (when `keep_vars=False`, the default), `state_dict()` calls `.detach()` on each tensor — but `.detach()` returns a new tensor object that **shares the same storage** as the original. Therefore the two values in `sd` also share storage. Mutating `model.embedding.weight` in-place (e.g. `model.embedding.weight.data.fill_(0)`) would corrupt both `sd["embedding.weight"]` and `sd["decoder.weight"]` simultaneously.

Why the other options are wrong:

- **A** is wrong because `state_dict()` stores detached views, not deep-copied tensors. The two entries share storage rather than being independent copies.
- **C** is wrong because `state_dict()` does not deduplicate. Both keys appear, which is why loading a non-tied model's state dict into a tied model (or vice-versa) can silently break the weight sharing.
- **D** is wrong because `nn.Parameter` is a subclass of `torch.Tensor` and the weight attribute is a regular Python attribute on the module, not a read-only descriptor. Assigning a new `nn.Parameter` (or a tensor that is already an `nn.Parameter`) to `self.decoder.weight` is valid and is the standard idiom for tying weights in PyTorch.

**Key takeaway**: When using tied weights, be aware that `state_dict()` includes both keys. When saving and reloading checkpoints, re-apply the tying assignment after `load_state_dict()` to restore the shared-storage relationship; simply loading the state dict produces two independent tensors.

---
