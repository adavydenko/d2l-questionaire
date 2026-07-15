# Question 2: Basic Concepts

**Question Type:** True/False  
**Difficulty Level:** Easy  
**Learning Objective:** Test understanding of parameter management in custom layers

## Question Text

True or False: Deep learning frameworks automatically handle parameter initialization, access, sharing, saving, and loading for custom layers with learnable parameters — but only when those parameters are properly registered via `nn.Parameter()`. A raw tensor stored as an attribute (e.g., `self.w = torch.randn(...)`) will NOT be tracked for gradients or serialization.

## Correct Answer
**True**

## Answer Explanation

**Correct (True):** Frameworks provide built-in functions for parameter management (access, initialization, sharing, saving, and loading), so developers do not need to implement custom serialization — provided that learnable tensors are wrapped in `nn.Parameter()`. Wrapping a tensor with `nn.Parameter()` registers it with the module so that PyTorch knows to track gradients and include it in `state_dict()` serialization.

A raw tensor stored as a plain attribute is NOT automatically tracked:

```python
# Tracked — appears in state_dict(), receives gradients
self.w = nn.Parameter(torch.randn(in_features, out_features))

# NOT tracked — invisible to the optimizer and state_dict()
self.w = torch.randn(in_features, out_features)
```

This built-in parameter management (contingent on correct `nn.Parameter()` wrapping) includes:
- **Initialization:** Automatic parameter initialization using various strategies
- **Access:** Easy access to parameters via `.parameters()` / `.named_parameters()`
- **Sharing:** Ability to share parameters across different parts of a model
- **Saving/Loading:** Automatic serialization and deserialization via `state_dict()` / `load_state_dict()`

## Estimated Time to Answer
1-2 minutes

## Related Concepts/Topics
- Parameter management in deep learning
- Model serialization and deserialization
- Framework built-in functionalities
- Learnable parameters (weights and biases)
- Model persistence and checkpointing