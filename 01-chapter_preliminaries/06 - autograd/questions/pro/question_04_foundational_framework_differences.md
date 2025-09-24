# Question 4: Framework Differences - Basic Understanding

## Question Details
- **Question Type**: Multiple Choice
- **Difficulty Level**: Easy (Foundational)
- **Learning Objective**: Students will identify basic differences in gradient handling between major deep learning frameworks
- **Estimated Time**: 4 minutes

## Question

Which of the following statements about gradient behavior in deep learning frameworks is CORRECT?

A) All frameworks handle gradient accumulation identically
B) PyTorch accumulates gradients by default, while MXNet resets gradients in new autograd.record() blocks
C) JAX requires no special handling for non-scalar outputs in gradient computation
D) TensorFlow cannot handle non-scalar gradient computations

## Answer

**Correct Answer**: B) PyTorch accumulates gradients by default, while MXNet resets gradients in new autograd.record() blocks

## Explanation

**Correct Answer (B)**: This accurately describes a key difference between PyTorch and MXNet:

**PyTorch**:
- Accumulates new gradients by adding them to existing `x.grad` values
- Requires explicit `x.grad.zero_()` to reset gradients
- This behavior can lead to unexpected results if not properly managed

**MXNet**:
- Automatically resets `x.grad` when starting a new `autograd.record()` block
- More predictable behavior for beginners
- Less prone to gradient accumulation errors

**Why other answers are incorrect**:
- **A)** Frameworks differ significantly in gradient accumulation behavior
- **C)** JAX's `grad` transform is defined only for scalar outputs; non-scalar outputs require explicit summation (e.g., `y.sum()`)
- **D)** TensorFlow handles non-scalar gradients by defaulting to the gradient of the sum of elements

## Related Concepts
- Gradient accumulation strategies
- Framework-specific autograd implementations
- Memory management in gradient computation
- Best practices for gradient handling

## Reference Material
Based on d2l.ai Chapter: Automatic Differentiation

---
*MiniMax Agent - Educational Content Creator*