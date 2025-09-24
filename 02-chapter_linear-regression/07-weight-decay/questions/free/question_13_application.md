# Question 13: Weight Decay in Different Optimizers

**Question Type**: Comparative Problem Solving  
**Difficulty Level**: Medium  
**Learning Objective**: Understand how weight decay interacts with different optimizers

## Question Text

You're training the same neural network with different optimizers, all using weight decay = 0.01:

**Setup A**: SGD with weight decay
```python
optimizer = torch.optim.SGD(params, lr=0.01, weight_decay=0.01)
```

**Setup B**: Adam with weight decay
```python
optimizer = torch.optim.Adam(params, lr=0.001, weight_decay=0.01)
```

**Setup C**: AdamW (Adam with decoupled weight decay)
```python
optimizer = torch.optim.AdamW(params, lr=0.001, weight_decay=0.01)
```

**Part A**: Explain why these three setups will produce different regularization effects despite using the same weight_decay value.

**Part B**: For each optimizer, describe when you would choose it over the others.

**Part C**: A team member suggests using L2 regularization in the loss function instead of optimizer weight decay. Compare this approach.

## Correct Answers

**Part A**: Different regularization effects explained:

**SGD with weight decay**:
- **True L2 regularization**: Weight decay is equivalent to adding λ‖w‖²/2 to loss
- **Direct implementation**: w ← (1-ηλ)w - η∇L
- **Predictable behavior**: Weight decay strength is exactly what you specify

**Adam with weight decay**:
- **L2 regularization + momentum**: Weight decay applied to gradients, then momentum/adaptive scaling applied
- **Interaction with adaptive scaling**: Adam's adaptive learning rates can amplify or diminish weight decay effect
- **Inconsistent regularization**: Effective regularization strength varies per parameter based on gradient history
- **Mathematical issue**: Not equivalent to true L2 regularization

**AdamW (Decoupled weight decay)**:
- **True weight decay**: Applied directly to parameters, separate from gradient-based updates
- **No interaction with momentum**: Weight decay happens independently of gradient statistics
- **Consistent regularization**: All parameters experience the same relative decay
- **Best of both worlds**: Adam's adaptive benefits + proper regularization

**Mathematical comparison**:

```
SGD:     w_t+1 = (1-ηλ)w_t - η∇L
Adam:    w_t+1 = w_t - η * m_t/(√v_t + ε) - ηλ w_t  # WRONG!
AdamW:   w_t+1 = (1-ηλ)w_t - η * m_t/(√v_t + ε)  # CORRECT!
```

**Part B**: When to choose each optimizer:

**Choose SGD with weight decay when**:
- **Simple problems**: Linear models, shallow networks
- **Well-understood domains**: Computer vision with established hyperparameters
- **Stable training**: Don't need adaptive learning rates
- **Interpretability**: Want predictable, well-understood regularization
- **Memory constraints**: SGD uses less memory than adaptive methods

**Choose Adam with weight decay when**:
- **Legacy code**: Existing codebase uses Adam with weight decay
- **Quick prototyping**: Need something that "just works" with minimal tuning
- **NOT recommended for new projects**: AdamW is almost always better

**Choose AdamW when**:
- **Deep networks**: Complex architectures benefit from adaptive learning rates
- **NLP tasks**: Transformer models typically use AdamW
- **Sparse gradients**: Natural language processing, recommendation systems
- **Different layer types**: Networks mixing conv layers, attention, etc.
- **Research projects**: State-of-the-art results often use AdamW
- **Fine-tuning**: Pre-trained model fine-tuning benefits from adaptive rates

**Part C**: L2 regularization in loss vs optimizer weight decay:

**L2 in loss function**:
```python
def loss_with_l2(outputs, targets, model, lambda_reg):
    ce_loss = F.cross_entropy(outputs, targets)
    l2_loss = lambda_reg * sum(p.pow(2.0).sum() for p in model.parameters())
    return ce_loss + l2_loss
```

**Comparison table**:

| Aspect | L2 in Loss | Optimizer Weight Decay |
|--------|------------|------------------------|
| **Computation** | More expensive | More efficient |
| **Memory** | Higher (computational graph) | Lower |
| **Flexibility** | High (custom penalties) | Limited to standard decay |
| **Framework optimization** | Less optimized | Highly optimized |
| **Gradient interaction** | Affects gradients | Depends on optimizer |
| **Debugging** | Easier to inspect | Harder to monitor |

**Recommendations**:
- **Production**: Use optimizer weight decay (AdamW)
- **Research/Custom**: Consider L2 in loss for unusual penalty structures
- **Education**: L2 in loss helps understand the mechanics

## Practical Implementation Example

```python
# Best practice: AdamW with proper hyperparameters
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,                    # Start with this
    weight_decay=1e-2,          # Typical range: 1e-4 to 1e-1
    betas=(0.9, 0.999),         # Default Adam betas
    eps=1e-8                    # Numerical stability
)

# With learning rate scheduling
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=num_epochs
)
```

## Performance Expectations

**Typical performance ranking**:
1. **AdamW**: Best overall performance
2. **SGD with momentum**: Good for well-tuned vision models
3. **Adam with weight decay**: Acceptable but suboptimal

**Convergence speed**:
- **AdamW**: Fastest convergence, most stable
- **SGD**: Slower but potentially better final performance
- **Adam**: Fast initial progress, may plateau

## Estimated Time
12-15 minutes

## Related Concepts
- Optimizer comparison
- Adaptive learning rates
- Momentum in optimization
- Decoupled weight decay
- Gradient scaling
- Production ML optimization
- Hyperparameter tuning