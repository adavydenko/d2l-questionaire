# Question 12: Regularization in Transfer Learning

**Question Type**: Scenario Application  
**Difficulty Level**: Medium  
**Learning Objective**: Apply weight decay strategies in transfer learning contexts

## Question Text

You're fine-tuning a pre-trained ResNet-50 model (trained on ImageNet) for a medical image classification task with only 1,000 labeled examples. The model has:

- **Backbone**: Pre-trained convolutional layers (23M parameters)
- **Classifier head**: New fully connected layers (2M parameters)
- **Dataset**: Medical X-rays (very different from ImageNet)

Your initial approach applies the same weight decay (1e-4) to all parameters, but results are suboptimal.

**Part A**: Design a better weight decay strategy for this transfer learning scenario.

**Part B**: Justify your choices based on transfer learning principles.

**Part C**: How would you adapt your strategy if you had 100,000 labeled examples instead?

## Correct Answers

**Part A**: Differentiated weight decay strategy:

```python
# Recommended approach
optimizer = torch.optim.AdamW([
    # Pre-trained backbone: light regularization
    {
        'params': model.backbone.parameters(),
        'weight_decay': 1e-5,  # 10x smaller
        'lr': 1e-5            # Also use smaller learning rate
    },
    # New classifier head: stronger regularization  
    {
        'params': model.classifier.parameters(),
        'weight_decay': 1e-3,  # 10x larger
        'lr': 1e-3            # Higher learning rate for new layers
    }
], lr=1e-4)
```

**Part B**: Justification based on transfer learning principles:

**Pre-trained layers (lighter regularization)**:
1. **Valuable representations**: Pre-trained features contain valuable general representations
2. **Avoid catastrophic forgetting**: Heavy regularization might erase useful pre-trained knowledge
3. **Feature hierarchy**: Lower layers contain universal features (edges, textures) applicable across domains
4. **Already regularized**: Original training on ImageNet provides implicit regularization

**New classifier layers (stronger regularization)**:
1. **Random initialization**: New layers start with random weights, more prone to overfitting
2. **Limited data**: Only 1,000 examples to learn task-specific patterns
3. **High capacity**: Fully connected layers have high capacity relative to available data
4. **Task-specific learning**: These layers must learn from scratch on new domain

**Alternative strategies to consider**:

**Layer-wise regularization**:
```python
# Different regularization by layer depth
for i, layer in enumerate(model.backbone.layers):
    decay = 1e-5 * (1.5 ** i)  # Increase regularization in deeper layers
```

**Gradual unfreezing with regularization**:
```python
# Phase 1: Train only classifier (high regularization)
# Phase 2: Unfreeze last backbone layer (medium regularization) 
# Phase 3: Unfreeze all (light regularization)
```

**Part C**: Strategy for 100,000 examples:

**Modified approach with more data**:
```python
optimizer = torch.optim.AdamW([
    # Pre-trained backbone: can use slightly more regularization
    {
        'params': model.backbone.parameters(),
        'weight_decay': 5e-5,  # Slightly higher than small data case
        'lr': 5e-5
    },
    # Classifier head: less aggressive regularization
    {
        'params': model.classifier.parameters(),
        'weight_decay': 1e-4,  # Much less than small data case
        'lr': 1e-3
    }
])
```

**Reasoning for more data**:
1. **Reduced overfitting risk**: More data means less need for aggressive regularization
2. **Better fine-tuning**: Can afford to modify pre-trained features more substantially
3. **Task adaptation**: More data allows better adaptation to new domain
4. **Balanced approach**: Still maintain some differentiation but less extreme

**Additional considerations with more data**:
- **Learning rate scheduling**: Can use more aggressive schedules
- **Data augmentation**: Less reliance on regularization, more on data diversity
- **Architecture modifications**: Might consider unfreezing more layers earlier

## Advanced Strategies

**Domain similarity analysis**:
```python
# Analyze similarity between ImageNet and medical images
# Adjust regularization based on domain gap
if domain_similarity > threshold:
    backbone_decay = 1e-6  # Very light for similar domains
else:
    backbone_decay = 1e-4  # Stronger for dissimilar domains
```

**Adaptive regularization**:
```python
# Monitor validation performance and adjust
if val_loss_plateau > 5_epochs:
    # Increase regularization to prevent overfitting
    increase_weight_decay(factor=1.5)
```

**Regularization scheduling**:
```python
# Start with strong regularization, reduce as training progresses
scheduler = LambdaLR(optimizer, 
    lambda epoch: max(0.1, 1.0 - epoch/total_epochs)
)
```

## Expected Performance Impact

**Small dataset (1,000 examples)**:
- **Differentiated strategy**: ~5-10% improvement over uniform regularization
- **Key benefit**: Better preservation of pre-trained knowledge

**Large dataset (100,000 examples)**:
- **Less dramatic difference**: ~2-3% improvement
- **Key benefit**: Faster convergence and more stable training

## Estimated Time
18-20 minutes

## Related Concepts
- Transfer learning
- Fine-tuning strategies
- Catastrophic forgetting
- Domain adaptation
- Layer-wise learning rates
- Medical image analysis
- Parameter-specific optimization
- Learning rate scheduling