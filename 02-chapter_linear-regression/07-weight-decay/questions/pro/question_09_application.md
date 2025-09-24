# Question 9: Debugging Weight Decay Issues

## Question Details
- **Question Number:** 9
- **Question Type:** Problem Diagnosis and Solution
- **Difficulty Level:** Medium
- **Learning Objective:** Test ability to diagnose and solve practical weight decay implementation problems
- **Estimated Time:** 8 minutes

## Question

You are training a deep neural network for image classification. After implementing weight decay, you notice some unexpected behavior in your training curves. Below are three different scenarios with problematic training results. For each scenario, diagnose the likely issue and provide a solution.

**Scenario 1: Sudden Training Collapse**
- Initial epochs (1-5): Training loss decreases normally from 2.3 to 1.1
- Epochs 6-10: Training loss suddenly jumps to 5.8 and stays high
- Validation loss follows the same pattern
- Configuration: λ = 0.5, learning rate = 0.1, batch size = 32

**Scenario 2: No Learning Progress**
- All epochs (1-50): Training loss stuck at 2.31 (random baseline)
- Validation loss also stuck at 2.31
- Weights remain very small (max absolute value < 0.01) throughout training
- Configuration: λ = 10.0, learning rate = 0.001, batch size = 64

**Scenario 3: Unstable Loss Oscillations**
- Training loss oscillates wildly: 1.2 → 3.4 → 0.8 → 4.1 → 1.5...
- Validation loss shows similar erratic behavior
- Weight magnitudes fluctuate dramatically between updates
- Configuration: λ = 0.01, learning rate = 1.0, batch size = 16

**For each scenario, provide:**
1. Diagnosis of the root cause
2. Specific solution with parameter recommendations
3. How to prevent this issue in future experiments
4. Additional monitoring you would implement

## Answer

**Scenario 1: Sudden Training Collapse**

**1. Diagnosis:**
- **Root cause**: Weight decay is too strong (λ = 0.5) combined with high learning rate (0.1)
- **Mechanism**: The decay term (1-ηλ) = (1-0.1×0.5) = 0.95 shrinks weights significantly each step
- **Compound effect**: After 5 epochs, weights become too small to provide useful gradients
- **Critical point**: Around epoch 6, the model loses its ability to fit even the training data
- **Death spiral**: Small weights → small gradients → ineffective learning → performance collapse

**2. Solution:**
```python
# Reduce weight decay significantly
optimizer = torch.optim.SGD(
    model.parameters(), 
    lr=0.01,  # Also reduce learning rate
    weight_decay=0.001  # Much smaller weight decay
)
```
- **Alternative approach**: Keep higher learning rate but use λ = 0.01-0.001
- **Gradual approach**: Start with λ = 0 and gradually increase

**3. Prevention strategies:**
- **Parameter validation**: Ensure (1-ηλ) > 0.9 as a safety check
- **Logarithmic search**: Use log-scale hyperparameter search for λ
- **Early monitoring**: Check weight magnitudes in first few epochs
- **Conservative defaults**: Start with smaller λ values (0.0001-0.01)

**4. Additional monitoring:**
- **Weight magnitude tracking**: Plot mean/std of weights per layer
- **Gradient norms**: Monitor gradient magnitudes to detect vanishing gradients
- **Effective learning rate**: Track (1-ηλ) factor
- **Layer-wise statistics**: Monitor each layer separately for early problem detection

**Scenario 2: No Learning Progress**

**1. Diagnosis:**
- **Root cause**: Extreme weight decay (λ = 10.0) prevents any meaningful learning
- **Over-regularization**: The penalty term dominates the loss function completely
- **Weight suppression**: Weights are constrained so strongly they cannot grow to useful magnitudes
- **Learning rate interaction**: Low learning rate (0.001) compounds the problem
- **Effective paralysis**: Model cannot deviate from near-zero initialization

**2. Solution:**
```python
# Drastically reduce weight decay
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,  # Increase learning rate
    weight_decay=0.01  # Reduce by factor of 1000
)
```
- **Alternative**: Start without weight decay (λ = 0) and add gradually
- **Curriculum approach**: Begin training without regularization, then introduce it

**3. Prevention strategies:**
- **Sanity checking**: Always test λ = 0 baseline first
- **Reasonable ranges**: Keep λ in typical ranges (0.0001-0.1)
- **Progressive regularization**: Start training without weight decay, then add it
- **Validation curves**: Monitor validation loss; if it doesn't improve, reduce λ

**4. Additional monitoring:**
- **Loss decomposition**: Track prediction loss vs. regularization penalty separately
- **Weight growth**: Monitor if weights can grow from initialization
- **Gradient-to-weight ratios**: Ensure gradients are large enough relative to current weights
- **Learning rate effectiveness**: Check if increasing LR helps escape over-regularization

**Scenario 3: Unstable Loss Oscillations**

**1. Diagnosis:**
- **Root cause**: Learning rate too high (1.0) causing unstable optimization
- **Weight decay interaction**: λ = 0.01 is reasonable, but high LR makes updates chaotic
- **Optimization instability**: Large steps overshoot optimal points repeatedly
- **Small batch size**: Batch size = 16 increases gradient noise
- **Compound instability**: High LR + noisy gradients + weight decay create chaotic dynamics

**2. Solution:**
```python
# Reduce learning rate significantly
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,  # Reduce by factor of 100
    weight_decay=0.01,  # Keep weight decay as is
    momentum=0.9  # Add momentum for stability
)
```
- **Batch size**: Increase to 64-128 for more stable gradients
- **Learning rate schedule**: Use exponential decay or cosine annealing

**3. Prevention strategies:**
- **Learning rate validation**: Always test multiple LR values (0.001, 0.01, 0.1)
- **Sufficient batch size**: Use batch sizes that provide stable gradient estimates
- **Momentum/Adam**: Use optimizers with momentum for stability
- **Gradient clipping**: Add gradient clipping as additional stabilization

**4. Additional monitoring:**
- **Loss smoothing**: Plot moving averages to see underlying trends
- **Gradient norms**: Track gradient magnitudes to detect instability
- **Parameter update magnitudes**: Monitor how much parameters change each step
- **Learning rate scheduling**: Implement adaptive learning rate reduction

## Related Concepts/Topics
- Hyperparameter interaction effects
- Optimization stability
- Gradient-based learning dynamics
- Learning rate scheduling
- Regularization strength tuning

## Reference
Based on content from "Dive into Deep Learning" Chapter 3.7: Weight Decay