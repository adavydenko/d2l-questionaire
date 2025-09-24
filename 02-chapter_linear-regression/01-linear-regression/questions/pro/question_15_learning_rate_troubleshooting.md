# Question 15: Learning Rate Troubleshooting

**Question Type**: Diagnostic Problem  
**Difficulty Level**: Medium  
**Learning Objective**: Diagnose and solve learning rate issues in gradient descent optimization  
**Estimated Time**: 6 minutes  
**Related Concepts**: Learning Rate, Gradient Descent, Optimization, Convergence

## Question:

You're training a linear regression model and observe these different loss curves during training:

**Scenario A:** Loss decreases steadily but very slowly (still decreasing after 10,000 epochs)
**Scenario B:** Loss oscillates wildly, sometimes increasing dramatically
**Scenario C:** Loss decreases quickly initially, then plateaus at a suboptimal value
**Scenario D:** Loss decreases smoothly and converges to a stable minimum

**For each scenario:**
1. Diagnose the likely learning rate issue
2. Suggest specific solutions
3. Explain the underlying cause

## Correct Answer:

**Scenario A: Learning Rate Too Small**

**Diagnosis:** 
- Convergence is too slow
- Model will eventually reach optimum but inefficiently
- "Baby steps" toward the minimum

**Solutions:**
- Increase learning rate (try 2x-10x current value)
- Use adaptive learning rate schedules (decay over time)
- Implement momentum-based optimizers (Adam, RMSprop)
- Consider learning rate warm-up strategies

**Underlying Cause:** Steps in parameter space are too small relative to the loss landscape gradient magnitude.

**Scenario B: Learning Rate Too Large**

**Diagnosis:**
- Overshooting the optimal parameters
- Loss may diverge to infinity
- "Bouncing" around the minimum without settling

**Solutions:**
- Decrease learning rate (try 0.1x-0.5x current value)
- Use gradient clipping to prevent extreme updates
- Implement learning rate scheduling (start high, decay)
- Check for proper feature scaling

**Underlying Cause:** Parameter updates are so large that they overshoot the minimum, causing instability.

**Scenario C: Learning Rate Initially Good, Then Problematic**

**Diagnosis:**
- Good early progress suggests appropriate initial learning rate
- Plateau indicates learning rate became too large for fine-tuning
- Common with fixed learning rate schedules

**Solutions:**
- Implement learning rate decay: η(t) = η₀ / (1 + decay_rate × t)
- Use step decay: reduce by factor every N epochs
- Try exponential decay: η(t) = η₀ × e^(-decay_rate × t)
- Consider cosine annealing schedules

**Underlying Cause:** As the model approaches the minimum, the same step size that worked initially becomes too aggressive for fine-tuning.

**Scenario D: Optimal Learning Rate**

**Diagnosis:**
- Ideal convergence behavior
- Smooth descent without oscillation
- Reaches minimum efficiently

**No changes needed** - this is the target behavior!

## Explanation:

**Learning Rate Selection Guidelines:**

**1. Initial Selection:**
- Start with η = 0.01-0.1 for most problems
- Use learning rate range test: try values from 1e-6 to 1e-1
- Monitor first few epochs for early signs

**2. Diagnostic Signs:**

| Problem | Loss Pattern | Action |
|---------|--------------|--------|
| Too small | Slow, steady decrease | Increase η |
| Too large | Oscillation, divergence | Decrease η |
| Good | Smooth convergence | Maintain η |

**3. Advanced Techniques:**

**Adaptive Methods:**
- **Adam**: Combines momentum with adaptive learning rates
- **RMSprop**: Adapts learning rate per parameter
- **AdaGrad**: Reduces learning rate for frequently updated parameters

**Scheduling Strategies:**
- **Step decay**: Reduce by factor every N epochs
- **Exponential decay**: Smooth exponential reduction
- **Cosine annealing**: Cyclical learning rate changes

**4. Implementation Tips:**

```python
# Learning rate scheduling example
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, step_size=30, gamma=0.1
)

# Monitor loss and adjust
if loss_plateau_detected:
    for param_group in optimizer.param_groups:
        param_group['lr'] *= 0.5
```

**5. Real-world Considerations:**
- Different layers may need different learning rates
- Batch size affects effective learning rate
- Feature scaling impacts optimal learning rate
- Problem complexity influences convergence speed

**Best Practice**: Start with a reasonable default, monitor training closely, and adjust based on observed behavior rather than guessing.
