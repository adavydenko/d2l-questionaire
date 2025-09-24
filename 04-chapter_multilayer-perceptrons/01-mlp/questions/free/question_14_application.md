# Question 14: Parameter Initialization and Training Dynamics

**Question Type:** Practical Problem-solving  
**Difficulty Level:** Medium  
**Learning Objective:** Test understanding of training considerations and practical implementation issues

## Question

You are implementing an MLP from scratch and need to make several design decisions. Your network architecture is:

```
Input(784) → Hidden₁(512) → Hidden₂(256) → Hidden₃(128) → Output(10)
```

**Part A:** How would you initialize the weights for each layer? Provide the mathematical rationale.

**Part B:** During training, you notice the following issues. Diagnose each problem and propose solutions:

1. **Issue 1:** Loss starts high and decreases very slowly
2. **Issue 2:** 40% of neurons in hidden layers output exactly 0 throughout training  
3. **Issue 3:** Gradients in the first hidden layer are 1000x smaller than in the last hidden layer

**Part C:** Explain how you would monitor training to detect these issues early.

## Expected Answer

**Part A - Weight Initialization:**

**Recommended: He Initialization (for ReLU activations)**

**Mathematical Rationale:**

For each layer with n_in input connections:
```python
weights = np.random.normal(0, sqrt(2/n_in), size=(n_in, n_out))
biases = np.zeros(n_out)  # Initialize biases to zero
```

**Why He Initialization:**
1. **Maintains activation variance:** Ensures activations don't shrink or explode
2. **Accounts for ReLU:** Factor of 2 compensates for ReLU setting half the activations to 0
3. **Layer-specific scaling:** Each layer gets appropriate scaling based on its input size

**Mathematical derivation:**
- For ReLU: Var(output) = 0.5 × Var(input) × n_in × Var(weight)
- To maintain Var(output) = Var(input): Var(weight) = 2/n_in
- Standard deviation: sqrt(2/n_in)

**Specific initialization for each layer:**
```python
# Layer 1: 784 → 512
W1 = np.random.normal(0, sqrt(2/784), (784, 512))

# Layer 2: 512 → 256  
W2 = np.random.normal(0, sqrt(2/512), (512, 256))

# Layer 3: 256 → 128
W3 = np.random.normal(0, sqrt(2/256), (256, 128))

# Output: 128 → 10
W4 = np.random.normal(0, sqrt(2/128), (128, 10))
```

**Part B - Problem Diagnosis and Solutions:**

**Issue 1: Loss decreases very slowly**

*Diagnosis:*
- Learning rate too small
- Poor weight initialization
- Unsuitable activation functions
- Gradient vanishing

*Solutions:*
```python
# 1. Increase learning rate
learning_rate = 0.01  # Try 0.001, 0.01, 0.1

# 2. Use adaptive optimizers
optimizer = Adam(lr=0.001)  # or AdaGrad, RMSprop

# 3. Learning rate scheduling
lr_schedule = ExponentialDecay(initial_lr=0.01, decay_rate=0.9)

# 4. Batch normalization
def batch_norm_layer(x):
    return (x - mean(x)) / (std(x) + epsilon)
```

**Issue 2: 40% of neurons output exactly 0**

*Diagnosis:*
- Dead ReLU problem
- Poor initialization causing negative inputs
- Learning rate too high

*Solutions:*
```python
# 1. Use Leaky ReLU instead of ReLU
def leaky_relu(x, alpha=0.01):
    return np.maximum(alpha * x, x)

# 2. Lower learning rate
learning_rate = 0.001  # Reduce from higher value

# 3. Better initialization (He initialization as above)

# 4. Monitor and reset dead neurons
def reset_dead_neurons(weights, threshold=0.01):
    # Reset weights for neurons that haven't activated recently
    pass
```

**Issue 3: Gradient magnitude disparity (1000x difference)**

*Diagnosis:*
- Vanishing gradient problem
- Poor activation function choice
- Network too deep without proper techniques

*Solutions:*
```python
# 1. Residual connections
def residual_block(x, layer):
    return layer(x) + x  # Skip connection

# 2. Gradient clipping
def clip_gradients(gradients, max_norm=1.0):
    total_norm = sqrt(sum(grad**2 for grad in gradients))
    if total_norm > max_norm:
        gradients = [grad * max_norm / total_norm for grad in gradients]
    return gradients

# 3. Batch normalization between layers
# 4. Different learning rates per layer
layer_lrs = [0.01, 0.005, 0.001, 0.0005]  # Higher for earlier layers
```

**Part C - Training Monitoring:**

**Metrics to Track:**

```python
# 1. Activation statistics per layer
def monitor_activations(activations):
    stats = {
        'mean': np.mean(activations),
        'std': np.std(activations),
        'zero_fraction': np.mean(activations == 0),
        'max': np.max(activations),
        'min': np.min(activations)
    }
    return stats

# 2. Gradient statistics per layer
def monitor_gradients(gradients):
    stats = {
        'norm': np.linalg.norm(gradients),
        'mean': np.mean(gradients),
        'std': np.std(gradients),
        'max': np.max(gradients),
        'min': np.min(gradients)
    }
    return stats

# 3. Weight statistics
def monitor_weights(weights):
    stats = {
        'norm': np.linalg.norm(weights),
        'mean': np.mean(weights),
        'std': np.std(weights)
    }
    return stats
```

**Early Warning Signs:**
- **Dead neurons:** Zero fraction > 50% in any layer
- **Vanishing gradients:** Gradient norm < 1e-6 in early layers
- **Exploding gradients:** Gradient norm > 100
- **Poor convergence:** Loss plateau for > 50 epochs
- **Activation saturation:** 95% of activations at extremes

**Visualization Tools:**
```python
# Plot activation distributions
plt.hist(activations.flatten(), bins=50)
plt.title('Activation Distribution - Layer X')

# Plot gradient norms by layer
plt.plot(layer_gradient_norms)
plt.yscale('log')
plt.title('Gradient Norms by Layer')

# Plot learning curves
plt.plot(train_losses, label='Train')
plt.plot(val_losses, label='Validation')
plt.legend()
```

## Related Concepts/Topics
- Weight initialization
- Training dynamics
- Dead neuron problem
- Gradient flow
- Training monitoring
- Optimization techniques

## Estimated Time to Answer
20-25 minutes

## Reference
Material discusses vanishing gradients and the importance of proper training techniques for deep networks