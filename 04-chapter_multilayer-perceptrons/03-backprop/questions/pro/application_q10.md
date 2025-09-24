# Application Question 10: Batch Normalization Implementation

**Difficulty Level:** Medium  
**Learning Objective:** Apply batch normalization principles to improve training stability and convergence  
**Format:** Implementation Problem  
**Estimated Time:** 4 minutes

## Question

You are implementing batch normalization for a fully connected layer to improve training stability. Given a mini-batch of activations, implement the batch normalization forward and backward passes.

**Given Information:**
- Mini-batch activations: X = [[2, 4], [1, 3], [3, 5], [0, 2]] (shape: 4 × 2)
- Learned parameters: γ = [1.2, 0.8], β = [0.1, -0.2]
- Training mode (not inference)
- ε = 1e-5 for numerical stability

**Task:** 
1. Implement the forward pass of batch normalization
2. Show the computation steps for mean, variance, normalization, and scaling
3. Explain how this affects gradient flow during backpropagation

## Answer

**Forward Pass Implementation:**

**Step 1: Compute batch statistics**
```
μ = mean(X, axis=0) = [1.5, 3.5]
σ² = var(X, axis=0) = [1.25, 1.25]
```

**Step 2: Normalize**
```
X_norm = (X - μ) / sqrt(σ² + ε)
X_norm = [[0.447, 0.447], [-0.447, -0.447], [1.342, 1.342], [-1.342, -1.342]]
```

**Step 3: Scale and shift**
```
Y = γ * X_norm + β
Y = [1.2, 0.8] * X_norm + [0.1, -0.2]
Y = [[0.636, 0.158], [-0.436, -0.558], [1.710, 0.874], [-1.510, -1.274]]
```

**Complete Implementation:**
```python
def batch_norm_forward(x, gamma, beta, eps=1e-5):
    # Compute batch statistics
    mu = np.mean(x, axis=0)
    var = np.var(x, axis=0)
    
    # Normalize
    x_norm = (x - mu) / np.sqrt(var + eps)
    
    # Scale and shift
    out = gamma * x_norm + beta
    
    # Cache for backward pass
    cache = (x, x_norm, mu, var, gamma, eps)
    
    return out, cache
```

**Backward Pass Impact:**
```python
def batch_norm_backward(dout, cache):
    x, x_norm, mu, var, gamma, eps = cache
    N = x.shape[0]
    
    # Gradients for scale and shift parameters
    dgamma = np.sum(dout * x_norm, axis=0)
    dbeta = np.sum(dout, axis=0)
    
    # Gradient for normalized input
    dx_norm = dout * gamma
    
    # Gradients through normalization
    dvar = np.sum(dx_norm * (x - mu) * -0.5 * (var + eps)**(-1.5), axis=0)
    dmu = np.sum(dx_norm * -1.0 / np.sqrt(var + eps), axis=0) + dvar * np.sum(-2.0 * (x - mu), axis=0) / N
    
    # Gradient for input
    dx = dx_norm / np.sqrt(var + eps) + dvar * 2.0 * (x - mu) / N + dmu / N
    
    return dx, dgamma, dbeta
```

## Explanation

**Benefits for Gradient Flow:**
1. **Reduces Internal Covariate Shift:** Normalizes input distributions to each layer
2. **Stabilizes Training:** Prevents activation values from becoming too large or small
3. **Enables Higher Learning Rates:** More stable gradients allow aggressive learning rates
4. **Acts as Regularization:** Slight noise from batch statistics prevents overfitting

**Implementation Notes:**
- Training mode: Use batch statistics
- Inference mode: Use running averages from training
- Learnable parameters γ and β allow network to recover original distribution if needed

## Related Concepts

- Internal covariate shift
- Training stability
- Gradient flow
- Normalization techniques