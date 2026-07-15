# Question 4: Application - Framework Comparison

## Question Details
- **Question Number:** 4
- **Question Type:** Short Answer
- **Difficulty Level:** Medium
- **Learning Objective:** Compare and contrast lazy initialization implementations across different frameworks
- **Estimated Time:** 5-7 minutes
- **Related Concepts:** Framework differences, parameter handling, initialization strategies

## Question

A researcher wants to implement the same neural network architecture in both PyTorch and JAX/Flax frameworks. The network has two hidden layers with 128 and 64 units respectively, followed by an output layer with 10 units. The input dimension is unknown at definition time.

**Part A (3 points):** Write working Python code (or clearly annotated pseudocode that uses the correct class/function names from each framework) for the network definition in both PyTorch and JAX/Flax, highlighting how each framework handles lazy initialization. You do not need to include import statements or a training loop, but the network definition and the call that triggers initialization must be present.

**Part B (2 points):** Explain the key philosophical difference between how PyTorch and JAX/Flax handle parameter initialization and state management. Two to four sentences are sufficient; no code is required for this part.

## Expected Answer

### Part A: Code Implementation

**PyTorch Implementation:**
```python
import torch
from torch import nn

# Lazy initialization - input dimension inferred automatically
net_pytorch = nn.Sequential(
    nn.LazyLinear(128),
    nn.ReLU(),
    nn.LazyLinear(64), 
    nn.ReLU(),
    nn.LazyLinear(10)
)

# Parameters initialized on first forward pass
X = torch.rand(32, 20)  # batch_size=32, input_dim=20
output = net_pytorch(X)
```

**JAX/Flax Implementation:**
```python
import jax
from flax import linen as nn
from jax import numpy as jnp

class MLP(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Dense(128)(x))
        x = nn.relu(nn.Dense(64)(x))
        return nn.Dense(10)(x)

# Manual initialization required
model = MLP()
key = jax.random.PRNGKey(0)
X_dummy = jnp.zeros((32, 20))  # Must provide dummy input
params = model.init(key, X_dummy)
```

### Part B: Philosophical Differences

**PyTorch Approach:**
- **Stateful**: The model object holds parameters as attributes
- **Implicit**: Lazy initialization happens automatically behind the scenes
- **Object-oriented**: Parameters are bound to the model instance
- **Convenience-focused**: Minimizes boilerplate code for common use cases

**JAX/Flax Approach:**
- **Stateless**: Model definition is separate from parameter storage
- **Explicit**: User must manually trigger initialization and manage parameters
- **Functional**: Clear separation between computation and state
- **Control-focused**: Provides fine-grained control over parameter management

## Scoring Rubric
- **Part A (3 points):** Correct syntax for both frameworks (1.5 points each)
- **Part B (2 points):** Clear explanation of stateful vs stateless paradigms and their implications

## Key Learning Points
1. Different frameworks implement lazy initialization with varying levels of automation
2. Understanding framework paradigms helps in choosing the right tool for specific use cases
3. Explicit vs implicit initialization each have trade-offs in terms of convenience and control
