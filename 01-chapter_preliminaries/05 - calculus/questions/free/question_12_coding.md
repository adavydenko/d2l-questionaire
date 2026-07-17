# Question 12: Coding - Diagnosing Gradient Flow in a Deep Polynomial Network

**Question Type:** Advanced Programming Exercise  
**Difficulty Level:** Hard  
**Learning Objective:** Diagnose and interpret gradient flow problems using calculus principles in a deep network with custom activations  
**Estimated Time:** 35 minutes

## Question:
A colleague built a deep network that uses a custom polynomial activation and claims it trains perfectly, but you observe that gradients in the early layers are vanishingly small after just a few epochs. Your task is to instrument the network, reproduce the problem, explain it using the chain rule, and propose a fix.

**Scenario:** The network stacks five `PolynomialLayer` modules (each applies $f(x) = ax^3 + bx^2 + cx + d$ element-wise with scalar learnable parameters shared across the layer) in sequence:

$$h_k = f_k(h_{k-1}), \quad k = 1, \ldots, 5, \quad h_0 = x$$

The parameters are initialized with $a = 0.1,\; b = 0.1,\; c = 0.1,\; d = 0.0$ in every layer.

### Part A: Implement the Network and Gradient Logger (10 points)

```python
import torch
import torch.nn as nn
import numpy as np

class PolynomialLayer(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Register a, b, c, d as nn.Parameter (scalar tensors).
        # Initialize: a=0.1, b=0.1, c=0.1, d=0.0
        pass

    def forward(self, x):
        # TODO: return a*x^3 + b*x^2 + c*x + d
        pass

class DeepPolyNet(nn.Module):
    def __init__(self, n_layers=5):
        super().__init__()
        # TODO: Create a nn.ModuleList of n_layers PolynomialLayer instances
        # followed by a single nn.Linear(1, 1) output layer.
        pass

    def forward(self, x):
        # TODO: Pass x through each PolynomialLayer in order, then the Linear layer.
        # Return the output AND a list of intermediate activations h_0..h_{n_layers}
        # (h_0 = x before any polynomial layer).
        pass

def log_gradient_norms(model):
    """
    Return a dict mapping parameter name -> gradient L2 norm.
    If a parameter has no gradient yet, record None.
    """
    # TODO: Iterate over model.named_parameters() and collect .grad.norm().item()
    pass
```

### Part B: Run One Training Step and Record Gradients (8 points)

```python
def single_training_step(net, x, y):
    """
    Perform exactly one forward + backward pass with MSE loss.
    Return:
      - loss value (float)
      - gradient norm dict from log_gradient_norms
      - list of per-layer activation L2 norms (one per layer output)
    """
    # TODO: zero_grad, forward, MSE loss, backward, collect gradient norms
    pass
```

After implementing, call `single_training_step` with:
```python
torch.manual_seed(0)
net = DeepPolyNet(n_layers=5)
x = torch.tensor([[0.5]])   # shape [1, 1]
y = torch.tensor([[1.0]])
loss, grad_norms, act_norms = single_training_step(net, x, y)
print("Gradient norms:", grad_norms)
print("Activation norms:", act_norms)
```

### Part C: Explain and Fix (7 points)

Using the chain rule, write out the symbolic expression for $\partial L / \partial d_1$ (gradient w.r.t. parameter $d$ in the **first** polynomial layer — chosen because its local derivative $\partial h_1 / \partial d_1 = 1$, so the expression isolates the chain-rule product) in terms of the intermediate activations $h_k$ and the parameters. Then:

1. Identify which factor in that expression causes the gradient to be small for the given initialization.
2. Propose **one concrete code change** (e.g., to the initialization or the polynomial form) that would make the gradient of the first layer comparable in magnitude to that of the last layer. Implement it and show the updated gradient norms.

```python
def fixed_single_training_step():
    # TODO: Apply your fix (modify initialization or layer definition),
    # then call single_training_step and print gradient norms.
    pass
```

## Correct Implementation:

### Part A Solution:
```python
class PolynomialLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(0.1))
        self.b = nn.Parameter(torch.tensor(0.1))
        self.c = nn.Parameter(torch.tensor(0.1))
        self.d = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return self.a * x**3 + self.b * x**2 + self.c * x + self.d

class DeepPolyNet(nn.Module):
    def __init__(self, n_layers=5):
        super().__init__()
        self.layers = nn.ModuleList([PolynomialLayer() for _ in range(n_layers)])
        self.out = nn.Linear(1, 1)

    def forward(self, x):
        activations = [x]
        h = x
        for layer in self.layers:
            h = layer(h)
            activations.append(h)
        return self.out(h), activations

def log_gradient_norms(model):
    norms = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            norms[name] = param.grad.norm().item()
        else:
            norms[name] = None
    return norms
```

### Part B Solution:
```python
def single_training_step(net, x, y):
    net.zero_grad()
    output, activations = net(x)
    loss = nn.MSELoss()(output, y)
    loss.backward()
    grad_norms = log_gradient_norms(net)
    act_norms = [h.detach().norm().item() for h in activations]
    return loss.item(), grad_norms, act_norms
```

### Expected Output (with `torch.manual_seed(0)`; values approximate):
```
Gradient norms (parameter d — local derivative is 1, so this isolates the chain product):
  layers.0.d: ~8.5e-7    (early layer — vanishing)
  layers.2.d: ~7.0e-5
  layers.4.d: ~6.9e-3    (late layer — about 10^4 times larger)
  out.bias:   ~0.93

Activation norms (h_0..h_5):
  0.5, 0.0875, 0.0096, 0.00097, 9.7e-5, 9.7e-6   (shrinking ~10x per layer)
```

**Note on `a` and `b`:** their gradients show the *opposite* layer pattern (e.g. `layers.0.a` ≈ 1e-7 but `layers.4.a` ≈ 6e-15). That is because $\partial f/\partial a = h^3$ and $\partial f/\partial b = h^2$, and the collapsing activations crush these local factors in late layers even harder than the chain product crushes early ones. Both are symptoms of the same gradient-flow pathology; `d` (and the input gradient) shows the classic "early layers vanish" signature cleanly.

### Part C Solution:

**Chain rule derivation:**

$$\frac{\partial L}{\partial d_1} = \frac{\partial L}{\partial h_5} \cdot \prod_{k=2}^{5} f_k'(h_{k-1})$$

where $f_k'(h) = 3a_k h^2 + 2b_k h + c_k$ (the local derivative $\partial h_1/\partial d_1 = 1$).

**Root cause:** With the given initialization ($a = b = c = 0.1$, $x = 0.5$), each factor $f'(h) \approx c = 0.1$ (since $h$ is small). The product of the four intervening factors is $\approx 0.1^4 = 10^{-4}$, so the first layer's gradient is about four orders of magnitude smaller than the last layer's ($8.5\cdot10^{-7}$ vs $6.9\cdot10^{-3}$ in the seeded run) — the **vanishing gradient** phenomenon, read directly off the chain-rule product.

**Fix (one option) — initialize $c = 1.0$ so the linear term keeps the derivative near 1:**

```python
def fixed_single_training_step():
    torch.manual_seed(0)

    class PolynomialLayerFixed(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Parameter(torch.tensor(0.1))
            self.b = nn.Parameter(torch.tensor(0.1))
            self.c = nn.Parameter(torch.tensor(1.0))  # changed from 0.1
            self.d = nn.Parameter(torch.tensor(0.0))

        def forward(self, x):
            return self.a * x**3 + self.b * x**2 + self.c * x + self.d

    class DeepPolyNetFixed(nn.Module):
        def __init__(self, n_layers=5):
            super().__init__()
            self.layers = nn.ModuleList([PolynomialLayerFixed() for _ in range(n_layers)])
            self.out = nn.Linear(1, 1)

        def forward(self, x):
            activations = [x]
            h = x
            for layer in self.layers:
                h = layer(h)
                activations.append(h)
            return self.out(h), activations

    net = DeepPolyNetFixed()
    x = torch.tensor([[0.5]])
    y = torch.tensor([[1.0]])
    loss, grad_norms, act_norms = single_training_step(net, x, y)
    print("Fixed gradient norms:", grad_norms)
    print("Fixed activation norms:", act_norms)
    # layers.0.a gradient is now comparable in magnitude to layers.4.a
```

## Discussion Points:

### Chain Rule and Vanishing Gradients (4 points)
- The gradient product over depth is the direct application of the chain rule for composite functions.
- When each local derivative is less than 1, the product shrinks exponentially with depth.
- This is precisely the vanishing gradient problem; its converse (derivatives > 1) produces exploding gradients.

### Initialization Strategy (3 points)
- Setting the linear coefficient $c$ close to 1 ensures the derivative near the origin is $\approx 1$, keeping the gradient product stable.
- This mirrors the motivation behind identity shortcuts in ResNets and careful weight initialization schemes (e.g., Xavier/He).

### Practical Implications (3 points)
- Gradient logging (`log_gradient_norms`) is a standard debugging technique in deep learning.
- Inspecting per-layer gradient magnitudes quickly reveals whether information is flowing or dying out.
- Understanding the chain rule analytically guides both architectural and initialization choices.

## Related Concepts:
- Chain rule for composite functions
- Vanishing and exploding gradients
- Parameter initialization strategies
- Gradient flow monitoring
- Computational graph depth effects

## Reference Material:
This exercise applies the chain rule from the calculus chapter to explain a concrete training failure, connecting symbolic differentiation directly to practical deep learning debugging.
