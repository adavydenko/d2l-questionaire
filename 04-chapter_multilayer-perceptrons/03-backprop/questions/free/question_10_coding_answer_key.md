# Question 10: Backpropagation Implementation Challenge — ANSWER KEY

**INSTRUCTOR USE ONLY. Do not distribute to students.**

## Part A: Fixed Forward Propagation

```python
def forward(self, x):
    """Fixed forward propagation"""
    batch_size = x.shape[0]

    # FIX 1: Correct matrix multiplication
    z = torch.mm(x, self.W1.t())  # x @ W1.T for proper dimensions

    # FIX 2: Use ReLU activation
    h = F.relu(z)

    # FIX 3: Correct output computation
    o = torch.mm(h, self.W2.t())  # h @ W2.T

    # Store for backward pass
    self.cache['x'] = x
    self.cache['z'] = z
    self.cache['h'] = h
    self.cache['o'] = o

    return o
```

## Part B: Complete Backward Propagation

```python
def backward_manual(self, targets):
    """Complete manual backpropagation"""
    batch_size = targets.shape[0]

    # Get cached values
    x = self.cache['x']
    z = self.cache['z']
    h = self.cache['h']
    o = self.cache['o']

    # Step 1: Gradient of loss with respect to output
    do = torch.softmax(o, dim=1)
    do[range(batch_size), targets] -= 1
    do /= batch_size

    # Step 2: Gradient with respect to W2
    dW2 = torch.mm(do.t(), h) + self.reg_lambda * self.W2

    # Step 3: Gradient with respect to h
    dh = torch.mm(do, self.W2)

    # Step 4: Gradient with respect to z (ReLU derivative)
    dz = dh.clone()
    dz[z <= 0] = 0  # ReLU derivative: 1 if z > 0, else 0

    # Step 5: Gradient with respect to W1
    dW1 = torch.mm(dz.t(), x) + self.reg_lambda * self.W1

    return dW1, dW2
```

## Part C: L2 Regularization

```python
def compute_loss(self, outputs, targets):
    """Compute loss with L2 regularization"""
    # Cross-entropy loss
    loss_data = F.cross_entropy(outputs, targets)

    # Cache targets for use in gradient_check
    self.cache['targets'] = targets

    # L2 regularization: s = lambda/2 * (||W1||^2_F + ||W2||^2_F)
    reg_term = (self.reg_lambda / 2) * (
        torch.norm(self.W1, 'fro')**2 + torch.norm(self.W2, 'fro')**2
    )

    total_loss = loss_data + reg_term
    return total_loss, loss_data, reg_term
```

## Part D: Gradient Checking

Note: numerical gradient checking with float32 requires `torch.no_grad()` when
perturbing leaf tensors, and epsilon=1e-3 is the optimal step size for float32
weights of O(1) magnitude. The achievable relative error tolerance is ~1e-3
(not 1e-5 as for float64). The threshold in the return statement is updated
accordingly.

```python
def gradient_check(self, x, targets, epsilon=1e-3):
    """Numerical gradient checking"""

    def compute_numerical_gradient(param, epsilon):
        """Compute numerical gradient using finite differences.
        Uses torch.no_grad() to allow in-place perturbation of leaf tensors.
        """
        grad = torch.zeros_like(param)
        param_flat = param.view(-1)
        grad_flat = grad.view(-1)

        for i in range(param_flat.shape[0]):
            # Save original value
            old_value = param_flat[i].item()

            # Compute f(theta + epsilon)
            with torch.no_grad():
                param_flat[i] = old_value + epsilon
            outputs_plus = self.forward(self.cache['x'])
            loss_plus, _, _ = self.compute_loss(outputs_plus, self.cache['targets'])

            # Compute f(theta - epsilon)
            with torch.no_grad():
                param_flat[i] = old_value - epsilon
            outputs_minus = self.forward(self.cache['x'])
            loss_minus, _, _ = self.compute_loss(outputs_minus, self.cache['targets'])

            # Numerical gradient
            grad_flat[i] = (loss_plus - loss_minus) / (2 * epsilon)

            # Restore original value
            with torch.no_grad():
                param_flat[i] = old_value

        return grad

    # Get analytical gradients
    analytical_dW1, analytical_dW2 = self.backward_manual(targets)

    # Get numerical gradients
    numerical_dW1 = compute_numerical_gradient(self.W1, epsilon)
    numerical_dW2 = compute_numerical_gradient(self.W2, epsilon)

    # Compare gradients
    def relative_error(analytical, numerical):
        return torch.norm(analytical - numerical) / (torch.norm(analytical) + torch.norm(numerical))

    error_W1 = relative_error(analytical_dW1, numerical_dW1)
    error_W2 = relative_error(analytical_dW2, numerical_dW2)

    print(f"Gradient check results:")
    print(f"W1 relative error: {error_W1:.2e}")
    print(f"W2 relative error: {error_W2:.2e}")

    # float32 with epsilon=1e-3 achieves ~1e-3 relative error (not 1e-5)
    return error_W1 < 1e-3 and error_W2 < 1e-3
```

## Expected Output

```
Output shape: torch.Size([10, 3])
Total loss: 1.9774, Data loss: 1.8531, Reg loss: 0.1242
Gradient shapes - dW1: torch.Size([5, 4]), dW2: torch.Size([3, 5])
Gradient check passed: True
```

## Key Learning Points

1. **Implementation Details**: Understanding the mechanics of forward/backward propagation
2. **Debugging Skills**: Identifying and fixing common implementation errors
3. **Mathematical Translation**: Converting equations to working code
4. **Validation Methods**: Using numerical methods to verify analytical implementations

## Common Bugs Addressed

1. **Matrix Dimension Errors**: Incorrect multiplication order
2. **Activation Function Mistakes**: Wrong activation or missing derivatives
3. **Regularization Implementation**: Incorrect formula implementation
4. **Gradient Accumulation**: Missing or incorrect gradient computations

## Reference to Material

Directly implements equations 5.3.1 through 5.3.14 from the material, providing hands-on experience with the mathematical concepts.
