# Application Question 2: Backpropagation Step-by-Step Application

**Difficulty Level:** Medium  
**Learning Objective:** Execute the backpropagation algorithm step-by-step for a given network architecture and loss function  
**Format:** Scenario-based Problem  
**Estimated Time:** 5 minutes

## Question

Consider a simple 2-layer neural network for binary classification:
- Input layer: 3 neurons
- Hidden layer: 2 neurons with Sigmoid activation
- Output layer: 1 neuron with Sigmoid activation
- Loss function: Binary cross-entropy

**Given Information:**
- True label: y = 1
- Network prediction: ŷ = 0.8
- Hidden layer outputs: a1 = [0.6, 0.4]
- Input: x = [0.5, 0.2, 0.9]

**Task:** Apply the backpropagation algorithm to compute the gradients for all weights and biases in the network. Show your work for each step of the backward pass.

## Answer

**Step 1:** Compute output layer error
```
δ_output = ∂L/∂z_output = ŷ - y = 0.8 - 1 = -0.2
```

**Step 2:** Compute gradients for output layer
```
∂L/∂W_output = δ_output * a1^T = -0.2 * [0.6, 0.4] = [-0.12, -0.08]
∂L/∂b_output = δ_output = -0.2
```

**Step 3:** Backpropagate error to hidden layer
```
δ_hidden = W_output^T * δ_output * σ'(z_hidden)
where σ'(z) = σ(z) * (1 - σ(z)) for sigmoid
σ'(z_hidden) = [0.6 * 0.4, 0.4 * 0.6] = [0.24, 0.24]
δ_hidden = W_output^T * (-0.2) * [0.24, 0.24]
```

**Step 4:** Compute gradients for hidden layer
```
∂L/∂W_hidden = δ_hidden * x^T
∂L/∂b_hidden = δ_hidden
```

## Explanation

Backpropagation applies the chain rule systematically:
1. **Start from loss:** Compute ∂L/∂ŷ based on the loss function
2. **Backward through activations:** Apply activation derivative
3. **Compute parameter gradients:** Use cached forward pass values
4. **Propagate errors:** Pass gradients to previous layers using weight matrices

## Related Concepts

- Chain rule
- Gradient computation
- Sigmoid derivative
- Binary cross-entropy loss