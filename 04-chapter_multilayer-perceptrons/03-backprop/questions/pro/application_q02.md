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
- Hidden layer pre-activations: z_hidden = [σ⁻¹(0.6), σ⁻¹(0.4)] (only their sigmoid derivatives are needed)
- Output layer weights: W_output = [0.7, 0.3] (shape: 2×1, connecting the 2 hidden neurons to the single output neuron)
- Output layer bias: b_output = 0.0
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
σ'(z_hidden) = [0.6 × (1-0.6), 0.4 × (1-0.4)] = [0.24, 0.24]

W_output = [0.7, 0.3]  (2×1 column vector; W_output^T is a row [0.7, 0.3])

δ_hidden[0] = 0.7 × (-0.2) × 0.24 = -0.0336
δ_hidden[1] = 0.3 × (-0.2) × 0.24 = -0.0144
δ_hidden = [-0.0336, -0.0144]
```

**Step 4:** Compute gradients for hidden layer
```
∂L/∂W_hidden = δ_hidden^T * x^T   (outer product; shape 2×3)

Row 0: -0.0336 × [0.5, 0.2, 0.9] = [-0.01680, -0.00672, -0.03024]
Row 1: -0.0144 × [0.5, 0.2, 0.9] = [-0.00720, -0.00288, -0.01296]

∂L/∂b_hidden = δ_hidden = [-0.0336, -0.0144]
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