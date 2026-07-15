# Question 10: Backpropagation Implementation Challenge

## Question Details
- **Question Number**: 10
- **Question Type**: Coding Exercise
- **Difficulty Level**: Mixed (Basic to Hard)
- **Learning Objective**: Test practical understanding of backpropagation implementation and debugging skills
- **Estimated Time**: 15 minutes
- **Related Concepts**: Forward/backward propagation implementation, gradient computation, debugging, PyTorch integration

## Question Text
You are given a partially implemented neural network class in Python with PyTorch. The implementation has several deliberate bugs and missing components related to forward and backward propagation.

**Your tasks:**

**Part A** (Basic): Fix the bugs in the forward propagation method
**Part B** (Medium): Complete the manual backward propagation implementation
**Part C** (Medium): Add L2 regularization to match the material's equations
**Part D** (Hard): Implement gradient checking to verify your implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SimpleMLPWithBackprop:
    def __init__(self, input_dim, hidden_dim, output_dim, reg_lambda=0.01):
        # Initialize weights randomly
        self.W1 = torch.randn(hidden_dim, input_dim, requires_grad=True) * 0.01
        self.W2 = torch.randn(output_dim, hidden_dim, requires_grad=True) * 0.01
        self.reg_lambda = reg_lambda
        
        # Store intermediate values for backprop
        self.cache = {}
    
    def forward(self, x):
        """Forward propagation with bugs to fix"""
        batch_size = x.shape[0]
        
        # Hidden layer computation - BUG 1: Incorrect matrix multiplication order
        z = torch.mm(self.W1, x.t())  # Should be x @ W1.t()
        
        # Activation function - BUG 2: Wrong activation applied
        h = torch.sigmoid(z)  # Should be ReLU for this exercise
        
        # Output layer - BUG 3: Missing transpose
        o = torch.mm(self.W2, h)  # Need to handle batch dimension correctly
        
        # Store for backward pass
        self.cache['x'] = x
        self.cache['z'] = z
        self.cache['h'] = h
        self.cache['o'] = o
        
        return o
    
    def compute_loss(self, outputs, targets):
        """Compute loss with L2 regularization"""
        # Cross-entropy loss for classification
        loss_data = F.cross_entropy(outputs, targets)
        
        # Cache targets for use in gradient_check
        self.cache['targets'] = targets
        
        # TODO: Add L2 regularization term according to material's equation 5.3.5
        # s = λ/2 * (||W1||²_F + ||W2||²_F)
        reg_term = 0  # COMPLETE THIS
        
        total_loss = loss_data + reg_term
        return total_loss, loss_data, reg_term
    
    def backward_manual(self, targets):
        """Manual backpropagation implementation"""
        batch_size = targets.shape[0]
        
        # Get cached values
        x = self.cache['x']
        z = self.cache['z']
        h = self.cache['h']
        o = self.cache['o']
        
        # TODO: Implement backward pass following the material's equations
        
        # Step 1: Gradient of loss with respect to output
        # For cross-entropy: dL/do = softmax(o) - one_hot(targets)
        do = torch.softmax(o, dim=1)
        do[range(batch_size), targets] -= 1
        do /= batch_size
        
        # Step 2: Gradient with respect to W2 (equation 5.3.11)
        # dJ/dW2 = dL/do @ h.T + λ * W2
        dW2 = None  # COMPLETE THIS
        
        # Step 3: Gradient with respect to h (equation 5.3.12)
        # dJ/dh = W2.T @ dL/do
        dh = None  # COMPLETE THIS
        
        # Step 4: Gradient with respect to z (equation 5.3.13)
        # dJ/dz = dJ/dh * relu_derivative(z)
        dz = None  # COMPLETE THIS (ReLU derivative: 1 if z > 0, else 0)
        
        # Step 5: Gradient with respect to W1 (equation 5.3.14)
        # dJ/dW1 = dJ/dz @ x + λ * W1
        dW1 = None  # COMPLETE THIS
        
        return dW1, dW2
    
    def gradient_check(self, x, targets, epsilon=1e-7):
        """Numerical gradient checking"""
        # TODO: Implement numerical gradient checking
        # Compare analytical gradients with numerical gradients
        
        def compute_numerical_gradient(param, epsilon):
            """Compute numerical gradient using finite differences"""
            grad = torch.zeros_like(param)
            
            # YOUR CODE HERE: Implement finite difference method
            # For each parameter, compute (f(θ+ε) - f(θ-ε)) / (2ε)
            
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
        
        # Gradients should match within 1e-7 for correct implementation
        return error_W1 < 1e-5 and error_W2 < 1e-5

# Test the implementation
if __name__ == "__main__":
    # Create simple test case
    torch.manual_seed(42)
    model = SimpleMLPWithBackprop(input_dim=4, hidden_dim=5, output_dim=3)
    
    # Sample data
    x = torch.randn(10, 4)
    targets = torch.randint(0, 3, (10,))
    
    # Test forward pass
    outputs = model.forward(x)
    print(f"Output shape: {outputs.shape}")
    
    # Test loss computation
    total_loss, data_loss, reg_loss = model.compute_loss(outputs, targets)
    print(f"Total loss: {total_loss:.4f}, Data loss: {data_loss:.4f}, Reg loss: {reg_loss:.4f}")
    
    # Test backward pass
    dW1, dW2 = model.backward_manual(targets)
    print(f"Gradient shapes - dW1: {dW1.shape}, dW2: {dW2.shape}")
    
    # Test gradient checking
    gradient_check_passed = model.gradient_check(x, targets)
    print(f"Gradient check passed: {gradient_check_passed}")
```

**What you need to run this program:**
```bash
# If needed: pip install torch
python backprop_exercise.py
```

## Notes

**Instructor:** The complete solution, expected output, and grading rubric are in `question_10_coding_answer_key.md`. Do not distribute that file to students.

### Reference to Material:
Directly implements equations 5.3.1 through 5.3.14 from the material, providing hands-on experience with the mathematical concepts.
