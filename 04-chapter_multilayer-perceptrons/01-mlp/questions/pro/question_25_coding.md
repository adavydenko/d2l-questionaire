# Question 25: Python Implementation - Activation Function Analysis

## Question Details
- **Question Number:** 25
- **Question Type:** Coding Exercise
- **Difficulty Level:** Basic to Medium (Coding)
- **Learning Objective:** Implement and analyze activation functions using PyTorch to understand their mathematical properties
- **Estimated Time:** 20 minutes

## Question Text
Implement a comprehensive activation function analysis tool using PyTorch. Your code should:

**Part A: Implementation (60% of score)**
1. Implement custom classes for ReLU, Sigmoid, Tanh, and Leaky ReLU activation functions
2. Create a function to plot activation functions and their derivatives
3. Implement a gradient flow analyzer that simulates backpropagation through multiple layers

**Part B: Analysis (40% of score)**
4. Generate plots comparing all activation functions
5. Analyze gradient magnitudes for a 5-layer network
6. Write a function that predicts which activation function would be best for different scenarios

**Starter code structure:**
```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

class CustomActivation(nn.Module):
    # Base class for custom activations
    pass

# Your implementation here
```

## Correct Answer

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Tuple, Dict

class CustomActivation(nn.Module):
    """Base class for custom activation functions"""
    def __init__(self, name: str):
        super().__init__()
        self.name = name
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
    
    def derivative(self, x: torch.Tensor) -> torch.Tensor:
        """Compute derivative of activation function"""
        raise NotImplementedError

class CustomReLU(CustomActivation):
    def __init__(self):
        super().__init__("ReLU")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, min=0)
    
    def derivative(self, x: torch.Tensor) -> torch.Tensor:
        return (x > 0).float()

class CustomSigmoid(CustomActivation):
    def __init__(self):
        super().__init__("Sigmoid")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 1 / (1 + torch.exp(-x))
    
    def derivative(self, x: torch.Tensor) -> torch.Tensor:
        sigmoid_x = self.forward(x)
        return sigmoid_x * (1 - sigmoid_x)

class CustomTanh(CustomActivation):
    def __init__(self):
        super().__init__("Tanh")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x)
    
    def derivative(self, x: torch.Tensor) -> torch.Tensor:
        tanh_x = self.forward(x)
        return 1 - tanh_x**2

class CustomLeakyReLU(CustomActivation):
    def __init__(self, alpha: float = 0.01):
        super().__init__(f"Leaky ReLU (α={alpha})")
        self.alpha = alpha
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.where(x > 0, x, self.alpha * x)
    
    def derivative(self, x: torch.Tensor) -> torch.Tensor:
        return torch.where(x > 0, 1.0, self.alpha)

def plot_activations_and_derivatives(activations: List[CustomActivation], 
                                   x_range: Tuple[float, float] = (-5, 5),
                                   figsize: Tuple[int, int] = (15, 10)):
    """
    Plot activation functions and their derivatives
    
    Args:
        activations: List of activation function objects
        x_range: Range of x values to plot
        figsize: Figure size for plots
    """
    x = torch.linspace(x_range[0], x_range[1], 1000)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Plot activation functions
    for activation in activations:
        y = activation(x)
        ax1.plot(x.numpy(), y.numpy(), label=activation.name, linewidth=2)
    
    ax1.set_title('Activation Functions', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Input (x)')
    ax1.set_ylabel('Output f(x)')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax1.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    
    # Plot derivatives
    for activation in activations:
        dy = activation.derivative(x)
        ax2.plot(x.numpy(), dy.numpy(), label=f"{activation.name} derivative", linewidth=2)
    
    ax2.set_title('Activation Function Derivatives', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Input (x)')
    ax2.set_ylabel("Derivative f'(x)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax2.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def analyze_gradient_flow(activation: CustomActivation, 
                         num_layers: int = 5,
                         input_range: Tuple[float, float] = (-3, 3)) -> Dict:
    """
    Simulate gradient flow through multiple layers
    
    Args:
        activation: Activation function to analyze
        num_layers: Number of layers to simulate
        input_range: Range of input values
    
    Returns:
        Dictionary with gradient analysis results
    """
    x = torch.linspace(input_range[0], input_range[1], 100)
    
    # Simulate forward pass through layers
    layer_outputs = [x]
    for i in range(num_layers):
        # Simple linear transformation + activation
        linear_output = layer_outputs[-1] * 0.8 + 0.1  # Simplified weight*input + bias
        activated_output = activation(linear_output)
        layer_outputs.append(activated_output)
    
    # Simulate gradient computation (chain rule)
    gradient_magnitudes = []
    current_grad = torch.ones_like(x)  # Start with gradient = 1 from loss
    
    # Backpropagate through layers
    for i in range(num_layers-1, -1, -1):
        layer_input = layer_outputs[i] * 0.8 + 0.1
        local_grad = activation.derivative(layer_input)
        current_grad = current_grad * local_grad * 0.8  # Chain rule
        gradient_magnitudes.append(current_grad.abs().mean().item())
    
    gradient_magnitudes.reverse()  # Reverse to get layer order
    
    return {
        'layer_gradients': gradient_magnitudes,
        'total_gradient_flow': gradient_magnitudes[0] / gradient_magnitudes[-1] if gradient_magnitudes[-1] > 0 else float('inf'),
        'vanishing_threshold': min(gradient_magnitudes) < 1e-6
    }

def compare_gradient_flows(activations: List[CustomActivation], 
                          num_layers: int = 5):
    """
    Compare gradient flow for different activation functions
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    results = {}
    for activation in activations:
        result = analyze_gradient_flow(activation, num_layers)
        results[activation.name] = result
        
        # Plot gradient magnitude by layer
        layers = list(range(1, num_layers + 1))
        ax1.plot(layers, result['layer_gradients'], 
                marker='o', label=activation.name, linewidth=2)
    
    ax1.set_title('Gradient Magnitude by Layer', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Layer Number')
    ax1.set_ylabel('Average Gradient Magnitude')
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot gradient flow comparison
    names = list(results.keys())
    flows = [results[name]['total_gradient_flow'] for name in names]
    
    bars = ax2.bar(names, flows, alpha=0.7)
    ax2.set_title('Total Gradient Flow (Layer 1 / Layer N)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Gradient Flow Ratio')
    ax2.set_yscale('log')
    ax2.tick_params(axis='x', rotation=45)
    
    # Color code bars based on performance
    for bar, flow in zip(bars, flows):
        if flow > 0.1:
            bar.set_color('green')
        elif flow > 0.01:
            bar.set_color('orange')
        else:
            bar.set_color('red')
    
    plt.tight_layout()
    plt.show()
    
    # Print analysis
    print("\nGradient Flow Analysis:")
    print("=" * 50)
    for name, result in results.items():
        status = "✓ Good" if result['total_gradient_flow'] > 0.1 else "⚠ Poor" if result['total_gradient_flow'] > 0.01 else "✗ Very Poor"
        print(f"{name:15}: Flow ratio = {result['total_gradient_flow']:.6f} {status}")
        if result['vanishing_threshold']:
            print(f"               Warning: Vanishing gradients detected!")

def activation_function_advisor(scenario: str) -> str:
    """
    Recommend activation function based on scenario
    
    Args:
        scenario: Description of the use case
    
    Returns:
        Recommendation with explanation
    """
    scenario_lower = scenario.lower()
    
    recommendations = {
        'deep network': {
            'function': 'ReLU or Leaky ReLU',
            'reason': 'Non-saturating gradients prevent vanishing gradient problem in deep networks'
        },
        'binary classification': {
            'function': 'Sigmoid (output layer)',
            'reason': 'Output range (0,1) naturally represents probabilities'
        },
        'regression': {
            'function': 'Linear (output layer), ReLU (hidden layers)',
            'reason': 'Unbounded output for continuous values, efficient hidden processing'
        },
        'small network': {
            'function': 'Tanh or Sigmoid',
            'reason': 'Saturating functions provide implicit regularization, acceptable for shallow networks'
        },
        'fast inference': {
            'function': 'ReLU',
            'reason': 'Computationally efficient (simple max operation)'
        },
        'dead neuron problem': {
            'function': 'Leaky ReLU or ELU',
            'reason': 'Allows small gradients for negative inputs, prevents neurons from dying'
        }
    }
    
    # Find matching scenarios
    matches = []
    for key, rec in recommendations.items():
        if key in scenario_lower:
            matches.append(f"Scenario: {key.title()}\nRecommendation: {rec['function']}\nReason: {rec['reason']}")
    
    if matches:
        return "\n\n".join(matches)
    else:
        return "No specific recommendation found. Consider ReLU as a general-purpose default for hidden layers."

# Main execution
if __name__ == "__main__":
    # Create activation functions
    activations = [
        CustomReLU(),
        CustomSigmoid(),
        CustomTanh(),
        CustomLeakyReLU(alpha=0.01)
    ]
    
    # Part A & B: Analysis and Plotting
    print("Activation Function Analysis")
    print("=" * 40)
    
    # Plot activation functions and derivatives
    plot_activations_and_derivatives(activations)
    
    # Analyze gradient flow
    compare_gradient_flows(activations, num_layers=5)
    
    # Test advisor function
    print("\nActivation Function Advisor:")
    print("=" * 40)
    
    scenarios = [
        "deep network with 10 layers",
        "binary classification output layer",
        "regression task",
        "experiencing dead neuron problem"
    ]
    
    for scenario in scenarios:
        print(f"\nQuery: {scenario}")
        print(activation_function_advisor(scenario))
        print("-" * 40)
```

## Detailed Explanation

**Implementation Quality Assessment:**

**Part A - Implementation (60 points):**

**Custom Activation Classes (20 points):**
- **Excellent (18-20):** All activation functions correctly implemented with proper inheritance, accurate mathematical formulations
- **Good (15-17):** Most functions correct, minor mathematical errors
- **Satisfactory (12-14):** Basic implementation with some errors
- **Poor (0-11):** Major errors or missing implementations

**Plotting Function (20 points):**
- **Excellent (18-20):** Comprehensive plotting with proper labels, legends, formatting
- **Good (15-17):** Good plots with minor formatting issues
- **Satisfactory (12-14):** Basic plots that convey information
- **Poor (0-11):** Poor or missing visualizations

**Gradient Flow Analyzer (20 points):**
- **Excellent (18-20):** Accurate simulation of backpropagation, proper chain rule application
- **Good (15-17):** Generally correct with minor issues
- **Satisfactory (12-14):** Basic implementation with some conceptual errors
- **Poor (0-11):** Major errors in gradient computation

**Part B - Analysis (40 points):**

**Gradient Flow Analysis (20 points):**
- **Excellent (18-20):** Insightful analysis of vanishing gradients, clear comparisons
- **Good (15-17):** Good analysis with minor gaps
- **Satisfactory (12-14):** Basic analysis of results
- **Poor (0-11):** Superficial or incorrect analysis

**Activation Function Advisor (20 points):**
- **Excellent (18-20):** Comprehensive recommendations based on solid understanding
- **Good (15-17):** Good recommendations with minor gaps
- **Satisfactory (12-14):** Basic recommendations
- **Poor (0-11):** Poor or incorrect recommendations

**Key Learning Outcomes:**

**Technical Skills:**
- PyTorch tensor operations
- Custom nn.Module implementation
- Gradient computation understanding
- Data visualization

**Conceptual Understanding:**
- Activation function properties
- Vanishing gradient problem
- Chain rule application
- Practical activation function selection

**Analysis Skills:**
- Interpreting gradient flow data
- Comparing activation function performance
- Making evidence-based recommendations

## Related Concepts
- PyTorch programming
- Automatic differentiation
- Gradient computation
- Data visualization
- Software engineering practices

## References
Section 5.1.2 (Activation Functions)