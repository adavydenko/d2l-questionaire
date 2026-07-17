# HARNESS for: question_25_coding.md (same folder)
# QUESTION-SHA256: fd1984624a8459501b7e6fffcd56d3cc8f451d3fc4d481535d837bd1e6aad176
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 04-chapter_multilayer-perceptrons/01-mlp/questions/pro/question_25_coding.md
Question 25: Activation Function Analysis

Testable claims:
1. Code runs without errors
2. CustomReLU, CustomSigmoid, CustomTanh, CustomLeakyReLU work correctly
3. Derivative computations are mathematically correct
4. analyze_gradient_flow returns proper structure with 'layer_gradients', 'total_gradient_flow', 'vanishing_threshold'
5. compare_gradient_flows runs and prints gradient flow info
6. activation_function_advisor returns relevant recommendations for given scenarios
"""

import matplotlib
matplotlib.use('Agg')  # No display needed

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Tuple, Dict

# ===== Answer key code =====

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
    x = torch.linspace(x_range[0], x_range[1], 1000)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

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
    plt.savefig('/tmp/activations_plot.png')
    plt.close()

def analyze_gradient_flow(activation: CustomActivation,
                         num_layers: int = 5,
                         input_range: Tuple[float, float] = (-3, 3)) -> Dict:
    x = torch.linspace(input_range[0], input_range[1], 100)

    layer_outputs = [x]
    for i in range(num_layers):
        linear_output = layer_outputs[-1] * 0.8 + 0.1
        activated_output = activation(linear_output)
        layer_outputs.append(activated_output)

    gradient_magnitudes = []
    current_grad = torch.ones_like(x)

    for i in range(num_layers-1, -1, -1):
        layer_input = layer_outputs[i] * 0.8 + 0.1
        local_grad = activation.derivative(layer_input)
        current_grad = current_grad * local_grad * 0.8
        gradient_magnitudes.append(current_grad.abs().mean().item())

    gradient_magnitudes.reverse()

    return {
        'layer_gradients': gradient_magnitudes,
        'total_gradient_flow': gradient_magnitudes[0] / gradient_magnitudes[-1] if gradient_magnitudes[-1] > 0 else float('inf'),
        'vanishing_threshold': min(gradient_magnitudes) < 1e-6
    }

def compare_gradient_flows(activations: List[CustomActivation],
                          num_layers: int = 5):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    results = {}
    for activation in activations:
        result = analyze_gradient_flow(activation, num_layers)
        results[activation.name] = result

        layers = list(range(1, num_layers + 1))
        ax1.plot(layers, result['layer_gradients'],
                marker='o', label=activation.name, linewidth=2)

    ax1.set_title('Gradient Magnitude by Layer', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Layer Number')
    ax1.set_ylabel('Average Gradient Magnitude')
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    names = list(results.keys())
    flows = [results[name]['total_gradient_flow'] for name in names]

    bars = ax2.bar(names, flows, alpha=0.7)
    ax2.set_title('Total Gradient Flow (Layer 1 / Layer N)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Gradient Flow Ratio')
    ax2.set_yscale('log')
    ax2.tick_params(axis='x', rotation=45)

    for bar, flow in zip(bars, flows):
        if flow > 0.1:
            bar.set_color('green')
        elif flow > 0.01:
            bar.set_color('orange')
        else:
            bar.set_color('red')

    plt.tight_layout()
    plt.savefig('/tmp/gradient_flow_plot.png')
    plt.close()

    print("\nGradient Flow Analysis:")
    print("=" * 50)
    for name, result in results.items():
        status = "[GOOD]" if result['total_gradient_flow'] > 0.1 else "[CAUTION]" if result['total_gradient_flow'] > 0.01 else "[POOR]"
        print(f"{name:15}: Flow ratio = {result['total_gradient_flow']:.6f} {status}")
        if result['vanishing_threshold']:
            print(f"               Warning: Vanishing gradients detected!")

def activation_function_advisor(scenario: str) -> str:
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

    matches = []
    for key, rec in recommendations.items():
        if key in scenario_lower:
            matches.append(f"Scenario: {key.title()}\nRecommendation: {rec['function']}\nReason: {rec['reason']}")

    if matches:
        return "\n\n".join(matches)
    else:
        return "No specific recommendation found. Consider ReLU as a general-purpose default for hidden layers."


# ===== Verification section =====

print("=" * 60)
print("VERIFICATION HARNESS: Question 25 - Activation Function Analysis")
print("=" * 60)

# Create activation functions
activations = [
    CustomReLU(),
    CustomSigmoid(),
    CustomTanh(),
    CustomLeakyReLU(alpha=0.01)
]

# --- Claim 1: Activation functions compute correct values ---
print("\n--- Claim 1: Activation function correctness ---")

x_test = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])

relu = CustomReLU()
relu_out = relu(x_test)
print(f"ReLU(-2,-1,0,1,2):     {relu_out.tolist()}")
assert torch.allclose(relu_out, torch.tensor([0., 0., 0., 1., 2.])), "ReLU FAILED"
print("  -> ReLU: PASS")

sigmoid = CustomSigmoid()
sigmoid_out = sigmoid(x_test)
expected_sigmoid = torch.sigmoid(x_test)
print(f"Sigmoid(-2,-1,0,1,2):  {[f'{v:.4f}' for v in sigmoid_out.tolist()]}")
assert torch.allclose(sigmoid_out, expected_sigmoid, atol=1e-6), "Sigmoid FAILED"
print("  -> Sigmoid: PASS")

tanh = CustomTanh()
tanh_out = tanh(x_test)
expected_tanh = torch.tanh(x_test)
print(f"Tanh(-2,-1,0,1,2):     {[f'{v:.4f}' for v in tanh_out.tolist()]}")
assert torch.allclose(tanh_out, expected_tanh, atol=1e-6), "Tanh FAILED"
print("  -> Tanh: PASS")

leaky_relu = CustomLeakyReLU(alpha=0.01)
leaky_out = leaky_relu(x_test)
expected_leaky = torch.where(x_test > 0, x_test, 0.01 * x_test)
print(f"LeakyReLU(-2,-1,0,1,2): {leaky_out.tolist()}")
assert torch.allclose(leaky_out, expected_leaky, atol=1e-6), "LeakyReLU FAILED"
print("  -> LeakyReLU: PASS")

# --- Claim 2: Derivative computations are correct ---
print("\n--- Claim 2: Derivative correctness ---")

x_deriv = torch.tensor([-1.0, 0.5, 1.0])

relu_deriv = relu.derivative(x_deriv)
print(f"ReLU derivative at -1, 0.5, 1: {relu_deriv.tolist()}")
assert torch.allclose(relu_deriv, torch.tensor([0., 1., 1.])), "ReLU derivative FAILED"
print("  -> ReLU derivative: PASS")

sigmoid_deriv = sigmoid.derivative(x_deriv)
# sigmoid'(x) = sigma(x)*(1-sigma(x))
s = torch.sigmoid(x_deriv)
expected_sd = s * (1 - s)
print(f"Sigmoid derivative at -1, 0.5, 1: {[f'{v:.4f}' for v in sigmoid_deriv.tolist()]}")
assert torch.allclose(sigmoid_deriv, expected_sd, atol=1e-6), "Sigmoid derivative FAILED"
print("  -> Sigmoid derivative: PASS")

tanh_deriv = tanh.derivative(x_deriv)
# tanh'(x) = 1 - tanh^2(x)
expected_td = 1 - torch.tanh(x_deriv)**2
print(f"Tanh derivative at -1, 0.5, 1: {[f'{v:.4f}' for v in tanh_deriv.tolist()]}")
assert torch.allclose(tanh_deriv, expected_td, atol=1e-6), "Tanh derivative FAILED"
print("  -> Tanh derivative: PASS")

leaky_deriv = leaky_relu.derivative(x_deriv)
print(f"LeakyReLU derivative at -1, 0.5, 1: {leaky_deriv.tolist()}")
assert torch.allclose(leaky_deriv, torch.tensor([0.01, 1.0, 1.0])), "LeakyReLU derivative FAILED"
print("  -> LeakyReLU derivative: PASS")

# --- Claim 3: analyze_gradient_flow returns correct structure ---
print("\n--- Claim 3: analyze_gradient_flow structure ---")

for act in activations:
    result = analyze_gradient_flow(act, num_layers=5)
    assert 'layer_gradients' in result, f"Missing 'layer_gradients' for {act.name}"
    assert 'total_gradient_flow' in result, f"Missing 'total_gradient_flow' for {act.name}"
    assert 'vanishing_threshold' in result, f"Missing 'vanishing_threshold' for {act.name}"
    assert len(result['layer_gradients']) == 5, f"Expected 5 layer_gradients for {act.name}"
    assert isinstance(result['vanishing_threshold'], bool), f"vanishing_threshold should be bool for {act.name}"
    print(f"  {act.name}: layer_gradients count={len(result['layer_gradients'])}, "
          f"flow_ratio={result['total_gradient_flow']:.6f}, "
          f"vanishing={result['vanishing_threshold']}")

print("  -> Structure: PASS")

# --- Claim 4: plot_activations_and_derivatives runs without error ---
print("\n--- Claim 4: plot_activations_and_derivatives runs ---")
try:
    plot_activations_and_derivatives(activations)
    print("  -> Plot function: PASS (saved to /tmp/activations_plot.png)")
except Exception as e:
    print(f"  -> Plot function: FAIL: {e}")
    raise

# --- Claim 5: compare_gradient_flows runs and prints analysis ---
print("\n--- Claim 5: compare_gradient_flows runs ---")
try:
    compare_gradient_flows(activations, num_layers=5)
    print("  -> compare_gradient_flows: PASS (saved to /tmp/gradient_flow_plot.png)")
except Exception as e:
    print(f"  -> compare_gradient_flows: FAIL: {e}")
    raise

# --- Claim 6: activation_function_advisor returns correct recommendations ---
print("\n--- Claim 6: activation_function_advisor recommendations ---")

scenarios_expected = [
    ("deep network with 10 layers", "ReLU or Leaky ReLU"),
    ("binary classification output layer", "Sigmoid (output layer)"),
    ("regression task", "Linear (output layer), ReLU (hidden layers)"),
    ("experiencing dead neuron problem", "Leaky ReLU or ELU"),
]

for scenario, expected_function in scenarios_expected:
    result = activation_function_advisor(scenario)
    print(f"\nScenario: '{scenario}'")
    print(f"Result: {result}")
    assert expected_function in result, f"Expected '{expected_function}' in result for scenario '{scenario}'"
    print(f"  -> Contains '{expected_function}': PASS")

# Test fallback case
fallback = activation_function_advisor("unknown random scenario")
assert "No specific recommendation found" in fallback, "Fallback message FAILED"
print(f"\nFallback result: {fallback}")
print("  -> Fallback: PASS")

# --- Claim 7: Full main execution equivalent ---
print("\n--- Claim 7: Full execution (main equivalent) ---")
print("Activation Function Analysis")
print("=" * 40)

plot_activations_and_derivatives(activations)

compare_gradient_flows(activations, num_layers=5)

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

print("\n" + "=" * 60)
print("ALL CLAIMS VERIFIED SUCCESSFULLY")
print("=" * 60)
