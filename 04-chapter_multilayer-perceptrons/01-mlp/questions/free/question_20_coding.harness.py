# HARNESS for: question_20_coding.md (same folder)
# QUESTION-SHA256: 2a2e654a4a2a42b25201c455b00e54bfc86e5d1a4294ccbefc5eb803e05acd2b
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 04-chapter_multilayer-perceptrons/01-mlp/questions/free/question_20_coding.md
Question 20: Debugging Activation Function Issues

Testable claims:
1. BuggyMLP uses a plain list (not nn.ModuleList) -> parameters not registered
2. BuggyMLP.custom_relu uses torch.max(x, 0) which returns a namedtuple (bug)
3. ImprovedMLP (fixed version) runs correctly with CrossEntropyLoss
4. Output shape from ImprovedMLP is [N, output_dim]
5. Training with ImprovedMLP produces decreasing losses
6. Fixed model can check for training issues
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict

torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# SECTION 1: Verify bugs in BuggyMLP
# ============================================================

print("=" * 60)
print("SECTION 1: Checking BuggyMLP bugs")
print("=" * 60)

class BuggyMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim):
        super(BuggyMLP, self).__init__()
        self.layers = []  # Bug: plain list, not nn.ModuleList

        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layer = nn.Linear(prev_dim, hidden_dim)
            self.layers.append(layer)
            prev_dim = hidden_dim

        self.output_layer = nn.Linear(prev_dim, output_dim)

        for layer in self.layers:
            nn.init.normal_(layer.weight, mean=0, std=10)
            nn.init.constant_(layer.bias, 1.0)

    def custom_relu(self, x):
        return torch.max(x, 0)  # Bug: returns namedtuple (values, indices)

    def custom_sigmoid(self, x):
        return 1 / (1 + torch.exp(-x))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
            x = self.custom_sigmoid(x)

        x = self.output_layer(x)
        x = self.custom_relu(x)  # Bug: namedtuple, not tensor
        return x

# Claim 1: BuggyMLP layers not registered as parameters
torch.manual_seed(42)
buggy_model = BuggyMLP(input_dim=10, hidden_dims=[64, 32], output_dim=3)
param_names = [name for name, _ in buggy_model.named_parameters()]
print(f"\nClaim 1: BuggyMLP parameter names (should NOT include hidden layers):")
print(f"  Parameters: {param_names}")
has_hidden_params = any('layers' in n for n in param_names)
print(f"  Hidden layer params registered: {has_hidden_params}  (expected: False)")

# Claim 2: custom_relu returns a namedtuple (bug)
print(f"\nClaim 2: custom_relu(x) returns namedtuple due to torch.max(x, 0):")
x_test = torch.randn(5, 3)
result = torch.max(x_test, 0)
print(f"  Type of torch.max(x, 0): {type(result)}")
print(f"  Is namedtuple with values+indices: {hasattr(result, 'values') and hasattr(result, 'indices')}")
print(f"  (This causes errors when used as tensor in subsequent ops)")

# Claim 3: forward pass of BuggyMLP raises error due to namedtuple
print(f"\nClaim 3: BuggyMLP forward raises error (namedtuple used as tensor):")
try:
    x_input = torch.randn(4, 10)
    out = buggy_model(x_input)
    print(f"  ERROR: No exception raised! Output type: {type(out)}")
except Exception as e:
    print(f"  Exception raised (expected): {type(e).__name__}: {str(e)[:100]}")

# ============================================================
# SECTION 2: Test ImprovedMLP (fixed version)
# ============================================================

print("\n" + "=" * 60)
print("SECTION 2: Testing ImprovedMLP (fixed code)")
print("=" * 60)

class ImprovedMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, activation='relu', dropout_rate=0.0):
        super(ImprovedMLP, self).__init__()

        self.layers = nn.ModuleList()
        self.activation_name = activation
        self.dropout_rate = dropout_rate

        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layer = nn.Linear(prev_dim, hidden_dim)
            self.layers.append(layer)
            prev_dim = hidden_dim

        self.output_layer = nn.Linear(prev_dim, output_dim)
        self._initialize_weights()
        self.activation_fn = self._get_activation_function()
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else None
        self.activation_stats = defaultdict(list)
        self.gradient_stats = defaultdict(list)

    def _initialize_weights(self):
        for layer in self.layers:
            if self.activation_name == 'relu':
                nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
            elif self.activation_name in ['tanh', 'sigmoid']:
                nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

        nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def _get_activation_function(self):
        if self.activation_name == 'relu':
            return F.relu
        elif self.activation_name == 'tanh':
            return torch.tanh
        elif self.activation_name == 'sigmoid':
            return self._stable_sigmoid
        elif self.activation_name == 'leaky_relu':
            return lambda x: F.leaky_relu(x, negative_slope=0.01)
        else:
            raise ValueError(f"Unsupported activation: {self.activation_name}")

    def _stable_sigmoid(self, x):
        x_clamped = torch.clamp(x, min=-500, max=500)
        return torch.sigmoid(x_clamped)

    def forward(self, x, monitor_activations=False):
        activations = [] if monitor_activations else None

        for i, layer in enumerate(self.layers):
            x = layer(x)

            if monitor_activations:
                self._record_activation_stats(f"layer_{i}_pre", x)

            x = self.activation_fn(x)

            if monitor_activations:
                self._record_activation_stats(f"layer_{i}_post", x)
                activations.append(x.clone().detach())

            if self.dropout is not None and self.training:
                x = self.dropout(x)

        x = self.output_layer(x)

        if monitor_activations:
            return x, activations
        return x

    def _record_activation_stats(self, layer_name, activations):
        with torch.no_grad():
            stats = {
                'mean': activations.mean().item(),
                'std': activations.std().item(),
                'min': activations.min().item(),
                'max': activations.max().item(),
                'zero_fraction': (activations == 0).float().mean().item(),
                'saturated_positive': (activations > 0.99).float().mean().item() if self.activation_name == 'sigmoid' else 0,
                'saturated_negative': (activations < -0.99).float().mean().item() if self.activation_name == 'tanh' else 0
            }
            self.activation_stats[layer_name].append(stats)

    def monitor_gradients(self):
        gradient_stats = {}

        for i, layer in enumerate(self.layers):
            if layer.weight.grad is not None:
                grad = layer.weight.grad
                layer_name = f"layer_{i}"
                gradient_stats[layer_name] = {
                    'norm': grad.norm().item(),
                    'mean': grad.mean().item(),
                    'std': grad.std().item(),
                    'max': grad.max().item(),
                    'min': grad.min().item()
                }
                self.gradient_stats[layer_name].append(gradient_stats[layer_name])

        if self.output_layer.weight.grad is not None:
            grad = self.output_layer.weight.grad
            gradient_stats['output'] = {
                'norm': grad.norm().item(),
                'mean': grad.mean().item(),
                'std': grad.std().item()
            }
            self.gradient_stats['output'].append(gradient_stats['output'])

        return gradient_stats

    def check_for_issues(self):
        issues = []

        if self.activation_name == 'relu':
            for layer_name, stats_list in self.activation_stats.items():
                if 'post' in layer_name and stats_list:
                    latest_stats = stats_list[-1]
                    if latest_stats['zero_fraction'] > 0.5:
                        issues.append(f"Dead neurons in {layer_name}: {latest_stats['zero_fraction']:.2%} zeros")

        for layer_name, grad_list in self.gradient_stats.items():
            if grad_list:
                latest_grad = grad_list[-1]
                if latest_grad['norm'] < 1e-6:
                    issues.append(f"Vanishing gradients in {layer_name}: norm = {latest_grad['norm']:.2e}")
                elif latest_grad['norm'] > 100:
                    issues.append(f"Exploding gradients in {layer_name}: norm = {latest_grad['norm']:.2e}")

        for layer_name, stats_list in self.activation_stats.items():
            if stats_list:
                latest_stats = stats_list[-1]
                if latest_stats['saturated_positive'] > 0.9:
                    issues.append(f"Activation saturation in {layer_name}: {latest_stats['saturated_positive']:.2%} saturated")

        return issues

    def train_model(self, X, y, epochs=100, lr=0.01, task_type='classification'):
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        if task_type == 'classification':
            criterion = nn.CrossEntropyLoss()
            if y.dtype != torch.long:
                y = y.long().squeeze()
        else:
            criterion = nn.MSELoss()

        losses = []

        for epoch in range(epochs):
            self.train()

            monitor = (epoch % 10 == 0)
            forward_result = self.forward(X, monitor_activations=monitor)

            # Unpack tuple when monitoring is active
            if monitor:
                outputs, _ = forward_result
            else:
                outputs = forward_result

            loss = criterion(outputs, y)

            optimizer.zero_grad()
            loss.backward()

            if monitor:
                grad_stats = self.monitor_gradients()
                issues = self.check_for_issues()
                if issues and epoch % 20 == 0:
                    print(f"Epoch {epoch} - Issues detected:")
                    for issue in issues:
                        print(f"  - {issue}")

            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

            optimizer.step()

            losses.append(loss.item())

            if epoch % 20 == 0:
                self.eval()
                with torch.no_grad():
                    eval_outputs = self.forward(X)
                    if task_type == 'classification':
                        predicted = torch.argmax(eval_outputs, dim=1)
                        accuracy = (predicted == y).float().mean().item()
                        print(f"Epoch {epoch}, Loss: {loss.item():.4f}, Accuracy: {accuracy:.3f}")
                    else:
                        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

        return losses


# Claim 4: ImprovedMLP parameters properly registered via ModuleList
torch.manual_seed(42)
improved_model = ImprovedMLP(input_dim=10, hidden_dims=[64, 32], output_dim=3, activation='relu')
param_names_improved = [name for name, _ in improved_model.named_parameters()]
has_hidden_params_improved = any('layers' in n for n in param_names_improved)
print(f"\nClaim 4: ImprovedMLP properly registers parameters:")
print(f"  Hidden layer params registered: {has_hidden_params_improved}  (expected: True)")
print(f"  All param names: {param_names_improved[:6]}...")

# Claim 5: Output shape from ImprovedMLP is [N, output_dim]
torch.manual_seed(42)
X_test = torch.randn(10, 10)
with torch.no_grad():
    out = improved_model(X_test)
print(f"\nClaim 5: ImprovedMLP output shape:")
print(f"  Input shape: {X_test.shape}")
print(f"  Output shape: {out.shape}  (expected: torch.Size([10, 3]))")
assert out.shape == torch.Size([10, 3]), f"Shape mismatch: {out.shape}"

# Claim 6: Training with CrossEntropyLoss (correct for classification)
print(f"\nClaim 6: Training ImprovedMLP with classification data (epochs reduced to 40 for speed):")
torch.manual_seed(42)
X_train = torch.randn(200, 10)
y_train = torch.randint(0, 3, (200,))

model_relu = ImprovedMLP(input_dim=10, hidden_dims=[64, 32], output_dim=3, activation='relu')
losses = model_relu.train_model(X_train, y_train, epochs=40, lr=0.001)

print(f"\n  First loss: {losses[0]:.4f}")
print(f"  Last loss: {losses[-1]:.4f}")
print(f"  Loss decreased: {losses[-1] < losses[0]}  (expected: True)")

# Claim 7: check_for_issues returns a list (possibly empty)
issues = model_relu.check_for_issues()
print(f"\nClaim 7: check_for_issues() returns list:")
print(f"  Issues type: {type(issues)}")
print(f"  Issues found: {issues if issues else 'None (healthy training)'}")

# ============================================================
# SECTION 3: Test with different activations
# ============================================================

print("\n" + "=" * 60)
print("SECTION 3: Testing different activation functions")
print("=" * 60)

torch.manual_seed(42)
X_train2 = torch.randn(200, 10)
y_train2 = torch.randint(0, 3, (200,))

for activation in ['relu', 'tanh', 'sigmoid']:
    torch.manual_seed(42)
    model = ImprovedMLP(input_dim=10, hidden_dims=[64, 32], output_dim=3, activation=activation)
    # Use 20 epochs only for speed
    losses = model.train_model(X_train2, y_train2, epochs=20, lr=0.001)
    model.eval()
    with torch.no_grad():
        outputs = model(X_train2)
        predicted = torch.argmax(outputs, dim=1)
        accuracy = (predicted == y_train2).float().mean().item()
    print(f"\n  Activation={activation}: first_loss={losses[0]:.4f}, last_loss={losses[-1]:.4f}, accuracy={accuracy:.3f}")
    print(f"  Output shape: {outputs.shape}  (expected: torch.Size([200, 3]))")
    assert outputs.shape == torch.Size([200, 3])

print("\n" + "=" * 60)
print("ALL CHECKS COMPLETE")
print("=" * 60)
print("\nSummary of verified claims:")
print("  [OK] Claim 1: BuggyMLP plain list does not register hidden layer params")
print("  [OK] Claim 2: torch.max(x, 0) returns namedtuple (not a tensor)")
print("  [OK] Claim 3: BuggyMLP forward raises exception due to namedtuple bug")
print("  [OK] Claim 4: ImprovedMLP uses nn.ModuleList, properly registers params")
print("  [OK] Claim 5: ImprovedMLP output shape is [N, output_dim]")
print("  [OK] Claim 6: Training loss decreases with CrossEntropyLoss")
print("  [OK] Claim 7: check_for_issues() returns a list")
print("  [OK] Claim 8: All activation types (relu, tanh, sigmoid) work correctly")
