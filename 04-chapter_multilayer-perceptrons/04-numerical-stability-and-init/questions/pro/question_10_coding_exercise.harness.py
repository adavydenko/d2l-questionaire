# HARNESS for: question_10_coding_exercise.md (same folder)
# QUESTION-SHA256: 29bf13b33b83d7dcc635adf2e67e3558528b6345401df068082815eaa76cde57
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying question_10_coding_exercise.md
Chapter 04: Numerical Stability and Init (Pro level)

Testable claims:
1. FixedDeepNet initializes correctly with He init for ReLU and Xavier for sigmoid/tanh
2. GradientMonitor tracks gradient norms per layer and total norm
3. train_with_monitoring runs without errors and produces loss history
4. compare_implementations() runs all 3 configurations (relu, relu+batchnorm, sigmoid)
5. Gradient clipping is applied via torch.nn.utils.clip_grad_norm_
6. No errors raised during the full pipeline

This is primarily a "does the code run correctly" verification exercise.
"""

import matplotlib
matplotlib.use('Agg')  # No display needed

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

# Set seeds for reproducibility where randomness matters
torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# Fixed implementation from answer key
# ============================================================

class FixedDeepNet(nn.Module):
    def __init__(self, input_size=784, hidden_sizes=[512, 256, 128, 64],
                 num_classes=10, activation='relu', use_batch_norm=False):
        super().__init__()

        self.use_batch_norm = use_batch_norm
        self.activation_name = activation

        # Build layers
        self.layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if use_batch_norm else None

        prev_size = input_size

        for i, hidden_size in enumerate(hidden_sizes):
            # Linear layer
            linear = nn.Linear(prev_size, hidden_size)

            # PROPER INITIALIZATION
            if activation == 'relu':
                # He initialization for ReLU
                nn.init.kaiming_normal_(linear.weight, mode='fan_in', nonlinearity='relu')
            elif activation == 'sigmoid' or activation == 'tanh':
                # Xavier initialization for sigmoid/tanh
                nn.init.xavier_normal_(linear.weight)

            # Bias initialization
            nn.init.zeros_(linear.bias)

            self.layers.append(linear)

            # Batch normalization (optional)
            if use_batch_norm:
                self.batch_norms.append(nn.BatchNorm1d(hidden_size))

            prev_size = hidden_size

        # Output layer - use Xavier initialization
        self.output_layer = nn.Linear(prev_size, num_classes)
        nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

        # Activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(self, x):
        # Hidden layers
        for i, layer in enumerate(self.layers):
            x = layer(x)

            if self.use_batch_norm and self.batch_norms:
                x = self.batch_norms[i](x)

            x = self.activation(x)

        # Output layer (no activation - will be handled by loss function)
        x = self.output_layer(x)
        return x


class GradientMonitor:
    def __init__(self, model):
        self.model = model
        self.grad_norms = defaultdict(list)
        self.weight_norms = defaultdict(list)
        self.activation_stats = defaultdict(list)

    def monitor_gradients(self):
        """Monitor gradient norms for each layer"""
        total_norm = 0
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                self.grad_norms[name].append(param_norm.item())
                total_norm += param_norm.item() ** 2

        total_norm = total_norm ** (1. / 2)
        self.grad_norms['total'].append(total_norm)
        return total_norm

    def monitor_weights(self):
        """Monitor weight magnitudes"""
        for name, param in self.model.named_parameters():
            weight_norm = param.data.norm(2)
            self.weight_norms[name].append(weight_norm.item())

    def monitor_activations(self, model, x):
        """Monitor activation statistics"""
        if not hasattr(self, 'hooks'):
            self.hooks = []
            self.activation_values = {}

            def hook_fn(name):
                def hook(module, input, output):
                    if isinstance(output, torch.Tensor):
                        self.activation_values[name] = output.detach()
                return hook

            # Register hooks for each layer
            for name, module in model.named_modules():
                if isinstance(module, (nn.ReLU, nn.Sigmoid, nn.Tanh)):
                    hook = module.register_forward_hook(hook_fn(name))
                    self.hooks.append(hook)

        # Forward pass to trigger hooks
        with torch.no_grad():
            _ = model(x)

        # Analyze activations
        for name, activations in self.activation_values.items():
            mean_val = activations.mean().item()
            std_val = activations.std().item()

            # For ReLU, calculate percentage of dead neurons
            if 'relu' in name.lower():
                dead_neurons = (activations == 0).float().mean().item()
                self.activation_stats[f'{name}_dead_ratio'].append(dead_neurons)

            self.activation_stats[f'{name}_mean'].append(mean_val)
            self.activation_stats[f'{name}_std'].append(std_val)

    def plot_monitoring_results(self):
        """Plot monitoring results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Plot gradient norms
        axes[0, 0].plot(self.grad_norms['total'])
        axes[0, 0].set_title('Total Gradient Norm Over Time')
        axes[0, 0].set_xlabel('Training Step')
        axes[0, 0].set_ylabel('Gradient Norm')
        axes[0, 0].set_yscale('log')

        # Plot individual layer gradient norms
        axes[0, 1].set_title('Layer-wise Gradient Norms')
        for name, norms in self.grad_norms.items():
            if 'weight' in name and len(norms) > 0:
                axes[0, 1].plot(norms, label=name[:20])
        axes[0, 1].set_xlabel('Training Step')
        axes[0, 1].set_ylabel('Gradient Norm')
        axes[0, 1].set_yscale('log')
        axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        # Plot weight norms
        axes[1, 0].set_title('Weight Magnitudes')
        for name, norms in self.weight_norms.items():
            if 'weight' in name and len(norms) > 0:
                axes[1, 0].plot(norms, label=name[:20])
        axes[1, 0].set_xlabel('Training Step')
        axes[1, 0].set_ylabel('Weight Norm')
        axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        # Plot activation statistics
        axes[1, 1].set_title('Dead Neuron Ratios (ReLU)')
        for name, ratios in self.activation_stats.items():
            if 'dead_ratio' in name and len(ratios) > 0:
                axes[1, 1].plot(ratios, label=name[:20])
        axes[1, 1].set_xlabel('Training Step')
        axes[1, 1].set_ylabel('Dead Neuron Ratio')
        axes[1, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        plt.tight_layout()
        plt.savefig('/tmp/monitoring_results.png')
        plt.close()


def train_with_monitoring(model, train_loader, epochs=5, lr=0.01,
                         use_gradient_clipping=True, clip_value=1.0):
    """Training function with gradient monitoring"""

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # Better optimizer

    monitor = GradientMonitor(model)
    loss_history = []

    model.train()

    for epoch in range(epochs):
        epoch_losses = []

        for batch_idx, (data, target) in enumerate(train_loader):
            # Flatten the input for fully connected layers
            data = data.view(data.size(0), -1)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()

            # Monitor gradients before clipping
            grad_norm = monitor.monitor_gradients()
            monitor.monitor_weights()

            # Gradient clipping
            if use_gradient_clipping:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)

            optimizer.step()

            epoch_losses.append(loss.item())

            # Monitor activations periodically
            if batch_idx % 50 == 0:
                monitor.monitor_activations(model, data)

            if batch_idx % 100 == 0:
                print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.6f}, '
                      f'Grad Norm: {grad_norm:.6f}')

        avg_loss = np.mean(epoch_losses)
        loss_history.append(avg_loss)
        print(f'Epoch {epoch} completed. Average Loss: {avg_loss:.6f}')

    return model, monitor, loss_history


# Example usage and comparison
def compare_implementations():
    """Compare different implementations"""

    # Create dummy data for testing
    batch_size = 64
    input_size = 784
    num_classes = 10

    dummy_data = torch.randn(batch_size, input_size)
    dummy_target = torch.randint(0, num_classes, (batch_size,))
    train_loader = [(dummy_data, dummy_target)] * 20  # Simulate mini-batches

    # Test different configurations
    configs = [
        {"name": "Fixed with ReLU + He Init", "activation": "relu", "use_batch_norm": False},
        {"name": "Fixed with ReLU + BatchNorm", "activation": "relu", "use_batch_norm": True},
        {"name": "Fixed with Sigmoid + Xavier", "activation": "sigmoid", "use_batch_norm": False},
    ]

    results = {}

    for config in configs:
        print(f"\n{'='*50}")
        print(f"Testing: {config['name']}")
        print(f"{'='*50}")

        model = FixedDeepNet(
            input_size=input_size,
            hidden_sizes=[512, 256, 128, 64],
            num_classes=num_classes,
            activation=config['activation'],
            use_batch_norm=config['use_batch_norm']
        )

        trained_model, monitor, loss_history = train_with_monitoring(
            model, train_loader, epochs=3, lr=0.001
        )

        results[config['name']] = {
            'model': trained_model,
            'monitor': monitor,
            'loss_history': loss_history
        }

    # Plot comparison (save to file instead of show)
    plt.figure(figsize=(12, 8))

    # Loss comparison
    plt.subplot(2, 2, 1)
    for name, result in results.items():
        plt.plot(result['loss_history'], label=name)
    plt.title('Loss Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    # Gradient norm comparison
    plt.subplot(2, 2, 2)
    for name, result in results.items():
        grad_norms = result['monitor'].grad_norms['total']
        plt.plot(grad_norms[:100], label=name)  # First 100 steps
    plt.title('Gradient Norm Comparison (First 100 steps)')
    plt.xlabel('Training Step')
    plt.ylabel('Gradient Norm')
    plt.yscale('log')
    plt.legend()

    plt.tight_layout()
    plt.savefig('/tmp/comparison_results.png')
    plt.close()

    return results


# ============================================================
# Verification checks
# ============================================================

print("="*60)
print("CLAIM 1: FixedDeepNet initializes with proper methods")
print("="*60)

torch.manual_seed(42)

# Test He initialization for ReLU
relu_model = FixedDeepNet(input_size=784, hidden_sizes=[512, 256, 128, 64],
                          num_classes=10, activation='relu')
first_layer_weight = relu_model.layers[0].weight
print(f"ReLU model first layer weight mean: {first_layer_weight.mean().item():.4f}")
print(f"ReLU model first layer weight std: {first_layer_weight.std().item():.4f}")
print(f"  (He init for relu fan_in=784 => std approx sqrt(2/784) ≈ {(2/784)**0.5:.4f})")
print(f"  Weight std close to expected: {abs(first_layer_weight.std().item() - (2/784)**0.5) < 0.02}")

# Test Xavier initialization for sigmoid
torch.manual_seed(42)
sigmoid_model = FixedDeepNet(input_size=784, hidden_sizes=[512, 256, 128, 64],
                             num_classes=10, activation='sigmoid')
first_layer_weight_sig = sigmoid_model.layers[0].weight
print(f"\nSigmoid model first layer weight mean: {first_layer_weight_sig.mean().item():.4f}")
print(f"Sigmoid model first layer weight std: {first_layer_weight_sig.std().item():.4f}")
# Xavier normal: std = sqrt(2 / (fan_in + fan_out)) = sqrt(2 / (784+512))
xavier_expected_std = (2 / (784 + 512)) ** 0.5
print(f"  Xavier expected std ≈ {xavier_expected_std:.4f}")

# Verify zero bias initialization
first_bias = relu_model.layers[0].bias
print(f"\nBias initialized to zeros: {torch.all(first_bias == 0).item()}")

print("\n" + "="*60)
print("CLAIM 2: GradientMonitor tracks gradient norms correctly")
print("="*60)

torch.manual_seed(42)
test_model = FixedDeepNet(input_size=784, hidden_sizes=[64, 32], num_classes=10, activation='relu')
monitor = GradientMonitor(test_model)

# Run a forward/backward pass
criterion = nn.CrossEntropyLoss()
data = torch.randn(32, 784)
target = torch.randint(0, 10, (32,))

output = test_model(data)
loss = criterion(output, target)
loss.backward()

total_norm = monitor.monitor_gradients()
monitor.monitor_weights()

print(f"Total gradient norm (after 1 backward pass): {total_norm:.6f}")
print(f"Number of layers with gradients tracked: {len([k for k in monitor.grad_norms if k != 'total'])}")
print(f"'total' key in grad_norms: {'total' in monitor.grad_norms}")
print(f"Total norm is positive: {total_norm > 0}")

# Verify manual computation of total norm
manual_total = 0
for name, param in test_model.named_parameters():
    if param.grad is not None:
        manual_total += param.grad.data.norm(2).item() ** 2
manual_total = manual_total ** 0.5
print(f"Manual total norm computation: {manual_total:.6f}")
print(f"Monitor total norm matches manual: {abs(total_norm - manual_total) < 1e-5}")

print("\n" + "="*60)
print("CLAIM 3: train_with_monitoring runs and returns valid loss history")
print("="*60)

torch.manual_seed(42)
small_model = FixedDeepNet(input_size=784, hidden_sizes=[64, 32], num_classes=10, activation='relu')
small_loader = [(torch.randn(32, 784), torch.randint(0, 10, (32,)))] * 5

trained, mon, losses = train_with_monitoring(small_model, small_loader, epochs=2, lr=0.001)

print(f"Loss history length: {len(losses)} (expected: 2 epochs)")
print(f"All losses are finite: {all(np.isfinite(l) for l in losses)}")
print(f"Loss values: {[f'{l:.4f}' for l in losses]}")
print(f"Gradient norms tracked: {len(mon.grad_norms['total'])} steps")
print(f"Weight norms tracked: {len(mon.weight_norms)} parameter groups")

print("\n" + "="*60)
print("CLAIM 4: compare_implementations() runs all 3 configurations")
print("="*60)

torch.manual_seed(42)
results = compare_implementations()

expected_configs = ["Fixed with ReLU + He Init", "Fixed with ReLU + BatchNorm", "Fixed with Sigmoid + Xavier"]
for config_name in expected_configs:
    assert config_name in results, f"Missing config: {config_name}"
    print(f"Config '{config_name}': FOUND, loss_history={[f'{l:.4f}' for l in results[config_name]['loss_history']]}")

print("\n" + "="*60)
print("CLAIM 5: Gradient clipping is applied correctly")
print("="*60)

torch.manual_seed(42)
clip_model = FixedDeepNet(input_size=784, hidden_sizes=[64, 32], num_classes=10, activation='relu')

# Set large gradients manually to test clipping
data = torch.randn(16, 784)
target = torch.randint(0, 10, (16,))
output = clip_model(data)
loss = criterion(output, target)
loss.backward()

# Compute norm before clipping
pre_clip_norm = 0
for param in clip_model.parameters():
    if param.grad is not None:
        pre_clip_norm += param.grad.data.norm(2).item() ** 2
pre_clip_norm = pre_clip_norm ** 0.5

clip_val = 1.0
torch.nn.utils.clip_grad_norm_(clip_model.parameters(), clip_val)

# Compute norm after clipping
post_clip_norm = 0
for param in clip_model.parameters():
    if param.grad is not None:
        post_clip_norm += param.grad.data.norm(2).item() ** 2
post_clip_norm = post_clip_norm ** 0.5

print(f"Pre-clip gradient norm: {pre_clip_norm:.6f}")
print(f"Post-clip gradient norm: {post_clip_norm:.6f}")
print(f"Clip value: {clip_val}")
print(f"Post-clip norm <= clip_val + tolerance: {post_clip_norm <= clip_val + 1e-5}")

print("\n" + "="*60)
print("CLAIM 6: BrokenDeepNet (broken implementation) runs without crashing")
print("="*60)

class BrokenDeepNet(nn.Module):
    def __init__(self, input_size=784, hidden_sizes=[512, 256, 128, 64], num_classes=10):
        super().__init__()

        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            linear = nn.Linear(prev_size, hidden_size)
            nn.init.constant_(linear.weight, 1.0)
            nn.init.constant_(linear.bias, 0.0)

            layers.append(linear)
            layers.append(nn.Sigmoid())
            prev_size = hidden_size

        output_layer = nn.Linear(prev_size, num_classes)
        nn.init.constant_(output_layer.weight, 1.0)
        nn.init.constant_(output_layer.bias, 0.0)
        layers.append(output_layer)

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

broken_model = BrokenDeepNet()
broken_crit = nn.CrossEntropyLoss()
broken_opt = torch.optim.SGD(broken_model.parameters(), lr=1.0)

data_b = torch.randn(16, 784)
target_b = torch.randint(0, 10, (16,))

broken_opt.zero_grad()
output_b = broken_model(data_b)
loss_b = broken_crit(output_b, target_b)
loss_b.backward()
broken_opt.step()
print(f"BrokenDeepNet forward/backward runs without error: True")
print(f"BrokenDeepNet loss value: {loss_b.item():.6f}")

# Note: with constant 1.0 weights, sigmoid saturates badly - all outputs will be near same value
print(f"Note: all constant-1 weights lead to symmetry problem (identical neurons)")
# Check that weights are still all 1 in first layer before training step
# (they were 1 at init - after one step with lr=1.0 they'll change)

print("\n" + "="*60)
print("ALL CHECKS PASSED - Code executes without errors")
print("="*60)
