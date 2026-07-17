# HARNESS for: question_10_coding.md (same folder)
# QUESTION-SHA256: 5d8a9b5f2c4dbf81a44f3b57769aa1cfd0e4f0fae2123ec62f09e6c209138331
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 05-chapter_builders-guide/03-init-param/questions/free/question_10_coding.md
Verifies testable claims from the answer key.
"""

import torch
import torch.nn as nn
import math

torch.manual_seed(42)

# ── Model definition (from question) ──────────────────────────────────────────

class SimpleNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNet, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, hidden_size//2)
        self.tanh = nn.Tanh()
        self.layer3 = nn.Linear(hidden_size//2, output_size)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        x = self.tanh(x)
        x = self.layer3(x)
        return x

# ── Buggy init (from question) ─────────────────────────────────────────────────

def buggy_custom_init(model):
    for name, param in model.named_parameters():
        if 'weight' in name:
            nn.init.normal_(param, mean=0, std=0.01)
        elif 'bias' in name:
            nn.init.constant_(param, 1.0)

# ── Smart init (from answer key) ──────────────────────────────────────────────

def smart_custom_init(model):
    """
    Custom initialization function that applies appropriate initialization
    based on the layer type and subsequent activation function.
    """
    def _get_activation_after_layer(model, target_layer_name):
        """Helper to determine activation function after a layer"""
        layer_found = False
        for name, module in model.named_children():
            if layer_found:
                if isinstance(module, (nn.ReLU, nn.LeakyReLU)):
                    return 'relu'
                elif isinstance(module, nn.Tanh):
                    return 'tanh'
                elif isinstance(module, nn.Sigmoid):
                    return 'sigmoid'
                break
            if name in target_layer_name:
                layer_found = True
        return 'linear'  # default

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # Determine appropriate initialization based on subsequent activation
            activation = _get_activation_after_layer(model, name)

            if activation in ['relu', 'leaky_relu']:
                # He initialization for ReLU activations
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            elif activation in ['tanh', 'sigmoid']:
                # Xavier initialization for symmetric activations
                nn.init.xavier_normal_(module.weight)
            else:
                # Default Xavier for linear/output layers
                nn.init.xavier_normal_(module.weight)

            # Initialize biases to zero (standard practice)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    # Fixed: named_modules() yields (name, module) tuples; unpack properly
    n_linear = sum(1 for _, m in model.named_modules() if isinstance(m, nn.Linear))
    print(f"Initialized {n_linear} Linear layers")

def validate_initialization(model, model_name="Model"):
    """
    Test function to validate initialization quality
    """
    print(f"\n=== {model_name} Validation ===")

    # 1. Check weight and bias statistics
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            weight_mean = module.weight.mean().item()
            weight_std = module.weight.std().item()
            bias_mean = module.bias.mean().item() if module.bias is not None else 0

            print(f"{name}: weight_mean={weight_mean:.4f}, weight_std={weight_std:.4f}, bias_mean={bias_mean:.4f}")

    # 2. Test gradient flow
    torch.manual_seed(42)
    dummy_input = torch.randn(32, 784)  # batch_size=32
    dummy_target = torch.randint(0, 10, (32,))  # classification targets

    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    # Forward pass
    output = model(dummy_input)
    loss = criterion(output, dummy_target)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()

    # Check gradient norms
    gradient_norms = []
    for name, param in model.named_parameters():
        if param.grad is not None and 'weight' in name:
            grad_norm = param.grad.norm().item()
            gradient_norms.append(grad_norm)
            print(f"{name} gradient norm: {grad_norm:.6f}")

    # 3. Check symmetry breaking
    layer1_weights = model.layer1.weight.data
    unique_values = torch.unique(layer1_weights).numel()
    total_values = layer1_weights.numel()
    uniqueness_ratio = unique_values / total_values

    print(f"Symmetry breaking check: {unique_values}/{total_values} unique values ({uniqueness_ratio:.3f})")
    print(f"Average gradient norm: {sum(gradient_norms)/len(gradient_norms):.6f}")

    return {
        'gradient_norms': gradient_norms,
        'uniqueness_ratio': uniqueness_ratio,
        'loss': loss.item()
    }

# ── CLAIM TESTS ────────────────────────────────────────────────────────────────

print("=" * 60)
print("CLAIM 1: Buggy init sets all weights std=0.01 and biases=1.0")
print("=" * 60)
torch.manual_seed(42)
model_buggy = SimpleNet(784, 256, 10)
buggy_custom_init(model_buggy)
print(f"Layer1 weight std: {model_buggy.layer1.weight.std().item():.4f} (expected ~0.01)")
print(f"Layer1 bias mean: {model_buggy.layer1.bias.mean().item():.4f} (expected 1.0)")
print(f"Layer2 weight std: {model_buggy.layer2.weight.std().item():.4f} (expected ~0.01)")
print(f"Layer2 bias mean: {model_buggy.layer2.bias.mean().item():.4f} (expected 1.0)")
print(f"Layer3 weight std: {model_buggy.layer3.weight.std().item():.4f} (expected ~0.01)")
print(f"Layer3 bias mean: {model_buggy.layer3.bias.mean().item():.4f} (expected 1.0)")

print()
print("=" * 60)
print("CLAIM 2: Smart init biases = 0.0")
print("=" * 60)
torch.manual_seed(42)
model_smart = SimpleNet(784, 256, 10)
smart_custom_init(model_smart)
print(f"Layer1 bias mean: {model_smart.layer1.bias.mean().item():.4f} (expected 0.0)")
print(f"Layer2 bias mean: {model_smart.layer2.bias.mean().item():.4f} (expected 0.0)")
print(f"Layer3 bias mean: {model_smart.layer3.bias.mean().item():.4f} (expected 0.0)")

print()
print("=" * 60)
print("CLAIM 3: Smart init weight stds match theory")
print("  layer1 (He, fan_in=784):     expected ~0.0505")
print("  layer2 (Xavier, 256->128):    expected ~0.0722")
print("  layer3 (Xavier, 128->10):     expected ~0.1204")
print("=" * 60)
l1_std = model_smart.layer1.weight.std().item()
l2_std = model_smart.layer2.weight.std().item()
l3_std = model_smart.layer3.weight.std().item()
print(f"Layer1 weight std: {l1_std:.4f} (expected ~0.0505)")
print(f"Layer2 weight std: {l2_std:.4f} (expected ~0.0722)")
print(f"Layer3 weight std: {l3_std:.4f} (expected ~0.1204)")

# Verify which activation is detected per layer
print()
print("=" * 60)
print("CLAIM 4: Activation detection logic works correctly")
print("=" * 60)
def _get_activation_after_layer(model, target_layer_name):
    layer_found = False
    for name, module in model.named_children():
        if layer_found:
            if isinstance(module, (nn.ReLU, nn.LeakyReLU)):
                return 'relu'
            elif isinstance(module, nn.Tanh):
                return 'tanh'
            elif isinstance(module, nn.Sigmoid):
                return 'sigmoid'
            break
        if name in target_layer_name:
            layer_found = True
    return 'linear'

torch.manual_seed(42)
m = SimpleNet(784, 256, 10)
for n, mod in m.named_modules():
    if isinstance(mod, nn.Linear):
        act = _get_activation_after_layer(m, n)
        print(f"  {n}: detected activation = '{act}'")

print()
print("=" * 60)
print("CLAIM 5: Print count bug in original code")
print("  named_modules() returns (name, module) tuples")
print("  isinstance(_, nn.Linear) where _ is a tuple -> always False")
print("=" * 60)
# Test the original buggy print from the answer key:
# sum(1 for _ in model.named_modules() if isinstance(_, nn.Linear))
# _ is a tuple (name, module), isinstance(tuple, nn.Linear) is always False
count_buggy_way = sum(1 for _ in m.named_modules() if isinstance(_, nn.Linear))
count_correct_way = sum(1 for _, module in m.named_modules() if isinstance(module, nn.Linear))
print(f"  Buggy count (isinstance on tuple): {count_buggy_way}")
print(f"  Correct count (isinstance on module): {count_correct_way}")

print()
print("=" * 60)
print("CLAIM 6: Full validation runs without error")
print("=" * 60)
torch.manual_seed(42)
model_buggy2 = SimpleNet(784, 256, 10)
buggy_custom_init(model_buggy2)
buggy_results = validate_initialization(model_buggy2, "Buggy Init")

torch.manual_seed(42)
model_smart2 = SimpleNet(784, 256, 10)
smart_custom_init(model_smart2)
smart_results = validate_initialization(model_smart2, "Smart Init")

print("\n=== Comparison ===")
print(f"Buggy init - Avg gradient norm: {sum(buggy_results['gradient_norms'])/len(buggy_results['gradient_norms']):.6f}")
print(f"Smart init - Avg gradient norm: {sum(smart_results['gradient_norms'])/len(smart_results['gradient_norms']):.6f}")
print(f"Buggy init - Initial loss: {buggy_results['loss']:.4f}")
print(f"Smart init - Initial loss: {smart_results['loss']:.4f}")

print()
print("=" * 60)
print("CLAIM 7: Smart init gradient norms larger than buggy init")
print("=" * 60)
avg_buggy = sum(buggy_results['gradient_norms'])/len(buggy_results['gradient_norms'])
avg_smart = sum(smart_results['gradient_norms'])/len(smart_results['gradient_norms'])
print(f"  Smart avg grad norm ({avg_smart:.6f}) > Buggy avg grad norm ({avg_buggy:.6f}): {avg_smart > avg_buggy}")
