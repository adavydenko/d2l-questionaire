# HARNESS for: question_12_coding_exercise.md (same folder)
# QUESTION-SHA256: bc7cb1c6afd547bef9584b6384f9ba3778dcbfacf6585dc8e2635efdc5f4e782
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for 05-chapter_builders-guide/02-parameters/questions/free/question_12_coding_exercise.md
Verifies claims about AdaptiveSharedLayer and analyze_model_parameters.
"""

import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Any

torch.manual_seed(42)
np.random.seed(42)

# ========== Part A: analyze_model_parameters ==========

def analyze_model_parameters(model: nn.Module) -> Dict[str, Any]:
    """Comprehensive parameter analysis for any PyTorch model"""
    analysis = {
        'total_parameters': 0,
        'trainable_parameters': 0,
        'frozen_parameters': 0,
        'parameter_details': [],
        'layer_summary': {},
        'parameter_statistics': {},
        'gradient_status': {},
        'memory_usage': {}
    }

    for name, param in model.named_parameters():
        param_info = {
            'name': name,
            'shape': list(param.shape),
            'num_elements': param.numel(),
            'dtype': str(param.dtype),
            'device': str(param.device),
            'requires_grad': param.requires_grad,
            'has_gradient': param.grad is not None,
            'gradient_norm': param.grad.norm().item() if param.grad is not None else None
        }
        analysis['parameter_details'].append(param_info)
        analysis['total_parameters'] += param.numel()
        if param.requires_grad:
            analysis['trainable_parameters'] += param.numel()
        else:
            analysis['frozen_parameters'] += param.numel()

    layer_stats = defaultdict(lambda: {'params': 0, 'trainable': 0})
    for param_info in analysis['parameter_details']:
        layer_name = param_info['name'].split('.')[0]
        layer_stats[layer_name]['params'] += param_info['num_elements']
        if param_info['requires_grad']:
            layer_stats[layer_name]['trainable'] += param_info['num_elements']
    analysis['layer_summary'] = dict(layer_stats)

    all_params = [p for p in model.parameters()]
    if all_params:
        concatenated = torch.cat([p.flatten() for p in all_params])
        analysis['parameter_statistics'] = {
            'mean': concatenated.mean().item(),
            'std': concatenated.std().item(),
            'min': concatenated.min().item(),
            'max': concatenated.max().item(),
            'abs_mean': concatenated.abs().mean().item()
        }

    analysis['memory_usage'] = {
        'parameters_mb': sum(p.element_size() * p.numel() for p in model.parameters()) / (1024**2),
        'gradients_mb': sum(
            p.grad.element_size() * p.grad.numel() if p.grad is not None else 0
            for p in model.parameters()
        ) / (1024**2)
    }

    return analysis


def test_parameter_analysis():
    """Test the parameter analysis function"""
    test_model = nn.Sequential(
        nn.Linear(100, 50),
        nn.ReLU(),
        nn.Linear(50, 25),
        nn.ReLU(),
        nn.Linear(25, 10)
    )

    analysis = analyze_model_parameters(test_model)

    print("=== PART A: MODEL PARAMETER ANALYSIS ===")
    print(f"Total parameters: {analysis['total_parameters']:,}")
    print(f"Trainable parameters: {analysis['trainable_parameters']:,}")
    print(f"Memory usage (parameters): {analysis['memory_usage']['parameters_mb']:.2f} MB")

    # Manual calculation for verification:
    # Linear(100,50): weight=5000, bias=50 -> 5050
    # Linear(50,25):  weight=1250, bias=25 -> 1275
    # Linear(25,10):  weight=250,  bias=10 -> 260
    # Total = 5050 + 1275 + 260 = 6585
    expected_total = (100*50 + 50) + (50*25 + 25) + (25*10 + 10)
    print(f"Expected total parameters: {expected_total:,}")
    assert analysis['total_parameters'] == expected_total, \
        f"Total params mismatch: got {analysis['total_parameters']}, expected {expected_total}"
    assert analysis['trainable_parameters'] == expected_total, \
        f"Trainable params mismatch"
    assert analysis['frozen_parameters'] == 0, \
        f"Frozen params should be 0"
    print("CLAIM: Total parameters count - PASS")

    print("\nLayer-wise summary:")
    for layer, stats in analysis['layer_summary'].items():
        print(f"  {layer}: {stats['params']:,} parameters ({stats['trainable']:,} trainable)")

    # Memory: 6585 float32 params = 6585 * 4 bytes = 26340 bytes / 1024**2 ≈ 0.025 MB
    expected_mb = expected_total * 4 / (1024**2)
    print(f"Expected memory (parameters): {expected_mb:.4f} MB")
    assert abs(analysis['memory_usage']['parameters_mb'] - expected_mb) < 1e-6, \
        f"Memory mismatch: got {analysis['memory_usage']['parameters_mb']}, expected {expected_mb}"
    print("CLAIM: Memory usage estimation - PASS")

    return analysis


# ========== Part B: AdaptiveSharedLayer ==========

class AdaptiveSharedLayer(nn.Module):
    """Neural network layer with intelligent parameter sharing capabilities"""

    def __init__(self, input_size: int, output_size: int, num_sublayers: int = 3,
                 sharing_strategy: str = 'full', activation: str = 'relu'):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.num_sublayers = num_sublayers
        self.sharing_strategy = sharing_strategy
        self._create_parameters()

        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        else:
            self.activation = nn.Identity()

    def _create_parameters(self):
        if self.sharing_strategy == 'full':
            self.shared_weight = nn.Parameter(torch.randn(self.output_size, self.input_size))
            self.shared_bias = nn.Parameter(torch.zeros(self.output_size))
            self.sublayer_weights = [self.shared_weight] * self.num_sublayers
            self.sublayer_biases = [self.shared_bias] * self.num_sublayers

        elif self.sharing_strategy == 'partial':
            self.shared_weight = nn.Parameter(torch.randn(self.output_size, self.input_size))
            self.individual_biases = nn.ParameterList([
                nn.Parameter(torch.zeros(self.output_size))
                for _ in range(self.num_sublayers)
            ])
            self.sublayer_weights = [self.shared_weight] * self.num_sublayers
            self.sublayer_biases = list(self.individual_biases)

        elif self.sharing_strategy == 'none':
            self.individual_weights = nn.ParameterList([
                nn.Parameter(torch.randn(self.output_size, self.input_size))
                for _ in range(self.num_sublayers)
            ])
            self.individual_biases = nn.ParameterList([
                nn.Parameter(torch.zeros(self.output_size))
                for _ in range(self.num_sublayers)
            ])
            self.sublayer_weights = list(self.individual_weights)
            self.sublayer_biases = list(self.individual_biases)

        else:
            raise ValueError(f"Unknown sharing strategy: {self.sharing_strategy}")

    def forward(self, x: torch.Tensor, sublayer_idx: int = 0) -> torch.Tensor:
        if sublayer_idx >= self.num_sublayers:
            raise ValueError(f"Sublayer index {sublayer_idx} >= num_sublayers {self.num_sublayers}")
        weight = self.sublayer_weights[sublayer_idx]
        bias = self.sublayer_biases[sublayer_idx]
        output = x @ weight.t() + bias
        return self.activation(output)

    def forward_all_sublayers(self, x: torch.Tensor) -> List[torch.Tensor]:
        return [self.forward(x, i) for i in range(self.num_sublayers)]

    def get_sharing_info(self) -> Dict[str, Any]:
        info = {
            'sharing_strategy': self.sharing_strategy,
            'num_sublayers': self.num_sublayers,
            'total_parameters': sum(p.numel() for p in self.parameters()),
            'shared_parameters': 0,
            'individual_parameters': 0,
            'memory_efficiency': 0.0
        }

        if self.sharing_strategy == 'full':
            shared_params = self.shared_weight.numel() + self.shared_bias.numel()
            info['shared_parameters'] = shared_params
            unshared_params = shared_params * self.num_sublayers
            info['memory_efficiency'] = 1.0 - (shared_params / unshared_params)

        elif self.sharing_strategy == 'partial':
            shared_params = self.shared_weight.numel()
            individual_params = sum(b.numel() for b in self.individual_biases)
            info['shared_parameters'] = shared_params
            info['individual_parameters'] = individual_params
            total_with_sharing = shared_params + individual_params
            total_without_sharing = (shared_params + individual_params // self.num_sublayers) * self.num_sublayers
            info['memory_efficiency'] = 1.0 - (total_with_sharing / total_without_sharing)

        elif self.sharing_strategy == 'none':
            info['individual_parameters'] = sum(p.numel() for p in self.parameters())
            info['memory_efficiency'] = 0.0

        return info


def test_adaptive_shared_layer():
    """Test the AdaptiveSharedLayer implementation"""
    print("\n=== PART B: TESTING ADAPTIVE SHARED LAYER ===")

    strategies = ['full', 'partial', 'none']
    input_size, output_size, num_sublayers = 10, 5, 3

    total_params_by_strategy = {}

    for strategy in strategies:
        print(f"\nTesting strategy: {strategy}")
        torch.manual_seed(42)  # Reset seed for reproducibility per strategy

        layer = AdaptiveSharedLayer(input_size, output_size, num_sublayers, strategy)

        x = torch.randn(2, input_size)

        output_0 = layer.forward(x, 0)
        print(f"Output shape (sublayer 0): {output_0.shape}")
        assert output_0.shape == (2, output_size), \
            f"Output shape mismatch: got {output_0.shape}, expected (2, {output_size})"
        print("CLAIM: output shape = (2, 5) - PASS")

        all_outputs = layer.forward_all_sublayers(x)
        print(f"Number of outputs (all sublayers): {len(all_outputs)}")
        assert len(all_outputs) == num_sublayers, \
            f"Expected {num_sublayers} outputs, got {len(all_outputs)}"
        print(f"CLAIM: {num_sublayers} outputs from forward_all_sublayers - PASS")

        sharing_info = layer.get_sharing_info()
        total_params = sharing_info['total_parameters']
        total_params_by_strategy[strategy] = total_params
        print(f"Total parameters: {total_params}")
        print(f"Memory efficiency: {sharing_info['memory_efficiency']:.2%}")

        # Verify expected parameter counts
        if strategy == 'full':
            # shared_weight: output_size * input_size = 5*10=50, shared_bias: output_size=5
            expected = output_size * input_size + output_size
            assert total_params == expected, \
                f"full strategy: expected {expected} params, got {total_params}"
            print(f"CLAIM: full strategy total_params = {expected} - PASS")
            # memory_efficiency = 1 - 1/3 = 66.67%
            expected_eff = 1.0 - 1.0/num_sublayers
            assert abs(sharing_info['memory_efficiency'] - expected_eff) < 1e-6, \
                f"full strategy efficiency mismatch: got {sharing_info['memory_efficiency']}, expected {expected_eff}"
            print(f"CLAIM: full strategy memory_efficiency = {expected_eff:.2%} - PASS")

        elif strategy == 'partial':
            # shared_weight: 50, individual_biases: 3*5=15
            expected = output_size * input_size + num_sublayers * output_size
            assert total_params == expected, \
                f"partial strategy: expected {expected} params, got {total_params}"
            print(f"CLAIM: partial strategy total_params = {expected} - PASS")
            # total_with = 50 + 15 = 65
            # total_without = (50 + 15//3) * 3 = (50+5)*3 = 165
            shared_params = output_size * input_size  # 50
            individual_params = num_sublayers * output_size  # 15
            total_with = shared_params + individual_params
            total_without = (shared_params + individual_params // num_sublayers) * num_sublayers
            expected_eff = 1.0 - (total_with / total_without)
            assert abs(sharing_info['memory_efficiency'] - expected_eff) < 1e-6, \
                f"partial strategy efficiency mismatch: got {sharing_info['memory_efficiency']}, expected {expected_eff}"
            print(f"CLAIM: partial strategy memory_efficiency = {expected_eff:.2%} - PASS")

        elif strategy == 'none':
            # each sublayer: output_size * input_size + output_size = 55; total: 3*55=165
            expected = num_sublayers * (output_size * input_size + output_size)
            assert total_params == expected, \
                f"none strategy: expected {expected} params, got {total_params}"
            print(f"CLAIM: none strategy total_params = {expected} - PASS")
            assert sharing_info['memory_efficiency'] == 0.0, \
                f"none strategy efficiency should be 0.0"
            print("CLAIM: none strategy memory_efficiency = 0.0% - PASS")

        # Verify parameter sharing for 'full' strategy
        if strategy == 'full':
            original_weight = layer.shared_weight.clone()
            layer.shared_weight.data += 1.0

            assert torch.equal(layer.sublayer_weights[0], layer.sublayer_weights[1])
            assert torch.equal(layer.sublayer_weights[0], layer.sublayer_weights[2])
            print("CLAIM: Parameter sharing verified (all sublayers share same weight) - PASS")

            layer.shared_weight.data = original_weight

    # Verify full < none for parameter count
    assert total_params_by_strategy['full'] < total_params_by_strategy['none'], \
        f"full strategy should have fewer params than none: {total_params_by_strategy}"
    print(f"\nCLAIM: full ({total_params_by_strategy['full']}) < none ({total_params_by_strategy['none']}) params - PASS")

    print(f"\nParameter counts by strategy: {total_params_by_strategy}")


# ========== Part C: AdvancedParameterManager ==========

class AdvancedParameterManager:
    """Advanced parameter management system with lifecycle tracking and analysis"""

    def __init__(self, model: nn.Module):
        self.model = model
        self.parameter_history = defaultdict(list)
        self.gradient_history = defaultdict(list)
        self.lifecycle_events = defaultdict(list)
        self.hooks = []
        self._register_hooks()

    def _create_param_hook(self, name: str):
        def hook(grad):
            if grad is not None:
                self.gradient_history[name].append({
                    'timestamp': len(self.gradient_history[name]),
                    'norm': grad.norm().item(),
                    'mean': grad.mean().item(),
                    'std': grad.std().item()
                })
            return grad
        return hook

    def _register_hooks(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                hook = param.register_hook(self._create_param_hook(name))
                self.hooks.append(hook)

    def snapshot_parameters(self, event_name: str = "snapshot"):
        snapshot = {
            'event': event_name,
            'timestamp': len(self.parameter_history),
            'parameters': {}
        }
        for name, param in self.model.named_parameters():
            snapshot['parameters'][name] = {
                'data_norm': param.data.norm().item(),
                'data_mean': param.data.mean().item(),
                'data_std': param.data.std().item(),
                'shape': list(param.shape),
                'requires_grad': param.requires_grad
            }
        for name in snapshot['parameters']:
            self.parameter_history[name].append(snapshot['parameters'][name])
        self.lifecycle_events['snapshots'].append({
            'event': event_name,
            'timestamp': snapshot['timestamp']
        })
        return snapshot

    def add_dynamic_parameter(self, name: str, shape: Tuple[int, ...],
                              init_method: str = 'normal') -> nn.Parameter:
        if init_method == 'normal':
            param_data = torch.randn(*shape)
        elif init_method == 'xavier':
            param_data = torch.empty(*shape)
            nn.init.xavier_uniform_(param_data)
        elif init_method == 'zeros':
            param_data = torch.zeros(*shape)
        elif init_method == 'ones':
            param_data = torch.ones(*shape)
        else:
            raise ValueError(f"Unknown initialization method: {init_method}")

        new_param = nn.Parameter(param_data)
        setattr(self.model, name, new_param)

        if new_param.requires_grad:
            hook = new_param.register_hook(self._create_param_hook(name))
            self.hooks.append(hook)

        self.lifecycle_events['parameter_creation'].append({
            'name': name,
            'shape': shape,
            'init_method': init_method,
            'timestamp': len(self.lifecycle_events.get('parameter_creation', []))
        })
        return new_param

    def analyze_gradient_flow(self) -> Dict[str, Any]:
        analysis = {
            'gradient_stats': {},
            'flow_health': {},
            'potential_issues': []
        }

        for name, grad_history in self.gradient_history.items():
            if not grad_history:
                continue

            norms = [entry['norm'] for entry in grad_history]
            means = [entry['mean'] for entry in grad_history]

            n = len(norms)
            if n >= 2:
                xs = np.arange(n, dtype=float)
                slope = np.polyfit(xs, norms, 1)[0]
                trend = 'increasing' if slope > 0 else 'decreasing'
            else:
                trend = 'insufficient_data'

            analysis['gradient_stats'][name] = {
                'avg_norm': np.mean(norms),
                'norm_std': np.std(norms),
                'avg_mean': np.mean(means),
                'trend': trend,
                'stability': 'stable' if np.std(norms) < 0.1 else 'volatile'
            }

            if np.mean(norms) < 1e-6:
                analysis['potential_issues'].append(f"Vanishing gradients in {name}")
            elif np.mean(norms) > 10:
                analysis['potential_issues'].append(f"Exploding gradients in {name}")
            elif np.std(norms) > np.mean(norms):
                analysis['potential_issues'].append(f"Unstable gradients in {name}")

        return analysis

    def optimize_parameter_sharing(self) -> Dict[str, Any]:
        sharing_opportunities = {
            'identical_parameters': [],
            'similar_parameters': [],
            'potential_savings': 0
        }

        param_list = list(self.model.named_parameters())

        for i, (name1, param1) in enumerate(param_list):
            for name2, param2 in param_list[i+1:]:
                if param1.shape == param2.shape:
                    diff = torch.abs(param1.data - param2.data).mean().item()
                    if diff < 1e-6:
                        sharing_opportunities['identical_parameters'].append((name1, name2))
                        sharing_opportunities['potential_savings'] += param1.numel()
                    elif diff < 0.1:
                        sharing_opportunities['similar_parameters'].append({
                            'params': (name1, name2),
                            'difference': diff,
                            'potential_saving': param1.numel()
                        })

        return sharing_opportunities

    def generate_lifecycle_report(self) -> str:
        report = "=== PARAMETER LIFECYCLE REPORT ===\n\n"

        if 'parameter_creation' in self.lifecycle_events:
            report += "Dynamic Parameter Creation:\n"
            for event in self.lifecycle_events['parameter_creation']:
                report += f"  - {event['name']}: {event['shape']} ({event['init_method']})\n"
            report += "\n"

        grad_analysis = self.analyze_gradient_flow()
        if grad_analysis['potential_issues']:
            report += "Gradient Flow Issues:\n"
            for issue in grad_analysis['potential_issues']:
                report += f"  - {issue}\n"
            report += "\n"

        sharing_analysis = self.optimize_parameter_sharing()
        if sharing_analysis['identical_parameters']:
            report += "Parameter Sharing Opportunities:\n"
            for pair in sharing_analysis['identical_parameters']:
                report += f"  - {pair[0]} <-> {pair[1]}\n"
            report += f"  Potential memory savings: {sharing_analysis['potential_savings']:,} parameters\n\n"

        return report

    def cleanup(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()


def comprehensive_test():
    """Test all parts of the implementation together"""
    print("\n=== PART C: COMPREHENSIVE PARAMETER MANAGEMENT TEST ===")

    torch.manual_seed(42)
    np.random.seed(42)

    model = nn.Sequential(
        nn.Linear(20, 15),
        AdaptiveSharedLayer(15, 10, num_sublayers=2, sharing_strategy='partial'),
        nn.ReLU(),
        nn.Linear(10, 5)
    )

    param_manager = AdvancedParameterManager(model)

    param_manager.snapshot_parameters("initial")

    x = torch.randn(4, 20)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Shrink to 5 epochs (original was 5) to keep it fast
    for epoch in range(5):
        h1 = model[0](x)

        adaptive_layer = model[1]
        h2_list = adaptive_layer.forward_all_sublayers(h1)
        h2 = torch.mean(torch.stack(h2_list), dim=0)

        h3 = model[2](h2)
        output = model[3](h3)

        target = torch.randn_like(output)
        loss = criterion(output, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 2 == 0:
            param_manager.snapshot_parameters(f"epoch_{epoch}")

    # Add a dynamic parameter
    dynamic_param = param_manager.add_dynamic_parameter("custom_weight", (5, 3), "xavier")
    print("CLAIM: Dynamic parameter addition (xavier init, shape (5,3)) - PASS")
    assert dynamic_param.shape == (5, 3), f"Expected shape (5,3), got {dynamic_param.shape}"
    assert isinstance(dynamic_param, nn.Parameter), "Should be nn.Parameter"
    assert hasattr(model, 'custom_weight'), "Model should have custom_weight attribute"

    # Generate lifecycle report
    report = param_manager.generate_lifecycle_report()
    print("\n" + report)
    assert "Dynamic Parameter Creation" in report, "Lifecycle report missing dynamic param creation"
    assert "custom_weight" in report, "Report should mention custom_weight"
    print("CLAIM: Lifecycle report generated with dynamic parameter info - PASS")

    # Gradient history should be non-empty after training
    assert len(param_manager.gradient_history) > 0, "Gradient history should be populated after training"
    print(f"CLAIM: Gradient history tracked (have {len(param_manager.gradient_history)} params tracked) - PASS")

    adaptive_layer = model[1]
    sharing_info = adaptive_layer.get_sharing_info()
    print(f"Adaptive layer memory efficiency: {sharing_info['memory_efficiency']:.2%}")

    model_analysis = analyze_model_parameters(model)
    print(f"Total model parameters: {model_analysis['total_parameters']:,}")
    print(f"Model memory usage: {model_analysis['memory_usage']['parameters_mb']:.2f} MB")

    param_manager.cleanup()
    assert len(param_manager.hooks) == 0, "Hooks should be cleared after cleanup"
    print("CLAIM: Cleanup removes all hooks - PASS")

    return model, param_manager


# ========== Run all tests ==========

if __name__ == "__main__":
    print("Starting harness for question_12_coding_exercise.md\n")

    analysis = test_parameter_analysis()

    test_adaptive_shared_layer()

    model, param_manager = comprehensive_test()

    print("\n=== ALL CLAIMS PASSED ===")
