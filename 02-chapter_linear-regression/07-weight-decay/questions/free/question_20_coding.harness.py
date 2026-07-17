# HARNESS for: question_20_coding.md (same folder)
# QUESTION-SHA256: 87fbde95089bab1694705cb0002b2e6b0f35842f19257956b36a1e72bf131c11
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying question_20_coding.md (Advanced Weight Decay Implementation Challenge)
Tests that all four weight decay variant classes work without errors and
checks qualitative behavioral claims from the answer key.
"""
import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod
from typing import Dict, List, Callable, Optional, Tuple
import math

torch.manual_seed(42)
np.random.seed(42)

# ---- Part B: Implementation ----

class WeightDecayVariant(ABC):
    """Abstract base class for weight decay variants"""

    def __init__(self, base_lambda: float = 0.01):
        self.base_lambda = base_lambda
        self.current_epoch = 0
        self.gradient_history = []

    @abstractmethod
    def compute_regularization_loss(self, model: nn.Module,
                                  gradients: Optional[Dict] = None) -> torch.Tensor:
        pass

    @abstractmethod
    def get_effective_lambda(self, param_name: str = None) -> float:
        pass

    def update_state(self, epoch: int, gradients: Optional[Dict] = None):
        self.current_epoch = epoch
        if gradients is not None:
            self.gradient_history.append(gradients)

class AdaptiveWeightDecay(WeightDecayVariant):
    def __init__(self, base_lambda: float = 0.01, adaptation_factor: float = 1.02,
                 gradient_momentum: float = 0.9):
        super().__init__(base_lambda)
        self.adaptation_factor = adaptation_factor
        self.gradient_momentum = gradient_momentum
        self.ema_gradient_norm = 0.0

    def compute_regularization_loss(self, model: nn.Module,
                                  gradients: Optional[Dict] = None) -> torch.Tensor:
        if gradients is not None:
            total_grad_norm = 0.0
            for grad in gradients.values():
                if grad is not None:
                    total_grad_norm += torch.norm(grad).item() ** 2
            total_grad_norm = math.sqrt(total_grad_norm)

            self.ema_gradient_norm = (self.gradient_momentum * self.ema_gradient_norm +
                                     (1 - self.gradient_momentum) * total_grad_norm)

        adaptive_lambda = self.base_lambda * (self.adaptation_factor ** self.ema_gradient_norm)

        reg_loss = 0.0
        for param in model.parameters():
            if param.requires_grad:
                reg_loss += adaptive_lambda * torch.sum(param ** 2)

        return 0.5 * reg_loss

    def get_effective_lambda(self, param_name: str = None) -> float:
        return self.base_lambda * (self.adaptation_factor ** self.ema_gradient_norm)

class LayerwiseWeightDecay(WeightDecayVariant):
    def __init__(self, base_lambda: float = 0.01, decay_factor: float = 1.5,
                 layer_groups: Optional[Dict[str, List[str]]] = None):
        super().__init__(base_lambda)
        self.decay_factor = decay_factor
        self.layer_groups = layer_groups or {}

    def _get_layer_depth(self, param_name: str) -> int:
        import re
        numbers = re.findall(r'\d+', param_name)
        if numbers:
            return int(numbers[0])
        return 0

    def _get_layer_lambda(self, param_name: str) -> float:
        for group_name, param_patterns in self.layer_groups.items():
            if any(pattern in param_name for pattern in param_patterns):
                if 'embedding' in group_name.lower():
                    return self.base_lambda * 0.1
                elif 'output' in group_name.lower():
                    return self.base_lambda * 2.0

        depth = self._get_layer_depth(param_name)
        return self.base_lambda * (self.decay_factor ** depth)

    def compute_regularization_loss(self, model: nn.Module,
                                  gradients: Optional[Dict] = None) -> torch.Tensor:
        reg_loss = 0.0

        for name, param in model.named_parameters():
            if param.requires_grad:
                layer_lambda = self._get_layer_lambda(name)
                reg_loss += layer_lambda * torch.sum(param ** 2)

        return 0.5 * reg_loss

    def get_effective_lambda(self, param_name: str = None) -> float:
        if param_name is None:
            return self.base_lambda
        return self._get_layer_lambda(param_name)

class TemporalWeightDecay(WeightDecayVariant):
    def __init__(self, base_lambda: float = 0.01, total_epochs: int = 100,
                 schedule_type: str = 'cosine_annealing',
                 warmup_epochs: int = 10, min_lambda: float = 0.001):
        super().__init__(base_lambda)
        self.total_epochs = total_epochs
        self.schedule_type = schedule_type
        self.warmup_epochs = warmup_epochs
        self.min_lambda = min_lambda

    def _get_schedule_multiplier(self, epoch: int) -> float:
        if self.schedule_type == 'linear_decay':
            return max(self.min_lambda / self.base_lambda,
                      1.0 - epoch / self.total_epochs)

        elif self.schedule_type == 'cosine_annealing':
            return self.min_lambda / self.base_lambda + \
                   (1.0 - self.min_lambda / self.base_lambda) * \
                   0.5 * (1 + math.cos(math.pi * epoch / self.total_epochs))

        elif self.schedule_type == 'exponential_decay':
            gamma = -math.log(self.min_lambda / self.base_lambda) / self.total_epochs
            return math.exp(-gamma * epoch)

        elif self.schedule_type == 'warmup_then_decay':
            if epoch < self.warmup_epochs:
                return epoch / self.warmup_epochs
            else:
                progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
                return max(self.min_lambda / self.base_lambda,
                          math.exp(-3.0 * progress))

        return 1.0

    def compute_regularization_loss(self, model: nn.Module,
                                  gradients: Optional[Dict] = None) -> torch.Tensor:
        schedule_multiplier = self._get_schedule_multiplier(self.current_epoch)
        effective_lambda = self.base_lambda * schedule_multiplier

        reg_loss = 0.0
        for param in model.parameters():
            if param.requires_grad:
                reg_loss += effective_lambda * torch.sum(param ** 2)

        return 0.5 * reg_loss

    def get_effective_lambda(self, param_name: str = None) -> float:
        schedule_multiplier = self._get_schedule_multiplier(self.current_epoch)
        return self.base_lambda * schedule_multiplier

class GroupWeightDecay(WeightDecayVariant):
    def __init__(self, base_lambda: float = 0.01,
                 group_lambdas: Optional[Dict[str, float]] = None):
        super().__init__(base_lambda)
        self.group_lambdas = group_lambdas or {
            'embedding': 0.001,
            'attention': 0.01,
            'feedforward': 0.01,
            'output': 0.05,
            'bias': 0.0
        }

    def _get_param_group(self, param_name: str) -> str:
        param_name_lower = param_name.lower()

        if 'embedding' in param_name_lower:
            return 'embedding'
        elif 'attention' in param_name_lower or 'attn' in param_name_lower:
            return 'attention'
        elif 'output' in param_name_lower or 'classifier' in param_name_lower:
            return 'output'
        elif 'bias' in param_name_lower:
            return 'bias'
        elif any(term in param_name_lower for term in ['linear', 'dense', 'fc', 'feedforward', 'ff']):
            return 'feedforward'
        else:
            return 'default'

    def compute_regularization_loss(self, model: nn.Module,
                                  gradients: Optional[Dict] = None) -> torch.Tensor:
        reg_loss = 0.0

        for name, param in model.named_parameters():
            if param.requires_grad:
                group = self._get_param_group(name)
                group_lambda = self.group_lambdas.get(group, self.base_lambda)
                reg_loss += group_lambda * torch.sum(param ** 2)

        return 0.5 * reg_loss

    def get_effective_lambda(self, param_name: str = None) -> float:
        if param_name is None:
            return self.base_lambda
        group = self._get_param_group(param_name)
        return self.group_lambdas.get(group, self.base_lambda)

class AdvancedRegularizationTrainer:
    def __init__(self, model: nn.Module, regularizer: WeightDecayVariant,
                 optimizer: optim.Optimizer, device: str = 'cpu'):
        self.model = model.to(device)
        self.regularizer = regularizer
        self.optimizer = optimizer
        self.device = device

        self.train_losses = []
        self.val_losses = []
        self.regularization_losses = []
        self.effective_lambdas = []

    def get_gradients(self) -> Dict[str, torch.Tensor]:
        gradients = {}
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                gradients[name] = param.grad.clone()
        return gradients

    def train_step(self, X: torch.Tensor, y: torch.Tensor, epoch: int) -> Dict[str, float]:
        self.model.train()

        X, y = X.to(self.device), y.to(self.device)
        predictions = self.model(X)

        if len(y.shape) == 1 and len(predictions.shape) == 2:
            y = y.unsqueeze(1)
        main_loss = nn.MSELoss()(predictions, y)

        self.optimizer.zero_grad()
        main_loss.backward(retain_graph=True)

        gradients = self.get_gradients()

        self.regularizer.update_state(epoch, gradients)

        reg_loss = self.regularizer.compute_regularization_loss(self.model, gradients)

        if reg_loss.requires_grad:
            reg_loss.backward()

        self.optimizer.step()

        self.train_losses.append(main_loss.item())
        self.regularization_losses.append(reg_loss.item())
        self.effective_lambdas.append(self.regularizer.get_effective_lambda())

        return {
            'main_loss': main_loss.item(),
            'reg_loss': reg_loss.item(),
            'total_loss': main_loss.item() + reg_loss.item(),
            'effective_lambda': self.regularizer.get_effective_lambda()
        }

    def evaluate(self, X: torch.Tensor, y: torch.Tensor) -> float:
        self.model.eval()
        with torch.no_grad():
            X, y = X.to(self.device), y.to(self.device)
            predictions = self.model(X)

            if len(y.shape) == 1 and len(predictions.shape) == 2:
                y = y.unsqueeze(1)

            loss = nn.MSELoss()(predictions, y)
            self.val_losses.append(loss.item())

        return loss.item()

    def train(self, train_loader, val_loader, epochs: int) -> Dict[str, List]:
        for epoch in range(epochs):
            epoch_metrics = []

            for batch_idx, (X, y) in enumerate(train_loader):
                metrics = self.train_step(X, y, epoch)
                epoch_metrics.append(metrics)

            val_losses = []
            for X_val, y_val in val_loader:
                val_loss = self.evaluate(X_val, y_val)
                val_losses.append(val_loss)

            if epoch % 10 == 0:
                avg_train_loss = np.mean([m['main_loss'] for m in epoch_metrics])
                avg_reg_loss = np.mean([m['reg_loss'] for m in epoch_metrics])
                avg_val_loss = np.mean(val_losses)
                current_lambda = epoch_metrics[-1]['effective_lambda']

                print(f"Epoch {epoch:3d}: Train={avg_train_loss:.4f}, "
                      f"Reg={avg_reg_loss:.4f}, Val={avg_val_loss:.4f}, "
                      f"λ={current_lambda:.6f}")

        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'regularization_losses': self.regularization_losses,
            'effective_lambdas': self.effective_lambdas
        }

# ---- Part C: Experimental comparison ----

def create_test_model(input_size: int = 10, hidden_sizes: List[int] = [64, 32],
                     output_size: int = 1) -> nn.Module:
    layers = []
    prev_size = input_size

    for i, hidden_size in enumerate(hidden_sizes):
        layers.extend([
            nn.Linear(prev_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1)
        ])
        prev_size = hidden_size

    layers.append(nn.Linear(prev_size, output_size))

    return nn.Sequential(*layers)

def generate_synthetic_data(n_samples: int = 1000, n_features: int = 10,
                           noise: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(42)
    X = torch.randn(n_samples, n_features)

    true_weights = torch.randn(n_features)
    true_weights[n_features//2:] = 0

    y = X @ true_weights + noise * torch.randn(n_samples)
    return X, y

def compare_regularization_variants():
    # NOTE: reduced from 50 epochs to 10 epochs for speed (harness adaptation)
    EPOCHS = 10

    X, y = generate_synthetic_data(n_samples=2000, n_features=20)

    n_train = 1500
    X_train, X_val = X[:n_train], X[n_train:]
    y_train, y_val = y[:n_train], y[n_train:]

    from torch.utils.data import TensorDataset, DataLoader

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    class StandardL2(WeightDecayVariant):
        def compute_regularization_loss(self, model, gradients=None):
            reg_loss = 0.0
            for param in model.parameters():
                if param.requires_grad:
                    reg_loss += self.base_lambda * torch.sum(param ** 2)
            return 0.5 * reg_loss

        def get_effective_lambda(self, param_name=None):
            return self.base_lambda

    regularizers = {
        'Standard L2': StandardL2,
        'Adaptive': AdaptiveWeightDecay,
        'Layer-wise': LayerwiseWeightDecay,
        'Temporal': TemporalWeightDecay,
        'Group': GroupWeightDecay
    }

    results = {}

    for name, regularizer_class in regularizers.items():
        print(f"\nTraining with {name} regularization...")

        torch.manual_seed(42)
        model = create_test_model(input_size=20)

        if name == 'Temporal':
            regularizer = regularizer_class(base_lambda=0.01, total_epochs=EPOCHS,
                                          schedule_type='cosine_annealing')
        else:
            regularizer = regularizer_class(base_lambda=0.01)

        optimizer = optim.Adam(model.parameters(), lr=0.001)

        trainer = AdvancedRegularizationTrainer(model, regularizer, optimizer)

        history = trainer.train(train_loader, val_loader, epochs=EPOCHS)

        results[name] = history

    return results


# ---- Run and check claims ----

print("Advanced Weight Decay Variants Comparison")
print("="*50)
print("Running experiments (reduced to 10 epochs for speed)...")
results = compare_regularization_variants()

print("\n" + "="*50)
print("ANALYSIS SUMMARY")
print("="*50)

for name, history in results.items():
    final_train_loss = np.mean(history['train_losses'][-20:])
    final_val_loss = np.mean(history['val_losses'][-5:])
    final_reg_loss = np.mean(history['regularization_losses'][-20:])
    final_lambda = np.mean(history['effective_lambdas'][-20:])

    overfitting_gap = final_val_loss - final_train_loss

    print(f"\n{name}:")
    print(f"  Final Train Loss: {final_train_loss:.6f}")
    print(f"  Final Val Loss:   {final_val_loss:.6f}")
    print(f"  Overfitting Gap:  {overfitting_gap:.6f}")
    print(f"  Reg Loss:         {final_reg_loss:.6f}")
    print(f"  Effective λ:      {final_lambda:.6f}")

# ---- Claim checks ----

print("\n" + "="*50)
print("CLAIM VERIFICATION")
print("="*50)

# Claim 1: AdaptiveWeightDecay effective lambda changes (adapts to gradient norms)
adaptive_lambdas = results['Adaptive']['effective_lambdas']
lambda_varies = max(adaptive_lambdas) > min(adaptive_lambdas)
print(f"\nClaim 1 - Adaptive λ varies over time: {lambda_varies}")
print(f"  Min λ={min(adaptive_lambdas):.6f}, Max λ={max(adaptive_lambdas):.6f}")

# Claim 2: Temporal λ starts at max and decreases (cosine annealing)
temporal_lambdas = results['Temporal']['effective_lambdas']
temporal_start = temporal_lambdas[0]
temporal_end = temporal_lambdas[-1]
temporal_decreases = temporal_start > temporal_end
print(f"\nClaim 2 - Temporal λ decreases over time (cosine annealing): {temporal_decreases}")
print(f"  Start λ={temporal_start:.6f}, End λ={temporal_end:.6f}")

# Claim 3: Standard L2 has constant effective lambda
std_lambdas = results['Standard L2']['effective_lambdas']
std_constant = max(std_lambdas) == min(std_lambdas)
print(f"\nClaim 3 - Standard L2 has constant λ: {std_constant}")
print(f"  Min λ={min(std_lambdas):.6f}, Max λ={max(std_lambdas):.6f}")

# Claim 4: All variants produce finite (non-NaN) losses
all_finite = True
for name, history in results.items():
    if any(not math.isfinite(v) for v in history['train_losses']):
        all_finite = False
        print(f"  FAIL: {name} train losses contain non-finite values")
    if any(not math.isfinite(v) for v in history['val_losses']):
        all_finite = False
        print(f"  FAIL: {name} val losses contain non-finite values")
print(f"\nClaim 4 - All variants produce finite losses: {all_finite}")

# Claim 5: Group weight decay assigns different lambdas to different param groups
gwd = GroupWeightDecay(base_lambda=0.01)
simple_model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 1))
# The linear layers' named params contain "weight" -> mapped to "feedforward" group
# Bias params -> "bias" group with lambda=0.0
lambdas_seen = set()
for name, _ in simple_model.named_parameters():
    l = gwd.get_effective_lambda(name)
    lambdas_seen.add(l)
group_diff = len(lambdas_seen) > 1
print(f"\nClaim 5 - GroupWeightDecay assigns different λ to different param types: {group_diff}")
print(f"  Unique λ values seen: {sorted(lambdas_seen)}")

# Claim 6: LayerwiseWeightDecay assigns different lambdas based on layer depth
lwd = LayerwiseWeightDecay(base_lambda=0.01, decay_factor=1.5)
layer_lambdas = {name: lwd.get_effective_lambda(name) for name, _ in simple_model.named_parameters()}
layer_lambda_values = list(layer_lambdas.values())
layerwise_diff = len(set(layer_lambda_values)) > 1
print(f"\nClaim 6 - LayerwiseWeightDecay assigns different λ per layer depth: {layerwise_diff}")
for name, lval in layer_lambdas.items():
    print(f"  {name}: λ={lval:.4f}")

print("\n" + "="*50)
print("HARNESS COMPLETE")
print("="*50)
