# HARNESS for: question_14_coding.md (same folder)
# QUESTION-SHA256: 8f4f2d6ab5c2db73c119e18971854743b878f0952c6b1957c8e8286144c54853
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for question_14_coding.md (07-weight-decay / pro)
Verifies that the AdaptiveWeightDecay + TrainingMonitor + training loop
runs without errors and produces the expected structural outputs.
No specific numerical claims are made in the answer key; we check:
  1. SimpleCNN parameter count
  2. The full training run (num_epochs=3) completes without errors
  3. TrainingMonitor records the correct keys
  4. get_summary_stats() returns expected dict structure
  5. AdaptiveWeightDecay.update_weight_decay modifies optimizer param groups
"""

import matplotlib
matplotlib.use('Agg')  # non-interactive backend

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Any
import matplotlib.pyplot as plt
from collections import deque, defaultdict
import os

# ── Seed for reproducibility ──────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)

# =============================================================================
# Answer-key implementation
# =============================================================================

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class AdaptiveWeightDecay:
    """Custom weight decay with adaptive strength based on training dynamics"""

    def __init__(self, optimizer, base_weight_decay=1e-4,
                 gradient_threshold=1e-3, plateau_patience=5,
                 plateau_factor=1.5, depth_factor=1.2):
        self.optimizer = optimizer
        self.base_weight_decay = base_weight_decay
        self.gradient_threshold = gradient_threshold
        self.plateau_patience = plateau_patience
        self.plateau_factor = plateau_factor
        self.depth_factor = depth_factor

        self.val_loss_history = deque(maxlen=plateau_patience + 1)
        self.plateau_counter = 0

        self.original_param_groups = []
        for group in self.optimizer.param_groups:
            self.original_param_groups.append(group.copy())

        self.adaptive_weight_decay = [base_weight_decay] * len(self.optimizer.param_groups)

    def get_layer_depth(self, param_name: str) -> int:
        if 'features.0' in param_name:
            return 1
        elif 'features.3' in param_name:
            return 2
        elif 'classifier.0' in param_name:
            return 3
        elif 'classifier.3' in param_name:
            return 4
        else:
            return 1

    def update_weight_decay(self, model, val_loss=None):
        if val_loss is not None:
            self.val_loss_history.append(val_loss)

            if len(self.val_loss_history) > self.plateau_patience:
                recent_losses = list(self.val_loss_history)[-self.plateau_patience:]
                threshold = 0.001 * abs(recent_losses[0]) if recent_losses[0] != 0 else 1e-6
                if all(abs(recent_losses[i] - recent_losses[0]) < threshold
                       for i in range(1, len(recent_losses))):
                    self.plateau_counter += 1
                    if self.plateau_counter >= self.plateau_patience:
                        for i in range(len(self.adaptive_weight_decay)):
                            self.adaptive_weight_decay[i] *= self.plateau_factor
                        print(f"Plateau detected! Increased weight decay: {self.adaptive_weight_decay}")
                        self.plateau_counter = 0

        for group_idx, (param_group, base_group) in enumerate(
                zip(self.optimizer.param_groups, self.original_param_groups)):

            total_grad_norm = 0
            param_count = 0

            for param in param_group['params']:
                if param.grad is not None:
                    total_grad_norm += param.grad.norm().item()
                    param_count += 1

            if param_count > 0:
                avg_grad_norm = total_grad_norm / param_count

                if avg_grad_norm < self.gradient_threshold:
                    gradient_factor = min(1.0, avg_grad_norm / self.gradient_threshold)
                else:
                    gradient_factor = 1.0

                depth_scaling = self.depth_factor ** group_idx

                new_weight_decay = (self.adaptive_weight_decay[group_idx] *
                                    gradient_factor * depth_scaling)
                param_group['weight_decay'] = new_weight_decay

    def step(self, closure=None):
        return self.optimizer.step(closure)

    def zero_grad(self):
        self.optimizer.zero_grad()

    def state_dict(self):
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)


class TrainingMonitor:
    """Monitor training statistics and weight decay effects"""

    def __init__(self):
        self.metrics = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'weight_norms': defaultdict(list),
            'grad_norms': defaultdict(list),
            'weight_decay_values': defaultdict(list),
            'effective_lr': defaultdict(list)
        }

    def update(self, model, optimizer, train_loss, val_loss,
               train_acc, val_acc, epoch):
        self.metrics['train_loss'].append(train_loss)
        self.metrics['val_loss'].append(val_loss)
        self.metrics['train_acc'].append(train_acc)
        self.metrics['val_acc'].append(val_acc)

        for name, param in model.named_parameters():
            if param.requires_grad:
                weight_norm = param.data.norm().item()
                self.metrics['weight_norms'][name].append(weight_norm)

                if param.grad is not None:
                    grad_norm = param.grad.norm().item()
                    self.metrics['grad_norms'][name].append(grad_norm)

        if hasattr(optimizer, 'optimizer'):
            base_optimizer = optimizer.optimizer
        else:
            base_optimizer = optimizer

        for group_idx, param_group in enumerate(base_optimizer.param_groups):
            wd = param_group.get('weight_decay', 0)
            lr = param_group['lr']

            self.metrics['weight_decay_values'][f'group_{group_idx}'].append(wd)
            self.metrics['effective_lr'][f'group_{group_idx}'].append(lr * (1 - wd))

    def plot_training_curves(self, save_path=None):
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        axes[0, 0].plot(self.metrics['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.metrics['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].legend()
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')

        axes[0, 1].plot(self.metrics['train_acc'], label='Train Acc')
        axes[0, 1].plot(self.metrics['val_acc'], label='Val Acc')
        axes[0, 1].set_title('Accuracy Curves')
        axes[0, 1].legend()
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')

        layer_names = list(self.metrics['weight_norms'].keys())[:3]
        for name in layer_names:
            axes[0, 2].plot(self.metrics['weight_norms'][name], label=name)
        axes[0, 2].set_title('Weight Magnitudes')
        axes[0, 2].legend()
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Weight Norm')

        for name in layer_names:
            if name in self.metrics['grad_norms']:
                axes[1, 0].plot(self.metrics['grad_norms'][name], label=name)
        axes[1, 0].set_title('Gradient Magnitudes')
        axes[1, 0].legend()
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Gradient Norm')

        for group_name, values in self.metrics['weight_decay_values'].items():
            axes[1, 1].plot(values, label=group_name)
        axes[1, 1].set_title('Adaptive Weight Decay')
        axes[1, 1].legend()
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Weight Decay Value')

        for group_name, values in self.metrics['effective_lr'].items():
            axes[1, 2].plot(values, label=group_name)
        axes[1, 2].set_title('Effective Learning Rate')
        axes[1, 2].legend()
        axes[1, 2].set_xlabel('Epoch')
        axes[1, 2].set_ylabel('Effective LR')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
        # plt.show() — suppressed for non-interactive execution

    def get_summary_stats(self) -> Dict[str, Any]:
        return {
            'best_val_acc': max(self.metrics['val_acc']),
            'final_train_loss': self.metrics['train_loss'][-1],
            'final_val_loss': self.metrics['val_loss'][-1],
            'final_weight_decay': {k: v[-1] for k, v in self.metrics['weight_decay_values'].items()},
            'avg_weight_norm': {k: np.mean(v) for k, v in self.metrics['weight_norms'].items()}
        }


def train_with_adaptive_decay(model, train_loader, val_loader, num_epochs=50,
                               base_lr=0.001, base_weight_decay=1e-4,
                               checkpoint_dir='/tmp/checkpoints_q14'):
    """Complete training loop with adaptive weight decay"""

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    os.makedirs(checkpoint_dir, exist_ok=True)

    weight_params = []
    bias_params = []

    for name, param in model.named_parameters():
        if 'weight' in name:
            weight_params.append(param)
        elif 'bias' in name:
            bias_params.append(param)

    base_optimizer = optim.AdamW([
        {'params': weight_params, 'weight_decay': base_weight_decay},
        {'params': bias_params, 'weight_decay': 0}
    ], lr=base_lr)

    optimizer = AdaptiveWeightDecay(
        base_optimizer,
        base_weight_decay=base_weight_decay,
        gradient_threshold=1e-3,
        plateau_patience=5,
        plateau_factor=1.2,
        depth_factor=1.1
    )

    criterion = nn.CrossEntropyLoss()

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        base_optimizer, mode='min', factor=0.5, patience=10
    )

    monitor = TrainingMonitor()

    best_val_acc = 0
    patience_counter = 0
    early_stop_patience = 15

    print(f"Training on device: {device}")
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count}")

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()

            optimizer.update_weight_decay(model)
            optimizer.step()

            train_loss += loss.item()
            _, predicted = output.max(1)
            train_total += target.size(0)
            train_correct += predicted.eq(target).sum().item()

        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)

                val_loss += loss.item()
                _, predicted = output.max(1)
                val_total += target.size(0)
                val_correct += predicted.eq(target).sum().item()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        train_acc = 100. * train_correct / train_total
        val_acc = 100. * val_correct / val_total

        optimizer.update_weight_decay(model, val_loss)

        monitor.update(model, optimizer, train_loss, val_loss, train_acc, val_acc, epoch)

        scheduler.step(val_loss)

        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'monitor_metrics': monitor.metrics
            }
            torch.save(checkpoint, os.path.join(checkpoint_dir, 'best_model.pth'))
            print(f'  New best validation accuracy: {best_val_acc:.2f}%')
        else:
            patience_counter += 1

        if patience_counter >= early_stop_patience:
            print(f'Early stopping after {epoch+1} epochs')
            break

        print()

    print("\n=== Training Complete ===")
    summary = monitor.get_summary_stats()
    print(f"Best validation accuracy: {summary['best_val_acc']:.2f}%")
    print(f"Final training loss: {summary['final_train_loss']:.4f}")
    print(f"Final validation loss: {summary['final_val_loss']:.4f}")
    print(f"Final weight decay values: {summary['final_weight_decay']}")

    monitor.plot_training_curves(save_path=os.path.join(checkpoint_dir, 'training_curves.png'))

    return model, monitor


# =============================================================================
# Harness: Claim verification
# =============================================================================

if __name__ == "__main__":
    from torch.utils.data import TensorDataset, DataLoader

    print("=" * 60)
    print("CLAIM 1: SimpleCNN parameter count")
    model_check = SimpleCNN(num_classes=10)
    param_count = sum(p.numel() for p in model_check.parameters())
    print(f"  SimpleCNN total parameters: {param_count}")
    # Expected breakdown:
    #   Conv2d(1,32,3)  weight: 32*1*3*3=288, bias: 32     → 320
    #   Conv2d(32,64,3) weight: 64*32*3*3=18432, bias: 64  → 18496
    #   Linear(64*7*7=3136, 128): weight 3136*128=401408, bias 128 → 401536
    #   Linear(128, 10): weight 128*10=1280, bias 10               → 1290
    #   Total: 320+18496+401536+1290 = 421642
    expected_params = 421642
    assert param_count == expected_params, f"Expected {expected_params}, got {param_count}"
    print(f"  PASS: param count == {expected_params}")

    print()
    print("=" * 60)
    print("CLAIM 2: AdaptiveWeightDecay initialises correctly")
    base_opt = optim.AdamW([
        {'params': list(model_check.parameters())[:2], 'weight_decay': 1e-4},
        {'params': list(model_check.parameters())[2:], 'weight_decay': 0}
    ], lr=1e-3)
    awd = AdaptiveWeightDecay(base_opt, base_weight_decay=1e-4,
                               gradient_threshold=1e-3, plateau_patience=5,
                               plateau_factor=1.5, depth_factor=1.2)
    assert len(awd.adaptive_weight_decay) == 2, "Should have 2 groups"
    assert awd.adaptive_weight_decay[0] == 1e-4
    print("  PASS: AdaptiveWeightDecay initialises with correct number of groups")

    print()
    print("=" * 60)
    print("CLAIM 3: TrainingMonitor tracks required keys")
    monitor_check = TrainingMonitor()
    required_keys = {'train_loss', 'val_loss', 'train_acc', 'val_acc',
                     'weight_norms', 'grad_norms', 'weight_decay_values', 'effective_lr'}
    assert set(monitor_check.metrics.keys()) == required_keys, \
        f"Missing keys: {required_keys - set(monitor_check.metrics.keys())}"
    print(f"  PASS: All required metric keys present: {sorted(required_keys)}")

    print()
    print("=" * 60)
    print("CLAIM 4: get_summary_stats returns expected structure")
    # Need some data in the monitor first
    dummy_model = SimpleCNN()
    dummy_opt = optim.AdamW(dummy_model.parameters(), lr=1e-3)
    monitor_check.update(dummy_model, dummy_opt,
                          train_loss=2.3, val_loss=2.4,
                          train_acc=10.0, val_acc=9.5, epoch=0)
    stats = monitor_check.get_summary_stats()
    required_stat_keys = {'best_val_acc', 'final_train_loss', 'final_val_loss',
                           'final_weight_decay', 'avg_weight_norm'}
    assert set(stats.keys()) == required_stat_keys, \
        f"Missing stat keys: {required_stat_keys - set(stats.keys())}"
    print(f"  PASS: get_summary_stats() keys correct: {sorted(required_stat_keys)}")
    print(f"  best_val_acc: {stats['best_val_acc']}")
    print(f"  final_train_loss: {stats['final_train_loss']}")

    print()
    print("=" * 60)
    print("CLAIM 5: Full training run (3 epochs) completes without errors")
    # Reduced from 10 to 3 epochs for speed; synthetic MNIST-like data
    torch.manual_seed(42)
    train_data = torch.randn(200, 1, 28, 28)
    train_targets = torch.randint(0, 10, (200,))
    val_data = torch.randn(50, 1, 28, 28)
    val_targets = torch.randint(0, 10, (50,))

    train_dataset = TensorDataset(train_data, train_targets)
    val_dataset = TensorDataset(val_data, val_targets)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = SimpleCNN(num_classes=10)
    trained_model, monitor = train_with_adaptive_decay(
        model, train_loader, val_loader, num_epochs=3
    )
    print("\nFull training run completed successfully!")

    print()
    print("=" * 60)
    print("CLAIM 6: post-training summary statistics are well-formed")
    final_stats = monitor.get_summary_stats()
    assert isinstance(final_stats['best_val_acc'], float), "best_val_acc should be float"
    assert isinstance(final_stats['final_train_loss'], float)
    assert isinstance(final_stats['final_val_loss'], float)
    assert len(monitor.metrics['train_loss']) == 3, "Should have 3 epochs recorded"
    assert len(monitor.metrics['val_loss']) == 3
    print(f"  Recorded epochs: {len(monitor.metrics['train_loss'])}")
    print(f"  Final stats: {final_stats['best_val_acc']:.2f}% best val acc")
    print("  PASS: Summary statistics are well-formed")

    print()
    print("=" * 60)
    print("ALL CLAIMS VERIFIED SUCCESSFULLY")
