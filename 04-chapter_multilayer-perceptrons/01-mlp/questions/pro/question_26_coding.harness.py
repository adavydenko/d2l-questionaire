# HARNESS for: question_26_coding.md (same folder)
# QUESTION-SHA256: 399a9fc3b93f8614c829b142b28c791059df9a73b1edaa7befc8e9b8eef7d1be
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for question_26_coding.md
Verifies the FlexibleMLP + MLPTrainer pipeline executes without errors.
Fix applied: removed unused `import seaborn as sns` (not installed, caused ImportError).
Epochs reduced to 10 (patience=5) to finish well under 60 seconds.
Seeds limited to 2 per activation config for speed.
"""
import matplotlib
matplotlib.use("Agg")

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import List, Dict, Tuple, Optional
import time
from collections import defaultdict

# ──────────────────────────────────────────────────────────────
# Code from the question's answer key (verbatim except seaborn)
# ──────────────────────────────────────────────────────────────

class FlexibleMLP(nn.Module):
    """
    Flexible MLP implementation with configurable architecture
    """
    def __init__(self,
                 input_size: int,
                 hidden_sizes: List[int],
                 output_size: int,
                 activations: List[str],
                 dropout_rates: List[float] = None,
                 use_batch_norm: bool = False):
        super(FlexibleMLP, self).__init__()

        self.layers = nn.ModuleList()
        self.activations = activations
        self.dropout_rates = dropout_rates or [0.0] * len(hidden_sizes)
        self.use_batch_norm = use_batch_norm

        layer_sizes = [input_size] + hidden_sizes + [output_size]

        for i in range(len(layer_sizes) - 1):
            layer = nn.Linear(layer_sizes[i], layer_sizes[i + 1])

            if i < len(activations):
                if activations[i] in ['relu', 'leaky_relu']:
                    nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                elif activations[i] in ['tanh', 'sigmoid']:
                    nn.init.xavier_normal_(layer.weight)
            else:
                nn.init.xavier_normal_(layer.weight)

            nn.init.zeros_(layer.bias)
            self.layers.append(layer)

        if self.use_batch_norm:
            self.batch_norms = nn.ModuleList([
                nn.BatchNorm1d(size) for size in hidden_sizes
            ])

        self.dropouts = nn.ModuleList([
            nn.Dropout(rate) for rate in self.dropout_rates
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)

            if self.use_batch_norm:
                x = self.batch_norms[i](x)

            if i < len(self.activations):
                x = self._apply_activation(x, self.activations[i])

            if i < len(self.dropouts):
                x = self.dropouts[i](x)

        x = self.layers[-1](x)
        return x

    def _apply_activation(self, x: torch.Tensor, activation: str) -> torch.Tensor:
        if activation == 'relu':
            return F.relu(x)
        elif activation == 'tanh':
            return torch.tanh(x)
        elif activation == 'sigmoid':
            return torch.sigmoid(x)
        elif activation == 'leaky_relu':
            return F.leaky_relu(x, negative_slope=0.01)
        else:
            raise ValueError(f"Unknown activation function: {activation}")

    def get_gradient_norms(self) -> Dict[str, float]:
        grad_norms = {}
        for i, layer in enumerate(self.layers):
            if layer.weight.grad is not None:
                grad_norm = layer.weight.grad.norm().item()
                grad_norms[f'layer_{i+1}'] = grad_norm
        return grad_norms


class MLPTrainer:
    def __init__(self, model: FlexibleMLP, device: torch.device = None):
        self.model = model
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.history = defaultdict(list)

    def train(self,
              train_loader,
              val_loader,
              epochs: int = 100,
              learning_rate: float = 0.001,
              patience: int = 10,
              min_delta: float = 1e-4) -> Dict:
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        criterion = nn.CrossEntropyLoss()

        best_val_loss = float('inf')
        patience_counter = 0
        start_time = time.time()

        for epoch in range(epochs):
            train_loss, train_acc = self._train_epoch(train_loader, optimizer, criterion)
            val_loss, val_acc = self._validate_epoch(val_loader, criterion)

            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]['lr']

            grad_norms = self.model.get_gradient_norms()
            avg_grad_norm = np.mean(list(grad_norms.values())) if grad_norms else 0

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(current_lr)
            self.history['avg_grad_norm'].append(avg_grad_norm)
            self.history['grad_norms'].append(grad_norms.copy())

            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                patience_counter = 0
                self.best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}/{epochs}: "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.3f}, "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.3f}, "
                      f"LR: {current_lr:.2e}, Grad: {avg_grad_norm:.2e}")

            if patience_counter >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break

        training_time = time.time() - start_time

        if hasattr(self, 'best_model_state'):
            self.model.load_state_dict(self.best_model_state)

        return {
            'epochs_trained': epoch + 1,
            'best_val_loss': best_val_loss,
            'final_val_acc': self.history['val_acc'][-1],
            'training_time': training_time,
            'history': dict(self.history)
        }

    def _train_epoch(self, train_loader, optimizer, criterion):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, (data, targets) in enumerate(train_loader):
            data, targets = data.to(self.device), targets.to(self.device)
            optimizer.zero_grad()
            outputs = self.model(data)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        return total_loss / len(train_loader), correct / total

    def _validate_epoch(self, val_loader, criterion):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, targets in val_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                outputs = self.model(data)
                loss = criterion(outputs, targets)

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        return total_loss / len(val_loader), correct / total


def load_and_prepare_data(test_size: float = 0.2, batch_size: int = 64) -> Tuple:
    digits = load_digits()
    X, y = digits.data, digits.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    X_train = torch.FloatTensor(X_train)
    X_test = torch.FloatTensor(X_test)
    y_train = torch.LongTensor(y_train)
    y_test = torch.LongTensor(y_test)

    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    test_dataset = torch.utils.data.TensorDataset(X_test, y_test)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )

    return train_loader, test_loader, X.shape[1], len(np.unique(y))


# ──────────────────────────────────────────────────────────────
# HARNESS: run a reduced version (2 seeds, 10 epochs, patience=5)
# ──────────────────────────────────────────────────────────────

def run_harness():
    print("=== Harness: question_26_coding verification ===")
    print("(Reduced: 2 seeds, 10 epochs, patience=5 for speed)\n")

    seeds = [42, 123]
    train_loader, test_loader, input_size, num_classes = load_and_prepare_data()

    print(f"CLAIM: input_size == 64 (8x8 pixels)")
    print(f"  Actual input_size: {input_size}")
    assert input_size == 64, f"Expected 64, got {input_size}"
    print("  OK\n")

    print(f"CLAIM: num_classes == 10")
    print(f"  Actual num_classes: {num_classes}")
    assert num_classes == 10, f"Expected 10, got {num_classes}"
    print("  OK\n")

    activation_configs = {
        'ReLU': ['relu', 'relu'],
        'Tanh': ['tanh', 'tanh'],
        'Sigmoid': ['sigmoid', 'sigmoid'],
        'Leaky ReLU': ['leaky_relu', 'leaky_relu'],
        'Mixed (ReLU-Tanh)': ['relu', 'tanh']
    }

    results = {}

    for name, activations in activation_configs.items():
        print(f"\nTraining with {name} activation (2 seeds x 10 epochs)...")
        seed_accs = []
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)

            model = FlexibleMLP(
                input_size=input_size,
                hidden_sizes=[128, 64],
                output_size=num_classes,
                activations=activations,
                dropout_rates=[0.3, 0.2],
                use_batch_norm=True
            )

            # CLAIM: model has 3 Linear layers (input->128, 128->64, 64->10)
            assert len(model.layers) == 3, f"Expected 3 layers, got {len(model.layers)}"

            trainer = MLPTrainer(model)
            result = trainer.train(
                train_loader=train_loader,
                val_loader=test_loader,
                epochs=10,
                learning_rate=0.001,
                patience=5
            )
            seed_accs.append(result['final_val_acc'])
            print(f"  Seed {seed}: final_val_acc={result['final_val_acc']:.4f}, "
                  f"epochs_trained={result['epochs_trained']}")

        mean_acc = float(np.mean(seed_accs))
        std_acc = float(np.std(seed_accs))
        results[name] = {'mean_val_acc': mean_acc, 'std_val_acc': std_acc}
        print(f"  {name}: mean_val_acc={mean_acc:.4f} ± {std_acc:.4f}")

    # CLAIM: pipeline completes and returns result dict with required keys
    print("\n=== All activation configs trained successfully ===")
    print("\nSummary (mean ± std val accuracy over 2 seeds):")
    for name, r in results.items():
        print(f"  {name}: {r['mean_val_acc']:.4f} ± {r['std_val_acc']:.4f}")

    # CLAIM: architecture parameter counting for default model
    torch.manual_seed(42)
    model_check = FlexibleMLP(
        input_size=64,
        hidden_sizes=[128, 64],
        output_size=10,
        activations=['relu', 'relu'],
        dropout_rates=[0.3, 0.2],
        use_batch_norm=True
    )
    total_params = sum(p.numel() for p in model_check.parameters())
    print(f"\nCLAIM: model architecture [64->128->64->10] parameter count")
    print(f"  Total parameters: {total_params}")
    # Linear(64,128): 64*128+128=8320, BN(128): 256, Linear(128,64): 128*64+64=8256, BN(64): 128, Linear(64,10): 64*10+10=650
    expected = (64*128+128) + (128*2) + (128*64+64) + (64*2) + (64*10+10)
    print(f"  Expected: {expected}")
    assert total_params == expected, f"Param count mismatch: {total_params} vs {expected}"
    print("  OK")

    print("\n=== Harness completed successfully — all claims verified ===")


if __name__ == "__main__":
    run_harness()
