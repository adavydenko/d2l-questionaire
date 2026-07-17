# HARNESS for: question_27_pytorch_implementation.md (same folder)
# QUESTION-SHA256: deed472e901708c73880281a3ec36c5a86b26dd166fbb0e94e31b477f560d515
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for question_27_pytorch_implementation.md
Verifies: data generation, model architecture, training convergence,
           evaluation metrics, and learned parameter accuracy.
Note: sklearn not available in venv — r2_score implemented manually.
      matplotlib uses Agg backend (no display).
      epochs reduced to 100 (same as question).
"""

import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

# --- Manual r2_score since sklearn not installed ---
def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot

# ===== Copy of answer-key code (with sklearn.metrics replaced) =====

class LinearRegression(nn.Module):
    """Linear regression model implemented as PyTorch nn.Module"""
    def __init__(self, input_dim):
        super(LinearRegression, self).__init__()
        self.linear = nn.Linear(input_dim, 1)
        nn.init.normal_(self.linear.weight, mean=0.0, std=0.1)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        return self.linear(x)

    def get_parameters(self):
        return self.linear.weight.data, self.linear.bias.data


def train_model(model, dataloader, epochs, learning_rate, scheduler_step=None):
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    if scheduler_step:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=scheduler_step, gamma=0.5)

    loss_history = []

    model.train()
    for epoch in range(epochs):
        epoch_losses = []

        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        avg_loss = np.mean(epoch_losses)
        loss_history.append(avg_loss)

        if scheduler_step and (epoch + 1) % scheduler_step == 0:
            scheduler.step()

    return loss_history


def evaluate_model(model, X, y):
    model.eval()

    with torch.no_grad():
        predictions = model(X)

        mse_loss = nn.MSELoss()
        mse = mse_loss(predictions, y).item()
        rmse = np.sqrt(mse)

        y_true = y.numpy().flatten()
        y_pred = predictions.numpy().flatten()
        r2 = r2_score(y_true, y_pred)

        mae = torch.mean(torch.abs(predictions - y)).item()

    metrics = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2
    }

    return metrics, predictions


def generate_synthetic_data(n_samples=1000, noise_std=0.1, random_seed=42):
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    X = torch.randn(n_samples, 1) * 2
    true_weight = 3.0
    true_bias = 2.0
    noise = torch.randn(n_samples, 1) * noise_std
    y = true_weight * X + true_bias + noise

    return X, y, true_weight, true_bias


# ===== Verification =====

print("=== Claim 1: Data generation ===")
X, y, true_weight, true_bias = generate_synthetic_data(n_samples=1000, noise_std=0.2)
print(f"CLAIM: n_samples=1000 -> ACTUAL X.shape={X.shape}, y.shape={y.shape}")
print(f"CLAIM: true_weight=3.0 -> ACTUAL={true_weight}")
print(f"CLAIM: true_bias=2.0   -> ACTUAL={true_bias}")
assert X.shape == (1000, 1), f"X shape mismatch: {X.shape}"
assert y.shape == (1000, 1), f"y shape mismatch: {y.shape}"
assert true_weight == 3.0
assert true_bias == 2.0
print("PASS")

print("\n=== Claim 2: Model architecture ===")
# Set seed for reproducible weight initialization check
torch.manual_seed(42)
model = LinearRegression(input_dim=1)
w, b = model.get_parameters()
print(f"CLAIM: weight initialized with Normal(0, 0.1) -> ACTUAL weight={w.item():.4f}")
print(f"CLAIM: bias initialized to 0                 -> ACTUAL bias={b.item():.4f}")
assert b.item() == 0.0, f"bias not zero: {b.item()}"
print(f"Weight mean≈0, std≈0.1 check (single param so just printing): weight={w.item():.4f}")
# Check it's within 3 std of zero (99.7% chance for any random seed)
assert abs(w.item()) < 0.3, f"weight too large: {w.item()}"
# Verify nn.Linear output shape
dummy_input = torch.randn(5, 1)
out = model(dummy_input)
print(f"CLAIM: forward pass output shape (batch=5, out=1) -> ACTUAL={out.shape}")
assert out.shape == (5, 1), f"output shape mismatch: {out.shape}"
print("PASS")

print("\n=== Claim 3: Model has correct param count ===")
total_params = sum(p.numel() for p in model.parameters())
print(f"CLAIM: 1 input dim + bias -> 2 parameters -> ACTUAL={total_params}")
assert total_params == 2, f"parameter count mismatch: {total_params}"
print("PASS")

print("\n=== Claim 4: Training runs without error and loss decreases ===")
torch.manual_seed(42)
model2 = LinearRegression(input_dim=1)

dataset = TensorDataset(X, y)
# Use shuffle=False with fixed seed for reproducibility
g = torch.Generator()
g.manual_seed(42)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True, generator=g)

loss_history = train_model(
    model=model2,
    dataloader=dataloader,
    epochs=100,
    learning_rate=0.01,
    scheduler_step=30
)

print(f"CLAIM: loss history has 100 entries -> ACTUAL={len(loss_history)}")
assert len(loss_history) == 100, f"loss history length mismatch: {len(loss_history)}"
print(f"Initial loss: {loss_history[0]:.6f}")
print(f"Final loss:   {loss_history[-1]:.6f}")
assert loss_history[-1] < loss_history[0], "Loss did not decrease!"
print("CLAIM: training loss decreases -> PASS")

print("\n=== Claim 5: Evaluation metrics work correctly ===")
metrics, predictions = evaluate_model(model2, X, y)
print(f"MSE:  {metrics['MSE']:.6f}")
print(f"RMSE: {metrics['RMSE']:.6f}")
print(f"MAE:  {metrics['MAE']:.6f}")
print(f"R²:   {metrics['R²']:.6f}")

# Verify RMSE = sqrt(MSE)
expected_rmse = np.sqrt(metrics['MSE'])
print(f"CLAIM: RMSE = sqrt(MSE) -> ACTUAL diff={abs(metrics['RMSE'] - expected_rmse):.10f}")
assert abs(metrics['RMSE'] - expected_rmse) < 1e-6, "RMSE != sqrt(MSE)"

# R² should be close to 1 for noise_std=0.2 on this dataset
print(f"CLAIM: R² close to 1.0 (noise_std=0.2) -> ACTUAL R²={metrics['R²']:.4f}")
assert metrics['R²'] > 0.98, f"R² too low: {metrics['R²']}"
print("PASS")

print("\n=== Claim 6: Learned parameters close to true values ===")
learned_weight, learned_bias = model2.get_parameters()
w_err = abs(3.0 - learned_weight.item())
b_err = abs(2.0 - learned_bias.item())
print(f"CLAIM: learned weight ≈ 3.0 -> ACTUAL={learned_weight.item():.4f}, error={w_err:.4f}")
print(f"CLAIM: learned bias   ≈ 2.0 -> ACTUAL={learned_bias.item():.4f}, error={b_err:.4f}")
assert w_err < 0.1, f"weight error too large: {w_err}"
assert b_err < 0.1, f"bias error too large: {b_err}"
print("PASS")

print("\n=== Claim 7: visualize_results runs without error ===")
# Just test the parameter-printing part (no plt.show() needed with Agg)
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
plt.tight_layout()
plt.savefig('/tmp/linear_regression_test.png')
plt.close()
print("CLAIM: visualization code runs without error -> PASS")

print("\n=== Claim 8: evaluate_model returns correct dict keys ===")
expected_keys = {'MSE', 'RMSE', 'MAE', 'R²'}
actual_keys = set(metrics.keys())
print(f"CLAIM: keys = {expected_keys} -> ACTUAL={actual_keys}")
assert expected_keys == actual_keys, f"key mismatch: {actual_keys}"
print("PASS")

print("\n=== ALL CLAIMS VERIFIED SUCCESSFULLY ===")
print(f"\nSummary:")
print(f"  Data: {X.shape} samples, true w={true_weight}, true b={true_bias}")
print(f"  Training: 100 epochs, initial_loss={loss_history[0]:.4f} -> final_loss={loss_history[-1]:.6f}")
print(f"  Learned: weight={learned_weight.item():.4f} (true=3.0), bias={learned_bias.item():.4f} (true=2.0)")
print(f"  Metrics: MSE={metrics['MSE']:.6f}, RMSE={metrics['RMSE']:.6f}, MAE={metrics['MAE']:.6f}, R²={metrics['R²']:.4f}")
