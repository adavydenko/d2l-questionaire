# HARNESS for: question_10_coding.md (same folder)
# QUESTION-SHA256: 241bfa82be39e57195415c205687475c21f55d381e7e04b4e59ec68c0f96900d
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for verifying question_10_coding.md
Chapter: 02-chapter_linear-regression / 05-linear-regression-concise (Pro)

Checks:
1. Feature statistics (Part C) match the answer key comments
2. Part A training loop runs without error (NaN is expected — demonstrates the convergence issue)
3. Part B compare_parameters method executes without error
4. Part C improved training converges early (avg_loss < 1.5e8 within 20 epochs)
"""
import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

# ---- Data generation (from question, DO NOT MODIFY) ----
def generate_house_data(n_samples=1000):
    np.random.seed(42)
    torch.manual_seed(42)
    X = np.random.randn(n_samples, 4)
    X[:, 0] = X[:, 0] * 500 + 2000
    X[:, 1] = np.random.randint(1, 6, n_samples)
    X[:, 2] = np.random.randint(1, 4, n_samples)
    X[:, 3] = np.random.randint(1, 50, n_samples)
    true_weights = np.array([150, 5000, 3000, -1000])
    true_bias = 50000
    y = X @ true_weights + true_bias + np.random.normal(0, 10000, n_samples)
    return torch.FloatTensor(X), torch.FloatTensor(y).unsqueeze(1)


# ---- Part C: Feature statistics claim ----
print("=" * 60)
print("PART C: FEATURE STATISTICS")
print("=" * 60)
X, y = generate_house_data(1000)
size_mean = X[:, 0].mean().item()
size_std  = X[:, 0].std().item()
bed_mean  = X[:, 1].mean().item()
bed_std   = X[:, 1].std().item()
bath_mean = X[:, 2].mean().item()
bath_std  = X[:, 2].std().item()
age_mean  = X[:, 3].mean().item()
age_std   = X[:, 3].std().item()

print(f"Size (sqft): mean={size_mean:.2f}, std={size_std:.2f}")
print(f"Bedrooms:    mean={bed_mean:.2f}, std={bed_std:.2f}")
print(f"Bathrooms:   mean={bath_mean:.2f}, std={bath_std:.2f}")
print(f"Age:         mean={age_mean:.2f}, std={age_std:.2f}")

# Expected (corrected answer key values):
# Size (sqft): mean=2015.31, std=481.96
# Bedrooms:    mean=3.03,    std=1.42
# Bathrooms:   mean=2.03,    std=0.81
# Age:         mean=24.08,   std=14.07


# ---- Part A: Complete Implementation ----
print("\n" + "=" * 60)
print("PART A: TRAINING (5 epochs, reduced from 20 for speed)")
print("NOTE: NaN loss is expected here — demonstrates Part C issue")
print("=" * 60)

class HousePriceRegression(nn.Module):
    def __init__(self, input_features, learning_rate=0.01):
        super().__init__()
        self.lr = learning_rate
        self.net = nn.Linear(input_features, 1)
        nn.init.normal_(self.net.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.net.bias)

    def forward(self, X):
        return self.net(X)

    def compute_loss(self, y_pred, y_true):
        loss_fn = nn.MSELoss()
        return loss_fn(y_pred, y_true)

    def configure_optimizer(self):
        return torch.optim.SGD(self.parameters(), lr=self.lr)


def train_model(model, train_loader, num_epochs=10):
    optimizer = model.configure_optimizer()
    for epoch in range(num_epochs):
        total_loss = 0
        num_batches = 0
        for batch_X, batch_y in train_loader:
            y_pred = model(batch_X)
            loss = model.compute_loss(y_pred, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")


torch.manual_seed(42)
X, y = generate_house_data(1000)
dataset = TensorDataset(X, y)
train_loader = DataLoader(dataset, batch_size=64, shuffle=True)

model = HousePriceRegression(input_features=4, learning_rate=0.01)
train_model(model, train_loader, num_epochs=5)
print("Part A training loop executed without raising exceptions.")


# ---- Part B: compare_parameters method ----
print("\n" + "=" * 60)
print("PART B: PARAMETER COMPARISON (using NaN model, shows structure)")
print("=" * 60)

def compare_parameters(self, true_weights, true_bias):
    learned_weights = self.net.weight.data.numpy().flatten()
    learned_bias = self.net.bias.data.numpy()[0]
    true_weights = np.array(true_weights)
    weight_errors = np.abs((learned_weights - true_weights) / true_weights) * 100
    bias_error = abs((learned_bias - true_bias) / true_bias) * 100

    print("\n" + "="*60)
    print("PARAMETER COMPARISON")
    print("="*60)
    print(f"{'Parameter':<15} {'True Value':<12} {'Learned Value':<15} {'Error %':<10}")
    print("-"*60)

    feature_names = ['Size (sqft)', 'Bedrooms', 'Bathrooms', 'Age (years)']
    for i, name in enumerate(feature_names):
        print(f"{name:<15} {true_weights[i]:<12.2f} {learned_weights[i]:<15.2f} {weight_errors[i]:<10.2f}%")
    print(f"{'Bias':<15} {true_bias:<12.2f} {learned_bias:<15.2f} {bias_error:<10.2f}%")
    print("="*60)

    results = {
        'weight_errors': weight_errors,
        'bias_error': bias_error,
        'learned_weights': learned_weights,
        'learned_bias': learned_bias,
        'mean_weight_error': np.mean(weight_errors),
        'max_weight_error': np.max(weight_errors)
    }
    return results


HousePriceRegression.compare_parameters = compare_parameters

true_weights_arr = np.array([150, 5000, 3000, -1000])
true_bias_val = 50000
results = model.compare_parameters(true_weights_arr, true_bias_val)
print(f"\nAverage parameter error: {results['mean_weight_error']:.2f}%")
print("Part B method executed without raising exceptions.")


# ---- Part C: Improved training with feature scaling ----
print("\n" + "=" * 60)
print("PART C: IMPROVED TRAINING WITH FEATURE SCALING")
print("=" * 60)

def train_model_improved(model, X, y, num_epochs=20, batch_size=64):
    scaler = StandardScaler()
    X_scaled = torch.FloatTensor(scaler.fit_transform(X.numpy()))
    dataset = TensorDataset(X_scaled, y)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    print("Training with feature scaling...")
    converged = False
    for epoch in range(num_epochs):
        total_loss = 0
        num_batches = 0
        for batch_X, batch_y in train_loader:
            y_pred = model(batch_X)
            loss = model.compute_loss(y_pred, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")
        # Corrected threshold: y is unscaled (~350k range), noise MSE ~1e8
        if avg_loss < 1.5e8:
            print(f"Converged early at epoch {epoch+1}")
            converged = True
            break

    return scaler, converged

torch.manual_seed(0)
X, y = generate_house_data(1000)
model_improved = HousePriceRegression(input_features=4, learning_rate=0.1)
scaler, converged = train_model_improved(model_improved, X, y)
print(f"Early convergence triggered: {converged}")
print("Part C completed without errors.")


# ---- Summary of claim checks ----
print("\n" + "=" * 60)
print("CLAIM VERIFICATION SUMMARY")
print("=" * 60)

checks = [
    ("Size mean ~2015.31",  abs(size_mean - 2015.31) < 2.0),
    ("Size std  ~481.96",   abs(size_std  - 481.96)  < 5.0),
    ("Bedrooms mean ~3.03", abs(bed_mean  - 3.03)    < 0.15),
    ("Bedrooms std  ~1.42", abs(bed_std   - 1.42)    < 0.15),
    ("Bathrooms mean ~2.03",abs(bath_mean - 2.03)    < 0.15),
    ("Bathrooms std  ~0.81",abs(bath_std  - 0.81)    < 0.10),
    ("Age mean ~24.08",     abs(age_mean  - 24.08)   < 1.0),
    ("Age std  ~14.07",     abs(age_std   - 14.07)   < 1.5),
    ("Part C converges early (loss < 1.5e8 within 20 epochs)", converged),
]

all_pass = True
for label, passed in checks:
    status = "PASS" if passed else "FAIL"
    print(f"  {status}  {label}")
    if not passed:
        all_pass = False

print("\nAll claims passed." if all_pass else "\nSome claims FAILED.")
