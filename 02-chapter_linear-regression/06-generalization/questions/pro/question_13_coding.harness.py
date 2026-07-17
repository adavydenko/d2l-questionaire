# HARNESS for: question_13_coding.md (same folder)
# QUESTION-SHA256: 7e9880f65343915f5963749cc4234dec77ed5734353c3dcdf8048c2c8bc2f492
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 06-generalization/pro/question_13_coding.md
Tests: overfitting model runs with positive generalization gap, early stopping terminates early,
       L2 reg runs 2000 epochs, reduced complexity runs 2000 epochs with internal PolynomialFeatures.
Fix applied: n_samples changed from 200 to 30 so degree=15 polynomial (15 features) exceeds
             n_train=21 training samples, producing genuine overfitting.
"""
import matplotlib
matplotlib.use('Agg')  # No display needed

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split

# ---- Seeds ----
torch.manual_seed(42)
np.random.seed(42)

# ---- Data generation (from question, with n_samples=30 fix) ----
def generate_data(n_samples=200, noise=0.3):
    X = np.linspace(-2, 2, n_samples).reshape(-1, 1)
    y = 1.5 * X.ravel() - 0.5 * X.ravel()**2 + 0.3 * X.ravel()**3 + np.random.normal(0, noise, n_samples)
    return X, y

X, y = generate_data(n_samples=30, noise=0.3)  # Fixed: was 200, now 30
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create polynomial features (degree 15 - too high!)
poly_features = PolynomialFeatures(degree=15, include_bias=False)
X_train_poly = poly_features.fit_transform(X_train)
X_test_poly = poly_features.transform(X_test)

# Convert to PyTorch tensors
X_train_tensor = torch.FloatTensor(X_train_poly)
X_test_tensor = torch.FloatTensor(X_test_poly)
y_train_tensor = torch.FloatTensor(y_train)
y_test_tensor = torch.FloatTensor(y_test)

print(f"CLAIM: X_train shape={X_train.shape}, X_train_poly shape={X_train_poly.shape}")
print(f"  n_train={len(y_train)}, n_test={len(y_test)}, n_features={X_train_poly.shape[1]}")
assert X_train_poly.shape[1] == 15, f"Expected 15 features, got {X_train_poly.shape[1]}"
assert len(y_train) == 21, f"Expected 21 training samples, got {len(y_train)}"

# ---- Model class ----
class PolynomialModel(nn.Module):
    def __init__(self, input_dim):
        super(PolynomialModel, self).__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)

# ================================================================
# CLAIM 1: Base overfitting model runs, shows positive generalization gap
# ================================================================
print("\n=== CLAIM 1: Base overfitting model (2000 epochs) ===")
torch.manual_seed(42)
model = PolynomialModel(X_train_tensor.shape[1])
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

train_losses = []
for epoch in range(2000):
    optimizer.zero_grad()
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor.unsqueeze(1))
    loss.backward()
    optimizer.step()
    train_losses.append(loss.item())

print(f"Final training loss: {train_losses[-1]:.6f}")

with torch.no_grad():
    test_outputs = model(X_test_tensor)
    test_loss = criterion(test_outputs, y_test_tensor.unsqueeze(1))
    print(f"Test loss: {test_loss.item():.6f}")
    gen_gap = test_loss.item() - train_losses[-1]
    print(f"Generalization gap: {gen_gap:.6f}")

print(f"RESULT: Base model ran successfully, gen_gap={gen_gap:.6f}")
assert gen_gap > 0, f"Expected positive generalization gap (overfitting), got {gen_gap}"
print("PASS: Generalization gap is positive (overfitting confirmed)")

# ================================================================
# CLAIM 2: train_with_early_stopping terminates early (prints "Early stopping at epoch X")
# ================================================================
print("\n=== CLAIM 2: Early stopping solution ===")

def train_with_early_stopping(X_train, y_train, patience=50):
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

    X_tr_tensor = torch.FloatTensor(X_tr)
    X_val_tensor = torch.FloatTensor(X_val)
    y_tr_tensor = torch.FloatTensor(y_tr)
    y_val_tensor = torch.FloatTensor(y_val)

    model = PolynomialModel(X_tr_tensor.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    stopped_early = False
    stopped_at_epoch = None

    for epoch in range(2000):
        # Training
        model.train()
        optimizer.zero_grad()
        outputs = model(X_tr_tensor)
        train_loss = criterion(outputs, y_tr_tensor.unsqueeze(1))
        train_loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor.unsqueeze(1))

        train_losses.append(train_loss.item())
        val_losses.append(val_loss.item())

        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            model.load_state_dict(best_model_state)
            stopped_early = True
            stopped_at_epoch = epoch
            break

    return model, train_losses, val_losses, stopped_early, stopped_at_epoch

torch.manual_seed(42)
np.random.seed(42)
model_es, tr_losses_es, val_losses_es, stopped, epoch_stopped = train_with_early_stopping(
    X_train_poly, y_train, patience=50
)
print(f"RESULT: stopped_early={stopped}, epoch={epoch_stopped}, "
      f"total epochs run={len(tr_losses_es)}")
assert stopped, "FAIL: Early stopping did NOT trigger (model ran all 2000 epochs)"
assert len(tr_losses_es) == len(val_losses_es), "train and val loss lists must be same length"
print(f"PASS: Early stopping triggered at epoch {epoch_stopped} (< 2000)")

# ================================================================
# CLAIM 3: train_with_regularization runs for 2000 epochs, returns (model, train_losses)
# ================================================================
print("\n=== CLAIM 3: L2 Regularization solution ===")

def train_with_regularization(X_train, y_train, weight_decay=0.01):
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)

    model = PolynomialModel(X_train_tensor.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=weight_decay)

    train_losses = []
    for epoch in range(2000):
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor.unsqueeze(1))
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

    return model, train_losses

torch.manual_seed(42)
model_l2, tr_losses_l2 = train_with_regularization(X_train_poly, y_train, weight_decay=0.01)
print(f"RESULT: L2 reg trained for {len(tr_losses_l2)} epochs")
print(f"  Final train loss: {tr_losses_l2[-1]:.6f}")
assert len(tr_losses_l2) == 2000, f"Expected 2000 epochs, got {len(tr_losses_l2)}"
print(f"PASS: L2 regularization ran 2000 epochs, final loss={tr_losses_l2[-1]:.6f}")

# ================================================================
# CLAIM 4: train_with_reduced_complexity applies PolynomialFeatures internally,
#          trains 2000 epochs, returns (model, train_losses, poly_features)
# ================================================================
print("\n=== CLAIM 4: Reduced complexity solution ===")

def train_with_reduced_complexity(X_train, y_train, degree=5):
    poly_features = PolynomialFeatures(degree=degree, include_bias=False)
    X_train_poly = poly_features.fit_transform(X_train)
    X_train_tensor = torch.FloatTensor(X_train_poly)
    y_train_tensor = torch.FloatTensor(y_train)

    model = PolynomialModel(X_train_tensor.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    train_losses = []
    for epoch in range(2000):
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor.unsqueeze(1))
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

    return model, train_losses, poly_features

torch.manual_seed(42)
# X_train (original 1D features) is passed, not X_train_poly
model_rc, tr_losses_rc, pf_rc = train_with_reduced_complexity(X_train, y_train, degree=5)
print(f"RESULT: Reduced complexity (degree=5) trained for {len(tr_losses_rc)} epochs")
print(f"  Poly feature shape used: {pf_rc.n_output_features_} features")
print(f"  Final train loss: {tr_losses_rc[-1]:.6f}")
assert len(tr_losses_rc) == 2000, f"Expected 2000 epochs, got {len(tr_losses_rc)}"
assert pf_rc.degree == 5, f"Expected degree=5, got {pf_rc.degree}"
print(f"PASS: Reduced complexity ran 2000 epochs with degree=5 ({pf_rc.n_output_features_} features), "
      f"final loss={tr_losses_rc[-1]:.6f}")

# ================================================================
# CLAIM 5: Return type consistency check (as described in comments)
# ================================================================
print("\n=== CLAIM 5: Return signatures match docstrings ===")
assert isinstance(model_es, PolynomialModel), "model_es should be PolynomialModel"
assert isinstance(tr_losses_es, list), "train_losses_es should be list"
assert isinstance(val_losses_es, list), "val_losses_es should be list"
print("PASS: early stopping returns (model, train_losses, val_losses)")

assert isinstance(model_l2, PolynomialModel), "model_l2 should be PolynomialModel"
assert isinstance(tr_losses_l2, list), "train_losses_l2 should be list"
print("PASS: L2 reg returns (model, train_losses)")

assert isinstance(model_rc, PolynomialModel), "model_rc should be PolynomialModel"
assert isinstance(tr_losses_rc, list), "train_losses_rc should be list"
assert isinstance(pf_rc, PolynomialFeatures), "poly_features should be PolynomialFeatures"
print("PASS: reduced complexity returns (model, train_losses, poly_features)")

# ================================================================
# Summary
# ================================================================
print("\n=== ALL CLAIMS VERIFIED ===")
print(f"  1. Base model: overfitting confirmed (gen_gap={gen_gap:.4f} > 0)")
print(f"  2. Early stopping: triggered at epoch {epoch_stopped} (< 2000)")
print(f"  3. L2 reg: ran full 2000 epochs, final loss={tr_losses_l2[-1]:.4f}")
print(f"  4. Reduced complexity: ran 2000 epochs with degree=5, final loss={tr_losses_rc[-1]:.4f}")
print(f"  5. Return signatures: all match documented interface")
