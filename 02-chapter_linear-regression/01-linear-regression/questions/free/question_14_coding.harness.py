# HARNESS for: question_14_coding.md (same folder)
# QUESTION-SHA256: 1beb350dd9b8f7119ea9ab90a8fb6bacb2ff837a6b32184c963958f7c44db410
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# ============================================================
# Answer-key implementation
# ============================================================

class LinearRegressionModel:
    def __init__(self, n_features, learning_rate=0.01):
        self.w = torch.zeros(n_features, requires_grad=True, dtype=torch.float32)
        self.b = torch.zeros(1, requires_grad=True, dtype=torch.float32)
        self.learning_rate = learning_rate
        with torch.no_grad():
            self.w.uniform_(-0.1, 0.1)
            self.b.uniform_(-0.1, 0.1)

    def forward(self, X):
        return X @ self.w + self.b

    def compute_loss(self, y_pred, y_true):
        return torch.mean((y_pred - y_true) ** 2)

    def train_step(self, X, y):
        y_pred = self.forward(X)
        loss = self.compute_loss(y_pred, y)
        loss.backward()
        with torch.no_grad():
            self.w -= self.learning_rate * self.w.grad
            self.b -= self.learning_rate * self.b.grad
            self.w.grad.zero_()
            self.b.grad.zero_()
        return loss.item()

    def train(self, dataloader, epochs=100):
        losses = []
        for epoch in range(epochs):
            epoch_loss = 0
            num_batches = 0
            for batch_X, batch_y in dataloader:
                batch_loss = self.train_step(batch_X, batch_y)
                epoch_loss += batch_loss
                num_batches += 1
            avg_epoch_loss = epoch_loss / num_batches
            losses.append(avg_epoch_loss)
            if (epoch + 1) % 20 == 0:
                print(f'Epoch [{epoch+1}/200], Loss: {avg_epoch_loss:.6f}')
        return losses

    def predict(self, X):
        with torch.no_grad():
            return self.forward(X)

    def get_parameters(self):
        with torch.no_grad():
            return self.w.clone(), self.b.clone()


# ============================================================
# Test / verification
# ============================================================

# Set generator seed for DataLoader shuffle reproducibility
g = torch.Generator()
g.manual_seed(0)

torch.manual_seed(42)
np.random.seed(42)

n_samples, n_features = 1000, 3
X = torch.randn(n_samples, n_features)
true_w = torch.tensor([1.5, -2.0, 0.5])
true_b = 0.3
y = X @ true_w + true_b + 0.1 * torch.randn(n_samples)

print(f"True weights: {true_w}")
print(f"True bias: {true_b}")

dataset = TensorDataset(X, y)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True, generator=g)

model = LinearRegressionModel(n_features=n_features, learning_rate=0.01)

print("\nTraining model...")
losses = model.train(dataloader, epochs=200)

final_w, final_b = model.get_parameters()

print(f"\nLearned weights: {final_w}")
print(f"Learned bias: {final_b}")
print(f"Final loss: {losses[-1]:.6f}")

w_error = torch.norm(final_w - true_w).item()
b_error = abs(final_b.item() - true_b)
print(f"\nWeight error (L2 norm): {w_error:.6f}")
print(f"Bias error: {b_error:.6f}")

# Use a fixed seed for the 5 test samples so we can check values
torch.manual_seed(123)
test_X = torch.randn(5, n_features)
test_predictions = model.predict(test_X)
true_test_y = test_X @ true_w + true_b
print(f"\nPrediction test on 5 samples:")
for i in range(5):
    print(f"Sample {i+1}: Predicted={test_predictions[i].item():.3f}, True={true_test_y[i].item():.3f}")

final_predictions = model.predict(X)
final_mse = torch.mean((final_predictions - y) ** 2).item()
print(f"\nFinal MSE on training data: {final_mse:.6f}")

# ============================================================
# Claim verification summary
# ============================================================
print("\n" + "="*60)
print("CLAIM VERIFICATION SUMMARY")
print("="*60)

# Claim 1: True weights
print(f"[CLAIM 1] True weights == [1.5, -2.0, 0.5]: {list(true_w.numpy()) == [1.5, -2.0, 0.5]}")

# Claim 2: True bias
print(f"[CLAIM 2] True bias == 0.3: {true_b == 0.3}")

# Claim 3: Learned weights close to true (within 0.01)
w_close = torch.allclose(final_w, true_w, atol=0.01)
print(f"[CLAIM 3] Learned weights close to true (atol=0.01): {w_close}  (got {final_w.tolist()})")

# Claim 4: Learned bias close to true (within 0.01)
b_close = abs(final_b.item() - true_b) < 0.01
print(f"[CLAIM 4] Learned bias close to true (atol=0.01): {b_close}  (got {final_b.item():.6f})")

# Claim 5: Final loss < 0.02 (key claims ~0.009785)
loss_reasonable = losses[-1] < 0.02
print(f"[CLAIM 5] Final loss < 0.02: {loss_reasonable}  (got {losses[-1]:.6f})")

# Claim 6: Weight error (L2) < 0.01
print(f"[CLAIM 6] Weight L2 error < 0.01: {w_error < 0.01}  (got {w_error:.6f})")

# Claim 7: Bias error < 0.01
print(f"[CLAIM 7] Bias error < 0.01: {b_error < 0.01}  (got {b_error:.6f})")

# Claim 8: Final MSE on training data matches final loss approximately
mse_matches = abs(final_mse - losses[-1]) < 0.002
print(f"[CLAIM 8] Final MSE ~= Final epoch loss: {mse_matches}  (MSE={final_mse:.6f}, epoch_loss={losses[-1]:.6f})")

# Claim 9: Exact epoch losses from answer key (with shuffle=True no fixed seed, these are approximate)
key_epoch_losses = {
    20: 0.045231,
    40: 0.012456,
    60: 0.010789,
    80: 0.010234,
    100: 0.009987,
    120: 0.009876,
    140: 0.009821,
    160: 0.009798,
    180: 0.009789,
    200: 0.009785,
}
print("\n[CLAIM 9] Epoch losses vs answer key (checking if in same ballpark):")
for ep, claimed in key_epoch_losses.items():
    actual = losses[ep - 1]
    match = abs(actual - claimed) < 0.005
    print(f"  Epoch {ep:3d}: claimed={claimed:.6f}, actual={actual:.6f}, close={match}")

# Claim 10: Specific learned weights tensor([ 1.4998, -1.9995,  0.4997])
key_w = torch.tensor([1.4998, -1.9995, 0.4997])
exact_w = torch.allclose(final_w, key_w, atol=0.001)
print(f"\n[CLAIM 10] Learned weights match key ~[1.4998,-1.9995,0.4997] (atol=0.001): {exact_w}  (got {[round(x,4) for x in final_w.tolist()]})")

# Claim 11: Learned bias ~0.2998
key_b = 0.2998
exact_b = abs(final_b.item() - key_b) < 0.001
print(f"[CLAIM 11] Learned bias matches key ~0.2998 (atol=0.001): {exact_b}  (got {final_b.item():.6f})")

# Claim 12: Exact final loss 0.009785
exact_loss = abs(losses[-1] - 0.009785) < 0.001
print(f"[CLAIM 12] Final loss ~0.009785 (atol=0.001): {exact_loss}  (got {losses[-1]:.6f})")

# Claim 13: weight error 0.000577
exact_w_err = abs(w_error - 0.000577) < 0.001
print(f"[CLAIM 13] Weight error ~0.000577 (atol=0.001): {exact_w_err}  (got {w_error:.6f})")

# Claim 14: bias error 0.000234
exact_b_err = abs(b_error - 0.000234) < 0.001
print(f"[CLAIM 14] Bias error ~0.000234 (atol=0.001): {exact_b_err}  (got {b_error:.6f})")
