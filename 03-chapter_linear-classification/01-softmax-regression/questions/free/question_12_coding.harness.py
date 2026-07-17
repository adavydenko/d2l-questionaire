# HARNESS for: question_12_coding.md (same folder)
# QUESTION-SHA256: b07918a48d05ffcbd4c7a7edcabd9510bf56cf29eee1b355e68647242e8afef5
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 03-chapter_linear-classification/01-softmax-regression/questions/free/question_12_coding.md
Verifying: bug fixes correctness, training convergence, early stopping, evaluate_model, predict_proba
"""
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# ---- CLAIM 1: Fixed model returns raw logits (not softmax output) ----
class SoftmaxRegression(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(SoftmaxRegression, self).__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        # FIXED BUG 1: Removed softmax from model - not needed for training with CrossEntropyLoss

    def forward(self, x):
        logits = self.linear(x)
        return logits  # FIXED BUG 2: Return raw logits for training

    def predict_proba(self, x):
        """Return probabilities for inference"""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=1)

# ---- CLAIM 2: forward returns raw logits (unbounded values, not summing to 1) ----
print("=== CLAIM 1 & 2: Model returns raw logits ===")
test_model = SoftmaxRegression(20, 5)
dummy_input = torch.randn(3, 20)
with torch.no_grad():
    logits_out = test_model(dummy_input)
print(f"Forward output shape: {logits_out.shape}")
logits_sum = logits_out[0].sum().item()
print(f"Logits row 0 sum (should NOT be ~1.0): {logits_sum:.4f}")
assert abs(logits_sum - 1.0) > 0.01, "FAIL: Forward output sums to ~1 (softmax applied - bug not fixed!)"
print("PASS: Forward output does NOT sum to 1 (raw logits confirmed)")

# ---- CLAIM 3: predict_proba returns probabilities summing to 1 ----
print("\n=== CLAIM 3: predict_proba returns valid probabilities ===")
probs_out = test_model.predict_proba(dummy_input)
print(f"predict_proba output shape: {probs_out.shape}")
for i in range(3):
    s = probs_out[i].sum().item()
    print(f"  Row {i} probability sum: {s:.6f}")
    assert abs(s - 1.0) < 1e-5, f"FAIL: predict_proba row {i} does not sum to 1 (got {s})"
print("PASS: predict_proba outputs sum to 1")

# ---- Generate sample data (matching answer key) ----
X, y = make_classification(n_samples=1000, n_features=20, n_classes=5,
                            n_informative=15, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)

# ---- CLAIM 4: CrossEntropyLoss works correctly with raw logits (no errors) ----
print("\n=== CLAIM 4: CrossEntropyLoss works with raw logits ===")
torch.manual_seed(42)
model = SoftmaxRegression(20, 5)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)  # FIXED BUG 3

try:
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    print(f"Initial loss: {loss.item():.4f}")
    print(f"Expected initial loss near log(5) = {torch.log(torch.tensor(5.0)).item():.4f} (random init)")
    print("PASS: CrossEntropyLoss works with raw logits")
except Exception as e:
    print(f"FAIL: {e}")
    raise

# ---- CLAIM 5: evaluate_model function works ----
print("\n=== CLAIM 5: evaluate_model function ===")
def evaluate_model(model, X, y):
    """Evaluate model performance"""
    model.eval()
    with torch.no_grad():
        outputs = model(X)
        loss = criterion(outputs, y)
        _, predicted = torch.max(outputs.data, 1)
        accuracy = (predicted == y).float().mean()
    return loss.item(), accuracy.item()

train_loss_init, train_acc_init = evaluate_model(model, X_train, y_train)
print(f"Initial train loss: {train_loss_init:.4f}, accuracy: {train_acc_init:.4f}")
assert 0.0 <= train_acc_init <= 1.0, "FAIL: accuracy out of [0,1] range"
assert train_loss_init > 0, "FAIL: loss should be positive"
print("PASS: evaluate_model returns valid loss and accuracy")

# ---- CLAIM 6: early_stopping_check function works ----
print("\n=== CLAIM 6: early_stopping_check function ===")
def early_stopping_check(val_losses, patience=10, min_delta=1e-4):
    """Check if training should stop early"""
    if len(val_losses) < patience:
        return False
    recent_losses = val_losses[-patience:]
    return all(recent_losses[i] <= recent_losses[i+1] + min_delta
               for i in range(len(recent_losses)-1))

# Test: not enough history -> False
assert early_stopping_check([1.0, 0.9, 0.8], patience=10) == False, "FAIL: should return False with < patience losses"
# Test: strictly increasing -> True (should stop)
increasing = [1.0 + 0.1*i for i in range(15)]
assert early_stopping_check(increasing, patience=10) == True, "FAIL: increasing losses should trigger stopping"
# Test: strictly decreasing -> False (still improving)
decreasing = [1.5 - 0.1*i for i in range(15)]
assert early_stopping_check(decreasing, patience=10) == False, "FAIL: decreasing losses should not trigger stopping"
print("PASS: early_stopping_check works correctly")

# ---- CLAIM 7: Training loop with zero_grad (BUG 4 fix) converges ----
print("\n=== CLAIM 7: Training converges with fixed optimizer.zero_grad() ===")
torch.manual_seed(42)
model = SoftmaxRegression(20, 5)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

num_epochs = 100  # Reduced from 200 for speed; still shows convergence
patience = 15
best_val_loss = float('inf')
best_model_state = None
stopped_at_epoch = num_epochs

for epoch in range(num_epochs):
    model.train()

    outputs = model(X_train)
    loss = criterion(outputs, y_train)

    optimizer.zero_grad()  # FIXED BUG 4
    loss.backward()
    optimizer.step()

    train_loss, train_acc = evaluate_model(model, X_train, y_train)
    train_losses.append(train_loss)
    train_accuracies.append(train_acc)

    val_loss, val_acc = evaluate_model(model, X_test, y_test)
    val_losses.append(val_loss)
    val_accuracies.append(val_acc)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

    if early_stopping_check(val_losses, patience):
        print(f"\nEarly stopping at epoch {epoch + 1}")
        model.load_state_dict(best_model_state)
        stopped_at_epoch = epoch + 1
        break

print(f"\nTraining completed at epoch {stopped_at_epoch}")

final_train_loss, final_train_acc = evaluate_model(model, X_train, y_train)
final_val_loss, final_val_acc = evaluate_model(model, X_test, y_test)

print(f"\nFinal Results:")
print(f"Training - Loss: {final_train_loss:.4f}, Accuracy: {final_train_acc:.4f}")
print(f"Validation - Loss: {final_val_loss:.4f}, Accuracy: {final_val_acc:.4f}")

# Verify convergence: final loss should be lower than initial
print(f"\nInitial train loss: {train_losses[0]:.4f}, Final train loss: {final_train_loss:.4f}")
assert final_train_loss < train_losses[0], "FAIL: Training did not converge (final loss >= initial loss)"
assert final_train_acc > 0.3, f"FAIL: Training accuracy too low ({final_train_acc:.4f})"
print("PASS: Model converged - loss decreased and accuracy above random chance")

# ---- CLAIM 8: predict_proba and sample predictions work ----
print("\n=== CLAIM 8: Sample predictions work ===")
print("\nSample Predictions:")
with torch.no_grad():
    sample_probs = model.predict_proba(X_test[:5])
    sample_preds = torch.argmax(sample_probs, dim=1)

    for i in range(5):
        prob_sum = sample_probs[i].sum().item()
        print(f"Sample {i+1}: Predicted class = {sample_preds[i].item()}, True class = {y_test[i].item()}")
        print(f"           Probabilities = {sample_probs[i].numpy()}")
        print(f"           Prob sum: {prob_sum:.6f}")
        assert abs(prob_sum - 1.0) < 1e-5, f"FAIL: sample {i+1} probs don't sum to 1"

print("PASS: Sample predictions work, probabilities valid")

# ---- CLAIM 9: matplotlib plotting works (no show()) ----
print("\n=== CLAIM 9: Matplotlib plotting works ===")
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Training Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label='Training Accuracy')
plt.plot(val_accuracies, label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()

plt.tight_layout()
plt.savefig('/tmp/softmax_regression_training.png')
plt.close()
print("PASS: Matplotlib plotting works, saved to /tmp/softmax_regression_training.png")

# ---- SUMMARY ----
print("\n" + "="*60)
print("ALL CLAIMS VERIFIED SUCCESSFULLY")
print("="*60)
print(f"Claims checked: 9")
print(f"  1. Model returns raw logits (not softmax applied)")
print(f"  2. Forward output does not sum to 1")
print(f"  3. predict_proba outputs sum to 1")
print(f"  4. CrossEntropyLoss works with raw logits")
print(f"  5. evaluate_model returns valid loss and accuracy")
print(f"  6. early_stopping_check logic is correct")
print(f"  7. Training converges with zero_grad fix")
print(f"  8. Sample predictions work with valid probabilities")
print(f"  9. Matplotlib plotting works")
