# HARNESS for: question_10_coding_exercise.md (same folder)
# QUESTION-SHA256: 7593557a2c9f3ababa8e84f80b99baf8b5cb832ab288970f015035a76b583343
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 05-chapter_builders-guide/06-read-write/questions/free/question_10_coding_exercise.md
Tests the following claims:
1. Bug 4: SimpleNN(10, 20) raises TypeError missing 'output_size'
2. Fixed code: save/load cycle preserves outputs (torch.allclose returns True)
3. save_checkpoint / load_checkpoint work correctly
4. ModelManager class: save, load, best-model, cleanup old models
"""

import time
import torch
import torch.nn as nn
import torch.optim as optim
import os
import shutil

torch.manual_seed(42)

# ── Model definition ──────────────────────────────────────────────────────────
class SimpleNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ── CLAIM 1: Bug 4 — SimpleNN(10, 20) raises TypeError ───────────────────────
print("=" * 60)
print("CLAIM 1: SimpleNN(10, 20) raises TypeError")
try:
    bad_model = SimpleNN(10, 20)
    print("FAIL: no exception raised")
except TypeError as e:
    print(f"PASS: TypeError raised: {e}")


# ── Answer-key implementations ────────────────────────────────────────────────

def save_model_safely(model, filepath, *model_args):
    """Save model with verification and error handling"""
    try:
        torch.save({'state_dict': model.state_dict(), 'model_args': model_args}, filepath)
        temp_model = type(model)(*model_args)
        temp_model.load_state_dict(torch.load(filepath, weights_only=False)['state_dict'])
        print(f"Model saved and verified successfully at {filepath}")
    except Exception as e:
        print(f"Error saving model: {e}")
        if os.path.exists(filepath):
            os.remove(filepath)
        raise


def load_model_safely(model_class, filepath, *args):
    """Load model with comprehensive error handling"""
    try:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        model = model_class(*args)
        checkpoint = torch.load(filepath, map_location='cpu', weights_only=False)
        state_dict = (
            checkpoint['state_dict']
            if isinstance(checkpoint, dict) and 'state_dict' in checkpoint
            else checkpoint
        )
        model.load_state_dict(state_dict)
        model.eval()
        print(f"Model loaded successfully from {filepath}")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        raise


def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """Save complete training checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'model_architecture': {
            'class_name': model.__class__.__name__,
            'input_size': model.fc1.in_features,
            'hidden_size': model.fc1.out_features,
            'output_size': model.fc2.out_features
        }
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: epoch {epoch}, loss {loss:.4f}")


def load_checkpoint(filepath):
    """Load complete training checkpoint"""
    checkpoint = torch.load(filepath, map_location='cpu', weights_only=False)
    arch = checkpoint['model_architecture']
    model = SimpleNN(arch['input_size'], arch['hidden_size'], arch['output_size'])
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return model, optimizer, checkpoint['epoch'], checkpoint['loss']


# ── CLAIM 2: save/load cycle → torch.allclose(output1, output2) == True ──────
print("\n" + "=" * 60)
print("CLAIM 2: save/load cycle preserves outputs")

torch.manual_seed(42)
model = SimpleNN(10, 20, 5)
test_input = torch.randn(5, 10)

safe_path = '/tmp/safe_model.pth'
output1 = model(test_input)
save_model_safely(model, safe_path, 10, 20, 5)
new_model = load_model_safely(SimpleNN, safe_path, 10, 20, 5)
output2 = new_model(test_input)

result = torch.allclose(output1, output2)
print(f"Outputs match: {result}")
print(f"CLAIM 2: {'PASS' if result else 'FAIL'} — torch.allclose(output1, output2) = {result}")


# ── CLAIM 3: save_checkpoint / load_checkpoint round-trip ────────────────────
print("\n" + "=" * 60)
print("CLAIM 3: checkpoint save/load round-trip")

torch.manual_seed(42)
model = SimpleNN(10, 20, 5)
optimizer = optim.SGD(model.parameters(), lr=0.01)
fake_loss = 0.1234
epoch = 3

ckpt_path = '/tmp/test_checkpoint.pth'
save_checkpoint(model, optimizer, epoch, fake_loss, ckpt_path)
loaded_model, loaded_optimizer, loaded_epoch, loaded_loss = load_checkpoint(ckpt_path)

epoch_ok = loaded_epoch == epoch
loss_ok = abs(loaded_loss - fake_loss) < 1e-6
arch_ok = (
    loaded_model.fc1.in_features == 10 and
    loaded_model.fc1.out_features == 20 and
    loaded_model.fc2.out_features == 5
)
output_ck1 = model(test_input)
loaded_model.eval()
output_ck2 = loaded_model(test_input)
weights_match = torch.allclose(output_ck1, output_ck2)

print(f"Epoch restored: {epoch_ok} (got {loaded_epoch})")
print(f"Loss restored: {loss_ok} (got {loaded_loss})")
print(f"Architecture restored: {arch_ok}")
print(f"Weights match: {weights_match}")
print(f"CLAIM 3: {'PASS' if all([epoch_ok, loss_ok, arch_ok, weights_match]) else 'FAIL'}")


# ── CLAIM 4: ModelManager class ───────────────────────────────────────────────
print("\n" + "=" * 60)
print("CLAIM 4: ModelManager save/load/best-model/cleanup")

class ModelManager:
    def __init__(self, base_dir='models', max_models=5):
        self.base_dir = base_dir
        self.max_models = max_models
        self.model_registry = {}
        os.makedirs(base_dir, exist_ok=True)

    def save_model_version(self, model, version_name, metrics=None):
        filepath = os.path.join(self.base_dir, f'{version_name}.pth')
        torch.save({
            'state_dict': model.state_dict(),
            'architecture': {
                'input_size': model.fc1.in_features,
                'hidden_size': model.fc1.out_features,
                'output_size': model.fc2.out_features
            },
            'metrics': metrics or {},
            'timestamp': time.time()
        }, filepath)
        self.model_registry[version_name] = {
            'filepath': filepath,
            'metrics': metrics or {},
            'timestamp': time.time()
        }
        self._cleanup_old_models()
        print(f"Model version '{version_name}' saved with metrics: {metrics}")

    def load_model_version(self, version_name):
        if version_name not in self.model_registry:
            raise ValueError(f"Model version '{version_name}' not found")
        filepath = self.model_registry[version_name]['filepath']
        checkpoint = torch.load(filepath, weights_only=False)
        arch = checkpoint['architecture']
        model = SimpleNN(arch['input_size'], arch['hidden_size'], arch['output_size'])
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        return model

    def get_best_model(self, metric_name='accuracy'):
        if not self.model_registry:
            raise ValueError("No models in registry")
        best_version = max(
            self.model_registry.keys(),
            key=lambda v: self.model_registry[v]['metrics'].get(metric_name, 0)
        )
        return self.load_model_version(best_version)

    def _cleanup_old_models(self):
        if len(self.model_registry) <= self.max_models:
            return
        sorted_models = sorted(
            self.model_registry.items(),
            key=lambda x: x[1]['metrics'].get('accuracy', 0),
            reverse=True
        )
        for version_name, info in sorted_models[self.max_models:]:
            os.remove(info['filepath'])
            del self.model_registry[version_name]
            print(f"Removed old model version: {version_name}")


mgr_dir = '/tmp/test_model_manager'
if os.path.exists(mgr_dir):
    shutil.rmtree(mgr_dir)

manager = ModelManager(base_dir=mgr_dir, max_models=3)

torch.manual_seed(42)
m1 = SimpleNN(10, 20, 5)
torch.manual_seed(1)
m2 = SimpleNN(10, 20, 5)
torch.manual_seed(2)
m3 = SimpleNN(10, 20, 5)
torch.manual_seed(3)
m4 = SimpleNN(10, 20, 5)

manager.save_model_version(m1, 'v1', {'accuracy': 0.70, 'loss': 0.5})
manager.save_model_version(m2, 'v2', {'accuracy': 0.85, 'loss': 0.3})
manager.save_model_version(m3, 'v3', {'accuracy': 0.80, 'loss': 0.35})
# This 4th save should trigger cleanup of worst (v1)
manager.save_model_version(m4, 'v4', {'accuracy': 0.75, 'loss': 0.4})

registry_after = set(manager.model_registry.keys())
print(f"Registry after 4 saves (max=3): {sorted(registry_after)}")
cleanup_ok = 'v1' not in registry_after and len(registry_after) == 3
print(f"Cleanup removed worst model (v1): {cleanup_ok}")

best = manager.get_best_model('accuracy')
best_output = best(test_input)
best_ok = best_output.shape == (5, 5)
print(f"Best model output shape: {best_output.shape} (expected (5, 5)): {'PASS' if best_ok else 'FAIL'}")

# Verify load round-trip for a remaining version
loaded_v2 = manager.load_model_version('v2')
v2_out = loaded_v2(test_input)
v2_ref = m2(test_input)
rollback_ok = torch.allclose(v2_out, v2_ref)
print(f"Rollback (load v2 matches original m2): {rollback_ok}")

print(f"CLAIM 4: {'PASS' if all([cleanup_ok, best_ok, rollback_ok]) else 'FAIL'}")

# Cleanup
if os.path.exists(mgr_dir):
    shutil.rmtree(mgr_dir)
if os.path.exists(safe_path):
    os.remove(safe_path)
if os.path.exists(ckpt_path):
    os.remove(ckpt_path)

print("\n" + "=" * 60)
print("All checks complete.")
