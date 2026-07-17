# HARNESS for: question_14_coding.md (same folder)
# QUESTION-SHA256: 41dc56d9d3b6b9ebf528264f64dbb763e66b8718210f15cbabd3ef8606e5dfca
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for question_14_coding.md: Linear Regression Debug Exercise
Tests:
1. Corrected code runs without errors (no d2l dependency - reimplemented minimal d2l components)
2. get_w_b() returns (weight.data, bias.data) correctly
3. Output shape and error-in-estimating correctness
4. Example output from answer key: error in estimating w ~ [0.0094, -0.0030], b ~ [0.0137]
   (These are indicative only — unseeded, so exact values vary; we verify the training converges)
"""

import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)

# -----------------------------------------------------------------------
# Minimal d2l reimplementation (Module, SyntheticRegressionData, Trainer)
# based on d2l v1.0.3 source
# -----------------------------------------------------------------------

class HyperParameters:
    """Mixin to save hyperparameters."""
    def save_hyperparameters(self, ignore=[]):
        import inspect
        frame = inspect.currentframe().f_back
        _, _, _, local_vars = inspect.getargvalues(frame)
        self.hparams = {k: v for k, v in local_vars.items()
                        if k != 'self' and k not in ignore}
        for k, v in self.hparams.items():
            setattr(self, k, v)


class Module(nn.Module, HyperParameters):
    """Base class for all models."""
    def __init__(self):
        super().__init__()
        self.board = None

    def loss(self, y_hat, y):
        raise NotImplementedError

    def forward(self, X):
        raise NotImplementedError

    def configure_optimizers(self):
        raise NotImplementedError

    def training_step(self, batch):
        l = self.loss(self(*batch[:-1]), batch[-1])
        return l

    def validation_step(self, batch):
        l = self.loss(self(*batch[:-1]), batch[-1])
        return l


class DataModule(HyperParameters):
    """Base class for data."""
    def __init__(self, root='/tmp/data', num_workers=0):
        self.root = root
        self.num_workers = num_workers

    def get_dataloader(self, train):
        raise NotImplementedError

    def train_dataloader(self):
        return self.get_dataloader(train=True)

    def val_dataloader(self):
        return self.get_dataloader(train=False)


class SyntheticRegressionData(DataModule):
    """Synthetic regression dataset."""
    def __init__(self, w, b, noise=0.01, num_train=1000, num_val=1000, batch_size=32):
        super().__init__()
        self.save_hyperparameters()
        n = num_train + num_val
        self.X = torch.randn(n, len(w))
        noise_vec = torch.randn(n, 1) * noise
        self.y = (self.X @ w.reshape(-1, 1) + b + noise_vec)

    def get_dataloader(self, train):
        i = slice(0, self.num_train) if train else slice(self.num_train, None)
        return self.get_tensorloader((self.X, self.y), train, i)

    def get_tensorloader(self, tensors, train, indices=slice(0, None)):
        tensors = tuple(a[indices] for a in tensors)
        dataset = TensorDataset(*tensors)
        return DataLoader(dataset, self.batch_size, shuffle=train,
                          num_workers=self.num_workers)


class Trainer(HyperParameters):
    """Trains models using mini-batch SGD."""
    def __init__(self, max_epochs, num_gpus=0, gradient_clip_val=0):
        self.save_hyperparameters()
        self.num_gpus = 0  # force CPU
        self.gpus = []

    def prepare_data(self, data):
        self.train_dataloader = data.train_dataloader()
        self.val_dataloader = data.val_dataloader()
        self.num_train_batches = len(self.train_dataloader)
        self.num_val_batches = (len(self.val_dataloader)
                                if self.val_dataloader is not None else 0)

    def prepare_model(self, model):
        model.trainer = self
        self.model = model

    def fit(self, model, data):
        self.prepare_data(data)
        self.prepare_model(model)
        self.optim = model.configure_optimizers()
        self.epoch = 0
        self.train_batch_idx = 0
        self.val_batch_idx = 0
        for self.epoch in range(self.max_epochs):
            self.fit_epoch()

    def fit_epoch(self):
        self.model.train()
        for batch in self.train_dataloader:
            loss = self.model.training_step(batch)
            self.optim.zero_grad()
            with torch.no_grad():
                loss.backward()
                if self.gradient_clip_val > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_val)
                self.optim.step()
            self.train_batch_idx += 1

        if self.val_dataloader is None:
            return
        self.model.eval()
        for batch in self.val_dataloader:
            with torch.no_grad():
                self.model.validation_step(batch)
            self.val_batch_idx += 1


# Mock d2l module for injection
import types
d2l_mock = types.SimpleNamespace(
    Module=Module,
    SyntheticRegressionData=SyntheticRegressionData,
    Trainer=Trainer,
)

# Inject as 'd2l.torch' alias
import sys
sys.modules['d2l'] = types.SimpleNamespace(torch=d2l_mock, Module=Module,
                                            SyntheticRegressionData=SyntheticRegressionData,
                                            Trainer=Trainer)

# -----------------------------------------------------------------------
# CLAIM 1: Corrected code runs without errors
# -----------------------------------------------------------------------
print("=" * 60)
print("CLAIM 1: Corrected code runs without errors")
print("=" * 60)

torch.manual_seed(42)

class LinearRegression(Module):
    def __init__(self, lr):
        super().__init__()
        self.save_hyperparameters()  # Fix B: Save hyperparameters
        # Fix A: Use LazyLinear for flexible input size
        self.net = nn.LazyLinear(1)

    def forward(self, X):
        return self.net(X)

    def loss(self, y_hat, y):
        # Fix C: Use 'mean' reduction (default) instead of 'sum'
        fn = nn.MSELoss()  # Default reduction='mean'
        return fn(y_hat, y)

    def configure_optimizers(self):
        # Fix D & E: Use SGD with saved learning rate
        return torch.optim.SGD(self.parameters(), lr=self.lr)

    # Fix F: Add parameter evaluation method
    def get_w_b(self):
        return (self.net.weight.data, self.net.bias.data)


try:
    model = LinearRegression(lr=0.03)
    data = SyntheticRegressionData(w=torch.tensor([2.0, -3.4]), b=4.2)
    trainer = Trainer(max_epochs=3)
    trainer.fit(model, data)
    print("CLAIM 1 RESULT: Corrected code ran without errors - VERIFIED")
except Exception as e:
    import traceback
    print(f"CLAIM 1 RESULT: FAILED - raised {type(e).__name__}: {e}")
    traceback.print_exc()

print()

# -----------------------------------------------------------------------
# CLAIM 2: get_w_b() returns (weight.data, bias.data)
# -----------------------------------------------------------------------
print("=" * 60)
print("CLAIM 2: get_w_b() returns correct weight and bias data")
print("=" * 60)

try:
    w, b = model.get_w_b()
    print(f"w (net.weight.data): {w}")
    print(f"b (net.bias.data): {b}")
    assert torch.equal(w, model.net.weight.data), "w should equal net.weight.data"
    assert torch.equal(b, model.net.bias.data), "b should equal net.bias.data"
    print("CLAIM 2 RESULT: get_w_b() returns correct tensors - VERIFIED")
except Exception as e:
    print(f"CLAIM 2 RESULT: FAILED - {type(e).__name__}: {e}")

print()

# -----------------------------------------------------------------------
# CLAIM 3: Parameter evaluation code runs correctly
# -----------------------------------------------------------------------
print("=" * 60)
print("CLAIM 3: Parameter evaluation prints error in estimating w and b")
print("=" * 60)

try:
    w, b = model.get_w_b()
    error_w = data.w - w.reshape(data.w.shape)
    error_b = data.b - b
    print(f'error in estimating w: {error_w}')
    print(f'error in estimating b: {error_b}')
    print("CLAIM 3 RESULT: Parameter evaluation ran without errors - VERIFIED")

    # Verify that training converged (errors should be small after 3 epochs with 1000 samples)
    w_error_abs = error_w.abs().max().item()
    b_error_abs = error_b.abs().max().item()
    print(f"Max |error in w|: {w_error_abs:.6f}")
    print(f"Max |error in b|: {b_error_abs:.6f}")
    if w_error_abs < 1.0 and b_error_abs < 1.0:
        print("CLAIM 3: Errors are within reasonable range (<1.0) after 3 epochs - VERIFIED")
    else:
        print("CLAIM 3: WARNING - errors are larger than expected (> 1.0)")
except Exception as e:
    import traceback
    print(f"CLAIM 3 RESULT: FAILED - {type(e).__name__}: {e}")
    traceback.print_exc()

print()

# -----------------------------------------------------------------------
# CLAIM 4: self.lr is accessible after save_hyperparameters()
# -----------------------------------------------------------------------
print("=" * 60)
print("CLAIM 4: self.lr is accessible after save_hyperparameters()")
print("=" * 60)

try:
    assert model.lr == 0.03, f"Expected lr=0.03, got {model.lr}"
    print(f"model.lr = {model.lr} - VERIFIED")
    print("CLAIM 4 RESULT: Hyperparameters saved correctly - VERIFIED")
except Exception as e:
    print(f"CLAIM 4 RESULT: FAILED - {type(e).__name__}: {e}")

print()

# -----------------------------------------------------------------------
# CLAIM 5: nn.LazyLinear infers input size (vs nn.Linear(2, 1))
# -----------------------------------------------------------------------
print("=" * 60)
print("CLAIM 5: nn.LazyLinear infers input size correctly")
print("=" * 60)

try:
    # Before forward pass, LazyLinear has UninitializedParameter
    lazy_net_test = nn.LazyLinear(1)
    print(f"Before forward: weight type = {type(lazy_net_test.weight).__name__}")
    # After forward pass with 2-feature input
    x_test = torch.randn(5, 2)
    _ = lazy_net_test(x_test)
    print(f"After forward with 2-feature input: weight shape = {lazy_net_test.weight.shape}")
    assert lazy_net_test.weight.shape == (1, 2), f"Expected (1,2) but got {lazy_net_test.weight.shape}"
    print("CLAIM 5 RESULT: LazyLinear infers input size correctly - VERIFIED")
except Exception as e:
    print(f"CLAIM 5 RESULT: FAILED - {type(e).__name__}: {e}")

print()

# -----------------------------------------------------------------------
# CLAIM 6: Answer key example output is approximate
# (error in estimating w: tensor([ 0.0094, -0.0030])
#  error in estimating b: tensor([0.0137]))
# These are indicative values for a specific random run
# -----------------------------------------------------------------------
print("=" * 60)
print("CLAIM 6: Answer key example output is plausible (order-of-magnitude check)")
print("=" * 60)

# Run a longer training to verify convergence matches expected error magnitudes
torch.manual_seed(0)  # Use seed=0 to get a stable reference
model2 = LinearRegression(lr=0.03)
data2 = SyntheticRegressionData(w=torch.tensor([2.0, -3.4]), b=4.2)
trainer2 = Trainer(max_epochs=3)
trainer2.fit(model2, data2)
w2, b2 = model2.get_w_b()
error_w2 = data2.w - w2.reshape(data2.w.shape)
error_b2 = data2.b - b2
print(f"(seed=0) error in estimating w: {error_w2}")
print(f"(seed=0) error in estimating b: {error_b2}")

# Answer key claims errors ~ [0.0094, -0.0030] for w and [0.0137] for b
# With 3 epochs and lr=0.03, we expect errors < 0.1 in magnitude
w_err_max = error_w2.abs().max().item()
b_err_max = error_b2.abs().max().item()
if w_err_max < 0.5 and b_err_max < 0.5:
    print("CLAIM 6 RESULT: Error magnitudes are plausible (< 0.5) - VERIFIED")
else:
    print(f"CLAIM 6 RESULT: Errors larger than expected ({w_err_max:.4f}, {b_err_max:.4f})")
    print("  Answer key example output may need updating")

print()
print("=" * 60)
print("Summary: All 6 claims tested")
print("=" * 60)
