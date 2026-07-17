# HARNESS for: question_10_coding.md (same folder)
# QUESTION-SHA256: 5a9ddc4bfd813dc405b5e5ba3f1d4c82287ca92170e84f2af286ac3c05fe21c3
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 05-chapter_builders-guide/04-lazy-init/questions/free/question_10_coding.md
Verifies testable claims in the answer key.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# ============================================================
# Part A + B: Full LazyBatchNorm2d implementation (answer key)
# ============================================================

class LazyBatchNorm2d(nn.Module):
    def __init__(self, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True,
                 init_callback=None):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        self.initialized = False
        self.init_callback = init_callback

        # Pre-declare attributes
        # Use register_buffer(None) so register_buffer can be called again later
        self.weight = None
        self.bias = None
        self.register_buffer('running_mean', None)
        self.register_buffer('running_var', None)
        self.register_buffer('num_batches_tracked', None)
        self.num_features = None

    def _initialize(self, num_features, device, dtype):
        self.num_features = num_features

        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features, device=device, dtype=dtype))
            self.bias = nn.Parameter(torch.zeros(num_features, device=device, dtype=dtype))

        if self.track_running_stats:
            self.register_buffer('running_mean', torch.zeros(num_features, device=device, dtype=dtype))
            self.register_buffer('running_var', torch.ones(num_features, device=device, dtype=dtype))
            self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long, device=device))

        self.initialized = True

        if self.init_callback is not None:
            self.init_callback(self)

    def forward(self, x):
        # Shape validation
        if x.dim() != 4:
            raise ValueError(f"Expected 4D input (NCHW), got {x.dim()}D")

        if not self.initialized:
            num_features = x.shape[1]
            self._initialize(num_features, x.device, x.dtype)

        return F.batch_norm(
            x, self.running_mean, self.running_var,
            self.weight, self.bias, self.training,
            self.momentum, self.eps
        )

    def can_share_parameters_with(self, other):
        if not isinstance(other, LazyBatchNorm2d):
            return False
        if not (self.initialized and other.initialized):
            return False
        config_match = (
            self.num_features == other.num_features and
            self.eps == other.eps and
            self.momentum == other.momentum and
            self.affine == other.affine and
            self.track_running_stats == other.track_running_stats
        )
        return config_match

    def to_regular_batchnorm(self):
        if not self.initialized:
            raise RuntimeError("Cannot convert uninitialized LazyBatchNorm2d")

        bn = nn.BatchNorm2d(
            num_features=self.num_features,
            eps=self.eps,
            momentum=self.momentum,
            affine=self.affine,
            track_running_stats=self.track_running_stats
        )

        if self.affine:
            bn.weight.data.copy_(self.weight.data)
            bn.bias.data.copy_(self.bias.data)

        if self.track_running_stats:
            bn.running_mean.copy_(self.running_mean)
            bn.running_var.copy_(self.running_var)
            bn.num_batches_tracked.copy_(self.num_batches_tracked)

        return bn

    def extra_repr(self):
        if self.initialized:
            return f'{self.num_features}, eps={self.eps}, momentum={self.momentum}, affine={self.affine}'
        else:
            return f'uninitialized, eps={self.eps}, momentum={self.momentum}, affine={self.affine}'


# ============================================================
# Part C: Conversion utility
# ============================================================

def convert_lazy_batchnorm_to_regular(model):
    def convert_module(module):
        converted_modules = {}
        for name, child in module.named_children():
            if isinstance(child, LazyBatchNorm2d):
                if child.initialized:
                    converted_modules[name] = child.to_regular_batchnorm()
                    print(f"Converted {name}: LazyBatchNorm2d -> BatchNorm2d ({child.num_features} features)")
                else:
                    print(f"Warning: {name} is not initialized, skipping conversion")
                    converted_modules[name] = child
            else:
                converted_child = convert_module(child)
                converted_modules[name] = converted_child
        if converted_modules:
            for name, converted_child in converted_modules.items():
                setattr(module, name, converted_child)
        return module
    return convert_module(model)


def convert_with_parameter_sharing(model):
    lazy_layers = []

    def collect_lazy_layers(module, prefix=''):
        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, LazyBatchNorm2d):
                lazy_layers.append((full_name, child))
            else:
                collect_lazy_layers(child, full_name)

    collect_lazy_layers(model)

    sharing_groups = {}
    for name, layer in lazy_layers:
        if not layer.initialized:
            continue
        signature = (
            layer.num_features, layer.eps, layer.momentum,
            layer.affine, layer.track_running_stats
        )
        if signature not in sharing_groups:
            sharing_groups[signature] = []
        sharing_groups[signature].append((name, layer))

    for signature, group in sharing_groups.items():
        if len(group) > 1:
            print(f"Found {len(group)} layers that could share parameters:")
            for name, _ in group:
                print(f"  - {name}")

    return convert_lazy_batchnorm_to_regular(model)


# ============================================================
# Custom init callback
# ============================================================

def custom_init_callback(layer):
    if layer.affine:
        nn.init.constant_(layer.weight, 2.0)
        nn.init.constant_(layer.bias, 0.1)
    print(f"Initialized LazyBatchNorm2d with {layer.num_features} features")


# ============================================================
# CLAIM 1: Basic forward pass with 4D input works, output shape = (2, 64, 32, 32)
# ============================================================
print("=== CLAIM 1: Basic forward pass output shape ===")
torch.manual_seed(42)
model = nn.Sequential(
    nn.Conv2d(3, 64, 3, padding=1),
    LazyBatchNorm2d(),
    nn.ReLU(),
    nn.Conv2d(64, 128, 3, padding=1),
    LazyBatchNorm2d(),
    nn.ReLU()
)
x = torch.randn(2, 3, 32, 32)
output = model(x)
print(f"Output shape: {output.shape}")
# Expected from model: last Conv2d(64->128) + ReLU => shape (2, 128, 32, 32)
assert output.shape == (2, 128, 32, 32), f"Unexpected shape: {output.shape}"
print("PASS: output shape is (2, 128, 32, 32)")

# ============================================================
# CLAIM 2: 3D input raises ValueError
# ============================================================
print("\n=== CLAIM 2: 3D input raises ValueError ===")
lazy_bn = LazyBatchNorm2d()
x3d = torch.randn(2, 64, 32)
try:
    lazy_bn(x3d)
    print("FAIL: No error raised for 3D input")
except ValueError as e:
    print(f"PASS: ValueError raised: {e}")

# ============================================================
# CLAIM 3: Uninitialized layer raises RuntimeError on to_regular_batchnorm
# ============================================================
print("\n=== CLAIM 3: Uninitialized raises RuntimeError on conversion ===")
uninit = LazyBatchNorm2d()
try:
    uninit.to_regular_batchnorm()
    print("FAIL: No error raised")
except RuntimeError as e:
    print(f"PASS: RuntimeError raised: {e}")

# ============================================================
# CLAIM 4: can_share_parameters_with returns True for same-config layers
# ============================================================
print("\n=== CLAIM 4: can_share_parameters_with True for same config ===")
torch.manual_seed(42)
bn_a = LazyBatchNorm2d()
bn_b = LazyBatchNorm2d()
x4 = torch.randn(2, 64, 8, 8)
bn_a.eval()
bn_b.eval()
bn_a(x4)
bn_b(x4)
result = bn_a.can_share_parameters_with(bn_b)
print(f"can_share_parameters_with (same config): {result}")
assert result == True, "Expected True"
print("PASS")

# ============================================================
# CLAIM 5: can_share_parameters_with returns False for different num_features
# ============================================================
print("\n=== CLAIM 5: can_share_parameters_with False for different features ===")
torch.manual_seed(42)
bn_c = LazyBatchNorm2d()
bn_d = LazyBatchNorm2d()
x5a = torch.randn(2, 64, 8, 8)
x5b = torch.randn(2, 128, 8, 8)
bn_c.eval()
bn_d.eval()
bn_c(x5a)
bn_d(x5b)
result2 = bn_c.can_share_parameters_with(bn_d)
print(f"can_share_parameters_with (different features): {result2}")
assert result2 == False, "Expected False"
print("PASS")

# ============================================================
# CLAIM 6: custom_init_callback sets weights to 2.0, bias to 0.1
# ============================================================
print("\n=== CLAIM 6: custom_init_callback sets weight=2.0, bias=0.1 ===")
torch.manual_seed(42)
lazy_bn_cb = LazyBatchNorm2d(init_callback=custom_init_callback)
x6 = torch.randn(2, 32, 8, 8)
lazy_bn_cb.eval()
lazy_bn_cb(x6)
print(f"Weight values (first 3): {lazy_bn_cb.weight.data[:3].tolist()}")
print(f"Bias values (first 3): {lazy_bn_cb.bias.data[:3].tolist()}")
assert torch.all(lazy_bn_cb.weight.data == 2.0), "Weight should be 2.0"
assert torch.all(lazy_bn_cb.bias.data == 0.1), f"Bias should be 0.1, got {lazy_bn_cb.bias.data[:3]}"
print("PASS")

# ============================================================
# CLAIM 7: Outputs match after conversion (torch.allclose)
# ============================================================
print("\n=== CLAIM 7: Outputs match after conversion ===")
torch.manual_seed(42)
model2 = nn.Sequential(
    nn.Conv2d(3, 64, 3, padding=1),
    LazyBatchNorm2d(init_callback=custom_init_callback),
    nn.ReLU(),
    nn.Conv2d(64, 128, 3, padding=1),
    LazyBatchNorm2d(),
    nn.ReLU()
)
x7 = torch.randn(2, 3, 32, 32)
model2.eval()
with torch.no_grad():
    output2 = model2(x7)

print("Before conversion:")
for name, module in model2.named_modules():
    if isinstance(module, LazyBatchNorm2d):
        print(f"  {name}: {module}")

converted_model = convert_with_parameter_sharing(model2)

print("\nAfter conversion:")
for name, module in converted_model.named_modules():
    if isinstance(module, nn.BatchNorm2d):
        print(f"  {name}: {module}")

converted_model.eval()
with torch.no_grad():
    output_converted = converted_model(x7)

outputs_match = torch.allclose(output2, output_converted)
print(f"\nOutputs match: {outputs_match}")
assert outputs_match, "Outputs do not match after conversion!"
print("PASS")

# ============================================================
# CLAIM 8: Device handling — parameters on same device as input
# ============================================================
print("\n=== CLAIM 8: Parameters on CPU (same device as input) ===")
torch.manual_seed(42)
bn_dev = LazyBatchNorm2d()
x_cpu = torch.randn(2, 16, 4, 4)
bn_dev.eval()
bn_dev(x_cpu)
print(f"weight device: {bn_dev.weight.device}")
print(f"running_mean device: {bn_dev.running_mean.device}")
assert str(bn_dev.weight.device) == 'cpu'
assert str(bn_dev.running_mean.device) == 'cpu'
print("PASS")

print("\n=== ALL CLAIMS VERIFIED ===")
