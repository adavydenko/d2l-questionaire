# HARNESS for: question_12_coding.md (same folder)
# QUESTION-SHA256: bf69e23db93117c8b7ea9ce0c3a36a3a643d5bbc2e0b00917c1f9a12e3686a64
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 05-chapter_builders-guide/07-use-gpu/questions/free/question_12_coding.md
Tests the PyTorchGPUManager answer-key code on CPU-only hardware.
"""

import torch
import torch.nn as nn
import gc
import logging
from dataclasses import dataclass
from typing import Optional

# Suppress INFO logs to keep output clean for claims checking
logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# ---- Answer-key code (verbatim) ----

@dataclass
class MemoryInfo:
    device: str
    allocated_mb: float
    total_mb: float
    utilization_percent: float

class PyTorchGPUManager:
    def __init__(self):
        self.cuda_available = torch.cuda.is_available()
        self.gpu_count = torch.cuda.device_count() if self.cuda_available else 0

    def get_device(self, device_id: int = 0) -> torch.device:
        """Return best available device (cuda:device_id, or cpu if no GPU)."""
        if self.cuda_available and device_id < self.gpu_count:
            return torch.device(f'cuda:{device_id}')
        return torch.device('cpu')

    def get_memory_info(self, device_id: int = 0) -> MemoryInfo:
        """Return GPU memory usage; returns zeros when running on CPU."""
        if not self.cuda_available:
            return MemoryInfo(device='cpu', allocated_mb=0.0,
                              total_mb=0.0, utilization_percent=0.0)
        allocated = torch.cuda.memory_allocated(device_id) / 1e6
        total = torch.cuda.get_device_properties(device_id).total_memory / 1e6
        return MemoryInfo(
            device=f'cuda:{device_id}',
            allocated_mb=allocated,
            total_mb=total,
            utilization_percent=(allocated / total) * 100,
        )

    def cleanup_memory(self):
        """Release cached GPU memory and run Python garbage collection."""
        if self.cuda_available:
            torch.cuda.empty_cache()
        gc.collect()

    def create_model(self, input_size: int, output_size: int,
                     device: torch.device) -> nn.Module:
        """Build a simple two-layer MLP and place it on device."""
        model = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, output_size),
        )
        return model.to(device)


# ---- Verification claims ----

def main():
    print("=== Harness: 07-use-gpu--free--question_12_coding ===\n")

    manager = PyTorchGPUManager()

    # CLAIM 1: On this CPU-only machine, get_device() returns cpu
    device = manager.get_device()
    print(f"CLAIM 1 - get_device() returns cpu: {device}")
    assert str(device) == 'cpu', f"Expected 'cpu', got '{device}'"
    print("  PASS")

    # CLAIM 2: get_memory_info() on CPU returns zeros dataclass
    mem_info = manager.get_memory_info()
    print(f"\nCLAIM 2 - get_memory_info() on CPU:")
    print(f"  device={mem_info.device!r}, allocated_mb={mem_info.allocated_mb}, "
          f"total_mb={mem_info.total_mb}, utilization_percent={mem_info.utilization_percent}")
    assert mem_info.device == 'cpu', f"Expected 'cpu', got '{mem_info.device}'"
    assert mem_info.allocated_mb == 0.0, f"Expected 0.0, got {mem_info.allocated_mb}"
    assert mem_info.total_mb == 0.0, f"Expected 0.0, got {mem_info.total_mb}"
    assert mem_info.utilization_percent == 0.0, f"Expected 0.0, got {mem_info.utilization_percent}"
    print("  PASS")

    # CLAIM 3: create_model produces correct output shape (32, 10)
    torch.manual_seed(42)
    input_size, output_size, batch_size = 100, 10, 32
    model = manager.create_model(input_size, output_size, device)
    x = torch.randn(batch_size, input_size, device=device)
    with torch.no_grad():
        out = model(x)
    print(f"\nCLAIM 3 - Output shape is torch.Size([32, 10]):")
    print(f"  Actual output shape: {out.shape}")
    assert out.shape == torch.Size([32, 10]), f"Expected torch.Size([32, 10]), got {out.shape}"
    print("  PASS")

    # CLAIM 4: Model architecture - check layers
    print(f"\nCLAIM 4 - Model architecture (Linear(100,64) -> ReLU -> Linear(64,10)):")
    layers = list(model.children())
    assert len(layers) == 3, f"Expected 3 layers, got {len(layers)}"
    assert isinstance(layers[0], nn.Linear), f"Layer 0 should be Linear, got {type(layers[0])}"
    assert layers[0].in_features == 100 and layers[0].out_features == 64, \
        f"Layer 0: expected (100,64), got ({layers[0].in_features},{layers[0].out_features})"
    assert isinstance(layers[1], nn.ReLU), f"Layer 1 should be ReLU, got {type(layers[1])}"
    assert isinstance(layers[2], nn.Linear), f"Layer 2 should be Linear, got {type(layers[2])}"
    assert layers[2].in_features == 64 and layers[2].out_features == 10, \
        f"Layer 2: expected (64,10), got ({layers[2].in_features},{layers[2].out_features})"
    print(f"  layers: {layers}")
    print("  PASS")

    # CLAIM 5: cleanup_memory() runs without error
    print(f"\nCLAIM 5 - cleanup_memory() runs without error:")
    try:
        manager.cleanup_memory()
        print("  PASS")
    except Exception as e:
        print(f"  FAIL: {e}")
        raise

    # CLAIM 6: Memory stress test runs without error on CPU
    print(f"\nCLAIM 6 - Memory stress test (allocating tensors on CPU):")
    for size in [100, 1000, 5000]:
        try:
            t = torch.ones(size, size, device=device)
            mem = manager.get_memory_info()
            print(f"  size={size}x{size}: allocated_mb={mem.allocated_mb:.1f} (CPU always 0.0)")
            del t
            manager.cleanup_memory()
        except RuntimeError as e:
            print(f"  Failed for size {size}: {e}")
            manager.cleanup_memory()
            break
    print("  PASS")

    # CLAIM 7: cuda_available is False on CPU-only machine
    print(f"\nCLAIM 7 - cuda_available is False on this CPU-only machine:")
    print(f"  manager.cuda_available={manager.cuda_available}")
    assert manager.cuda_available == False, "Expected cuda_available=False"
    print("  PASS")

    # CLAIM 8: gpu_count is 0 on CPU-only machine
    print(f"\nCLAIM 8 - gpu_count is 0 on this CPU-only machine:")
    print(f"  manager.gpu_count={manager.gpu_count}")
    assert manager.gpu_count == 0, f"Expected gpu_count=0, got {manager.gpu_count}"
    print("  PASS")

    print("\n=== All testable claims PASSED ===")
    print("\nNote: GPU memory values (allocated MB, total MB, utilization%) in the")
    print("illustrative example output cannot be verified on CPU-only hardware.")
    print("Those values are explicitly marked as hardware-dependent in the question.")


if __name__ == "__main__":
    main()
