# Question 12: Coding Exercise (Basic to Medium)

## Question Type: Programming Challenge
**Difficulty Level:** Basic to Medium  
**Learning Objective:** Apply PyTorch GPU device management concepts and solve practical GPU memory management problems

## Question Text:
**PyTorch GPU Memory Manager**

As a deep learning engineer, you need to create a utility library in PyTorch to handle GPU operations and memory management consistently. Your task is to implement a `PyTorchGPUManager` class.

**Requirements:**

### Part A: Device Detection and Management (Basic)
Implement a `PyTorchGPUManager` class that:
1. Detects available CUDA devices (with graceful fallback to CPU)
2. Provides a method to select the best available device
3. Handles the case where no GPU is available

### Part B: Memory Management Utilities (Medium)
Extend your class to include:
1. Memory monitoring (allocated vs. total GPU memory)
2. Automatic memory cleanup (`empty_cache`)
3. Memory usage reporting as a formatted string

### Part C: Practical Application (Medium)
Create a practical example that:
1. Loads a simple `nn.Sequential` model onto the selected device
2. Runs inference on a batch of random data on that device
3. Reports memory usage before and after cleanup
4. Handles potential device/memory issues gracefully

**Starter Code Structure:**
```python
import torch
import torch.nn as nn
import gc
from dataclasses import dataclass
from typing import Optional

@dataclass
class MemoryInfo:
    device: str
    allocated_mb: float
    total_mb: float
    utilization_percent: float

class PyTorchGPUManager:
    def __init__(self):
        # Your implementation here
        pass

    def get_device(self, device_id: int = 0) -> torch.device:
        # Return best available device (cuda:device_id or cpu)
        pass

    def get_memory_info(self, device_id: int = 0) -> MemoryInfo:
        # Return memory usage for the specified GPU (or zeros for CPU)
        pass

    def cleanup_memory(self):
        # Release cached GPU memory and run gc.collect()
        pass

    def create_model(self, input_size: int, output_size: int,
                     device: torch.device) -> nn.Module:
        # Build and return a simple two-layer MLP on the given device
        pass
```

**What should your code handle:**
- GPU unavailability (fall back to CPU silently)
- Memory monitoring before and after cleanup
- Correct device placement for both model and input tensors
- Graceful error handling around inference

## Correct Answer:

```python
import torch
import torch.nn as nn
import gc
import time
import logging
from dataclasses import dataclass
from typing import Optional

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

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
        logger.info(f"PyTorch {torch.__version__} | CUDA available: {self.cuda_available} | GPUs: {self.gpu_count}")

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
            logger.info("GPU cache cleared")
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


def practical_example():
    """Demonstrate PyTorchGPUManager with inference and memory reporting."""
    manager = PyTorchGPUManager()
    device = manager.get_device()
    logger.info(f"Using device: {device}")

    input_size, output_size, batch_size = 100, 10, 32
    model = manager.create_model(input_size, output_size, device)
    logger.info("Model created successfully")

    # Create input tensor directly on the target device
    x = torch.randn(batch_size, input_size, device=device)

    # Report memory before inference
    mem_before = manager.get_memory_info()
    logger.info(f"Memory before inference: {mem_before.allocated_mb:.1f} MB "
                f"/ {mem_before.total_mb:.1f} MB ({mem_before.utilization_percent:.1f}%)")

    try:
        with torch.no_grad():
            out = model(x)
        logger.info(f"Output shape: {out.shape}")  # (32, 10)
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        return

    # Report memory after inference, then clean up
    mem_after = manager.get_memory_info()
    logger.info(f"Memory after inference:  {mem_after.allocated_mb:.1f} MB "
                f"/ {mem_after.total_mb:.1f} MB ({mem_after.utilization_percent:.1f}%)")

    manager.cleanup_memory()
    mem_clean = manager.get_memory_info()
    logger.info(f"Memory after cleanup:    {mem_clean.allocated_mb:.1f} MB "
                f"/ {mem_clean.total_mb:.1f} MB ({mem_clean.utilization_percent:.1f}%)")


def memory_stress_test():
    """Allocate progressively larger tensors and verify cleanup."""
    manager = PyTorchGPUManager()
    device = manager.get_device()
    logger.info(f"\n=== Memory Stress Test (device: {device}) ===")

    for size in [100, 1000, 5000]:
        try:
            logger.info(f"Allocating {size}x{size} tensor...")
            t = torch.ones(size, size, device=device)
            mem = manager.get_memory_info()
            logger.info(f"  Allocated: {mem.allocated_mb:.1f} MB")
            del t
            manager.cleanup_memory()
        except RuntimeError as e:
            logger.warning(f"  Failed for size {size}: {e}")
            manager.cleanup_memory()
            break


if __name__ == "__main__":
    print("=== PyTorch GPU Manager Demo ===")
    practical_example()
    memory_stress_test()
    print("\n=== Demo Complete ===")
```

## Key Features Implemented:

### Part A: Device Detection and Management
- **CUDA detection** via `torch.cuda.is_available()` and `torch.cuda.device_count()`
- **Automatic CPU fallback** when no GPU is present
- **`torch.device` objects** used consistently for placement

### Part B: Memory Management
- **GPU memory monitoring** via `torch.cuda.memory_allocated()` and `get_device_properties().total_memory`
- **Cache release** via `torch.cuda.empty_cache()` plus `gc.collect()`
- **Structured `MemoryInfo` dataclass** for standardised reporting

### Part C: Practical Application
- **Model and tensor placed on the same device** — a common pitfall avoided
- **`torch.no_grad()` context manager** used during inference to suppress gradient tracking
- **Memory snapshots** taken before and after inference, and after cleanup
- **Graceful error handling** around inference

## Example Output (Illustrative):
*Actual values will vary based on hardware and PyTorch version.*
```
=== PyTorch GPU Manager Demo ===
INFO: PyTorch 2.3.0 | CUDA available: True | GPUs: 1
INFO: Using device: cuda:0
INFO: Model created successfully
INFO: Memory before inference: 0.5 MB / 8192.0 MB (0.0%)
INFO: Output shape: torch.Size([32, 10])
INFO: Memory after inference:  0.6 MB / 8192.0 MB (0.0%)
INFO: GPU cache cleared
INFO: Memory after cleanup:    0.5 MB / 8192.0 MB (0.0%)

=== Memory Stress Test (device: cuda:0) ===
INFO: Allocating 100x100 tensor...
INFO:   Allocated: 0.5 MB
INFO: GPU cache cleared
INFO: Allocating 1000x1000 tensor...
INFO:   Allocated: 4.5 MB
INFO: GPU cache cleared
INFO: Allocating 5000x5000 tensor...
INFO:   Allocated: 100.5 MB
INFO: GPU cache cleared

=== Demo Complete ===
```

## Learning Outcomes Demonstrated:

1. **Device management** - Selecting GPU vs. CPU with `torch.cuda.is_available()`
2. **Memory monitoring** - Reading allocated and total GPU memory in PyTorch
3. **Memory cleanup** - Using `torch.cuda.empty_cache()` and `gc.collect()`
4. **Correct device placement** - Moving both model and input tensors to the same device
5. **Error handling** - Catching `RuntimeError` for out-of-memory conditions
6. **Code organisation** - Clean class structure with dataclass-based reporting

## Detailed Explanation:
This solution demonstrates core PyTorch GPU programming concepts from the chapter:
- **`torch.device`** as the single source of truth for placement decisions
- **`tensor.to(device)` / `model.to(device)`** for consistent placement
- **`torch.cuda.memory_allocated()` / `get_device_properties()`** for runtime monitoring
- **`torch.cuda.empty_cache()`** to release the PyTorch caching allocator's reserved blocks
- **`torch.no_grad()`** to avoid building a computation graph during inference

The code reinforces the chapter's emphasis on explicit device management and resource-aware programming.

## Estimated Time to Answer: 35-45 minutes

## Related Concepts/Topics:
- PyTorch device management (`torch.device`, `.to(device)`)
- CUDA availability detection (`torch.cuda.is_available()`)
- GPU memory monitoring and cleanup
- `torch.no_grad()` for inference
- Error handling in GPU code (out-of-memory, device mismatch)
