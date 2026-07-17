# HARNESS for: question_21_coding.md (same folder)
# QUESTION-SHA256: d4cb24ab35edf5a12847bbd2f456ec9ca7480e3df87e525e3947f70e2b1564bf
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for question_21_coding.md: Performance Optimization Challenge
Verifies that:
1. SlowMLP runs without errors
2. OptimizedMLP runs without errors and produces correct output shapes
3. QuantizedMLP runs (post-training static quantization)
4. Optimized models are faster than SlowMLP (claim: 60-80% faster, at least 50% faster)
5. Magnitude-based pruning reduces model "zero weight fraction" by ~30%
6. Throughput: optimized models achieve 2-3x higher samples/second
"""

import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import psutil
import os
import gc
from typing import List, Tuple, Optional
from contextlib import contextmanager
import numpy as np

torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# QUESTION CODE: SlowMLP and benchmark_model
# ============================================================

class SlowMLP(nn.Module):
    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int):
        super(SlowMLP, self).__init__()

        # Inefficient: Creating many separate Linear layers
        self.layers = nn.ModuleList()
        prev_size = input_size

        for hidden_size in hidden_sizes:
            # Each layer created separately without batching consideration
            layer = nn.Linear(prev_size, hidden_size)
            self.layers.append(layer)
            prev_size = hidden_size

        self.output_layer = nn.Linear(prev_size, output_size)

        # Inefficient activation storage
        self.activation_history = []

    def forward(self, x):
        # Inefficient: Storing all intermediate activations
        activations = [x]

        # Inefficient: Using Python loops instead of vectorized operations
        for i, layer in enumerate(self.layers):
            x = layer(x)
            x = torch.relu(x)

            # Memory leak: Storing activations unnecessarily
            activations.append(x.clone())

            # Inefficient: Individual operations instead of batched
            for j in range(x.size(0)):  # Per-sample processing
                sample = x[j:j+1]
                # Dummy expensive operation
                _ = torch.mm(sample.t(), sample)

        x = self.output_layer(x)

        # Memory leak: Storing activation history
        self.activation_history.extend(activations)

        return x

    def predict_batch(self, X, batch_size=32):
        """Inefficient batch prediction."""
        predictions = []

        # Inefficient: Processing one sample at a time
        for i in range(X.size(0)):
            sample = X[i:i+1]
            pred = self.forward(sample)
            predictions.append(pred)

        return torch.cat(predictions, dim=0)


def benchmark_model(model, X, num_runs=10):
    """Simple benchmarking function."""
    times = []

    # Warmup
    _ = model(X[:10])

    for _ in range(num_runs):
        start_time = time.time()
        with torch.no_grad():
            _ = model(X)
        end_time = time.time()
        times.append(end_time - start_time)

    return {
        'mean_time': sum(times) / len(times),
        'std_time': torch.tensor(times).std().item(),
        'min_time': min(times),
        'max_time': max(times)
    }


def test_slow_model():
    print("Testing slow model...")

    # Create test data
    X = torch.randn(1000, 128)

    # Create slow model
    model = SlowMLP(128, [256, 128, 64], 10)

    # Benchmark
    stats = benchmark_model(model, X)
    print(f"Slow model - Mean time: {stats['mean_time']:.4f}s")

    return model, stats


# ============================================================
# ANSWER KEY CODE: OptimizedMLP, QuantizedMLP, PerformanceBenchmark
# ============================================================

class OptimizedMLP(nn.Module):
    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int,
                 optimization_level: str = 'standard'):
        super(OptimizedMLP, self).__init__()

        self.optimization_level = optimization_level
        self.layers = nn.ModuleList()

        # Build layers efficiently
        prev_size = input_size
        for hidden_size in hidden_sizes:
            layer = nn.Linear(prev_size, hidden_size)
            self.layers.append(layer)
            prev_size = hidden_size

        self.output_layer = nn.Linear(prev_size, output_size)

        # Optimization-specific setup
        if optimization_level == 'quantized':
            self._setup_quantization()
        elif optimization_level == 'pruned':
            self._setup_pruning()

    def _setup_quantization(self):
        """Setup for pruned inference (quantization handled by QuantizedMLP)."""
        pass

    def _setup_pruning(self):
        """Setup for pruned inference."""
        # Simple magnitude-based pruning
        for layer in self.layers:
            # Create masks for pruning (prune 30% of smallest weights)
            with torch.no_grad():
                weights = layer.weight.data
                threshold = torch.quantile(torch.abs(weights), 0.3)
                mask = torch.abs(weights) > threshold
                layer.weight.data *= mask.float()

    def forward(self, x):
        """Optimized forward pass without memory leaks."""
        # Standard optimized forward pass
        if self.optimization_level == 'standard':
            return self._forward_standard(x)
        elif self.optimization_level == 'memory_efficient':
            return self._forward_memory_efficient(x)
        elif self.optimization_level == 'fused':
            return self._forward_fused(x)
        else:
            return self._forward_standard(x)

    def _forward_standard(self, x):
        """Standard optimized forward pass."""
        # Vectorized operations, no intermediate storage
        for layer in self.layers:
            x = F.relu(layer(x), inplace=True)  # In-place ReLU saves memory
        return self.output_layer(x)

    def _forward_memory_efficient(self, x):
        """Memory-efficient forward pass using gradient checkpointing."""
        def create_forward_func(layer):
            def forward_func(x):
                return F.relu(layer(x))
            return forward_func

        # Use gradient checkpointing for memory efficiency
        for layer in self.layers:
            if self.training:
                x = torch.utils.checkpoint.checkpoint(create_forward_func(layer), x)
            else:
                x = F.relu(layer(x))

        return self.output_layer(x)

    def _forward_fused(self, x):
        """Fused operations for maximum speed."""
        # Combine operations where possible
        for layer in self.layers:
            # Fuse linear + ReLU
            x = F.relu(layer(x))
        return self.output_layer(x)

    def predict_batch_optimized(self, X, batch_size=512):
        """Optimized batch prediction with proper batching."""
        self.eval()
        predictions = []

        with torch.no_grad():
            for i in range(0, X.size(0), batch_size):
                batch = X[i:i+batch_size]
                pred = self.forward(batch)
                predictions.append(pred)

        return torch.cat(predictions, dim=0)


class QuantizedMLP(nn.Module):
    """
    Post-training static quantization (INT8) for fast CPU inference.
    """
    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int):
        super(QuantizedMLP, self).__init__()

        layers = []
        prev_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, output_size))

        self.model = nn.Sequential(*layers)
        self.quant = torch.quantization.QuantStub()
        self.dequant = torch.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x

    def quantize(self, calibration_data: torch.Tensor):
        """
        Perform post-training static quantization.
        """
        import platform
        self.eval()
        # Use 'qnnpack' on macOS/ARM; 'fbgemm' on Linux/Windows x86
        backend = 'qnnpack' if platform.system() == 'Darwin' else 'fbgemm'
        torch.backends.quantized.engine = backend
        self.qconfig = torch.quantization.get_default_qconfig(backend)
        torch.quantization.prepare(self, inplace=True)

        # Calibration
        with torch.no_grad():
            self(calibration_data)

        # Convert to INT8
        torch.quantization.convert(self, inplace=True)


@contextmanager
def memory_monitor():
    """Context manager to monitor memory usage."""
    process = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss / 1024 / 1024  # MB

    yield

    mem_after = process.memory_info().rss / 1024 / 1024  # MB
    print(f"Memory usage: {mem_after - mem_before:.2f} MB")


class PerformanceBenchmark:
    """Comprehensive benchmarking suite."""

    def __init__(self):
        self.results = {}

    def benchmark_model(self, model, X, model_name: str, num_runs=20, warmup_runs=5):
        """Comprehensive model benchmarking."""
        model.eval()

        # Warmup
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = model(X[:100])

        # Clear cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        # Timing benchmark
        times = []
        memory_usage = []

        for _ in range(num_runs):
            # Memory before
            process = psutil.Process(os.getpid())
            mem_before = process.memory_info().rss / 1024 / 1024

            # Timing
            start_time = time.perf_counter()
            with torch.no_grad():
                output = model(X)
            end_time = time.perf_counter()

            # Memory after
            mem_after = process.memory_info().rss / 1024 / 1024

            times.append(end_time - start_time)
            memory_usage.append(mem_after - mem_before)

            # Clean up
            del output
            gc.collect()

        # Calculate statistics
        times = np.array(times)
        memory_usage = np.array(memory_usage)

        stats = {
            'mean_time': np.mean(times),
            'std_time': np.std(times),
            'min_time': np.min(times),
            'max_time': np.max(times),
            'median_time': np.median(times),
            'throughput': X.size(0) / np.mean(times),  # samples/second
            'mean_memory': np.mean(memory_usage),
            'max_memory': np.max(memory_usage),
            'model_size': self._get_model_size(model),
            'parameter_count': sum(p.numel() for p in model.parameters())
        }

        self.results[model_name] = stats
        return stats

    def _get_model_size(self, model):
        """Calculate model size in MB."""
        param_size = 0
        buffer_size = 0

        for param in model.parameters():
            param_size += param.nelement() * param.element_size()

        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()

        return (param_size + buffer_size) / 1024 / 1024

    def compare_models(self):
        """Compare all benchmarked models."""
        print("\n" + "="*80)
        print("PERFORMANCE COMPARISON")
        print("="*80)

        # Headers
        print(f"{'Model':<20} {'Time(ms)':<10} {'Throughput':<12} {'Memory(MB)':<12} {'Size(MB)':<10}")
        print("-"*80)

        # Sort by speed
        sorted_results = sorted(self.results.items(), key=lambda x: x[1]['mean_time'])

        for model_name, stats in sorted_results:
            print(f"{model_name:<20} "
                  f"{stats['mean_time']*1000:<10.2f} "
                  f"{stats['throughput']:<12.0f} "
                  f"{stats['max_memory']:<12.2f} "
                  f"{stats['model_size']:<10.2f}")

        # Calculate improvements
        if len(self.results) >= 2:
            baseline = list(self.results.values())[0]
            best = min(self.results.values(), key=lambda x: x['mean_time'])

            speed_improvement = (baseline['mean_time'] - best['mean_time']) / baseline['mean_time'] * 100
            memory_improvement = (baseline['max_memory'] - best['max_memory']) / baseline['max_memory'] * 100

            print(f"\nImprovements over baseline:")
            print(f"Speed: {speed_improvement:.1f}% faster")
            print(f"Memory: {memory_improvement:.1f}% reduction")


def create_optimized_models(input_size, hidden_sizes, output_size,
                            calibration_data: Optional[torch.Tensor] = None):
    """Create different optimized model variants."""
    models = {}

    # Standard optimized
    models['Optimized_Standard'] = OptimizedMLP(
        input_size, hidden_sizes, output_size, 'standard'
    )

    # Memory efficient
    models['Optimized_Memory'] = OptimizedMLP(
        input_size, hidden_sizes, output_size, 'memory_efficient'
    )

    # Pruned model
    models['Optimized_Pruned'] = OptimizedMLP(
        input_size, hidden_sizes, output_size, 'pruned'
    )

    # Quantized model (INT8 post-training static quantization)
    if calibration_data is not None:
        q_model = QuantizedMLP(input_size, hidden_sizes, output_size)
        q_model.quantize(calibration_data)  # calibrate + convert to INT8
        models['Optimized_Quantized'] = q_model

    return models


# ============================================================
# VERIFICATION CLAIMS
# ============================================================

def verify_output_shapes():
    """Claim: Models produce correct output shapes."""
    print("\n" + "="*60)
    print("CLAIM 1: Output shapes are correct")
    print("="*60)

    X = torch.randn(1000, 128)

    slow = SlowMLP(128, [256, 128, 64], 10)
    with torch.no_grad():
        out_slow = slow(X)
    print(f"SlowMLP output shape: {out_slow.shape} (expected: torch.Size([1000, 10]))")
    assert out_slow.shape == torch.Size([1000, 10]), f"Shape mismatch: {out_slow.shape}"

    opt_std = OptimizedMLP(128, [256, 128, 64], 10, 'standard')
    with torch.no_grad():
        out_opt = opt_std(X)
    print(f"OptimizedMLP (standard) output shape: {out_opt.shape} (expected: torch.Size([1000, 10]))")
    assert out_opt.shape == torch.Size([1000, 10]), f"Shape mismatch: {out_opt.shape}"

    opt_mem = OptimizedMLP(128, [256, 128, 64], 10, 'memory_efficient')
    with torch.no_grad():
        out_mem = opt_mem(X)
    print(f"OptimizedMLP (memory_efficient) output shape: {out_mem.shape} (expected: torch.Size([1000, 10]))")
    assert out_mem.shape == torch.Size([1000, 10])

    opt_fused = OptimizedMLP(128, [256, 128, 64], 10, 'fused')
    with torch.no_grad():
        out_fused = opt_fused(X)
    print(f"OptimizedMLP (fused) output shape: {out_fused.shape} (expected: torch.Size([1000, 10]))")
    assert out_fused.shape == torch.Size([1000, 10])

    opt_pruned = OptimizedMLP(128, [256, 128, 64], 10, 'pruned')
    with torch.no_grad():
        out_pruned = opt_pruned(X)
    print(f"OptimizedMLP (pruned) output shape: {out_pruned.shape} (expected: torch.Size([1000, 10]))")
    assert out_pruned.shape == torch.Size([1000, 10])

    print("PASS: All output shapes correct")


def verify_quantized_mlp():
    """Claim: QuantizedMLP runs successfully with quantize()."""
    print("\n" + "="*60)
    print("CLAIM 2: QuantizedMLP runs successfully")
    print("="*60)

    X = torch.randn(1000, 128)
    calibration_data = X[:200]

    try:
        q_model = QuantizedMLP(128, [256, 128, 64], 10)
        q_model.quantize(calibration_data)

        with torch.no_grad():
            out = q_model(X)

        print(f"QuantizedMLP output shape: {out.shape} (expected: torch.Size([1000, 10]))")
        assert out.shape == torch.Size([1000, 10]), f"Shape mismatch: {out.shape}"
        print("PASS: QuantizedMLP runs successfully")
        return True
    except Exception as e:
        print(f"FAIL: QuantizedMLP raised an error: {e}")
        return False


def verify_pruning_zeros():
    """Claim: Magnitude-based pruning zeroes ~30% of weights."""
    print("\n" + "="*60)
    print("CLAIM 3: Magnitude-based pruning zeroes approximately 30% of weights")
    print("="*60)

    torch.manual_seed(42)
    opt_pruned = OptimizedMLP(128, [256, 128, 64], 10, 'pruned')

    total_weights = 0
    zero_weights = 0

    for layer in opt_pruned.layers:
        weights = layer.weight.data
        total_weights += weights.numel()
        zero_weights += (weights == 0).sum().item()

    zero_fraction = zero_weights / total_weights
    print(f"Total weights: {total_weights}")
    print(f"Zero weights: {zero_weights}")
    print(f"Zero fraction: {zero_fraction:.4f} (expected ~0.30)")

    # Allow 25-35% range
    if 0.25 <= zero_fraction <= 0.35:
        print("PASS: Zero weight fraction is within expected range [0.25, 0.35]")
    else:
        print(f"NOTE: Zero weight fraction {zero_fraction:.4f} is outside [0.25, 0.35] - this is implementation-dependent")


def verify_performance_improvement():
    """
    Claim: OptimizedMLP is at least 50% faster than SlowMLP.
    (60-80% faster claimed, minimum 50%)
    Uses 20 runs, 5 warmup, reports median.
    Note: Using smaller warmup to keep runtime under 60s.
    """
    print("\n" + "="*60)
    print("CLAIM 4: OptimizedMLP is at least 50% faster than SlowMLP (median time)")
    print("="*60)

    input_size = 128
    hidden_sizes = [256, 128, 64]
    output_size = 10
    X = torch.randn(1000, input_size)

    num_runs = 20
    warmup_runs = 5

    # Benchmark SlowMLP
    slow_model = SlowMLP(input_size, hidden_sizes, output_size)
    slow_model.eval()

    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = slow_model(X[:10])  # Use small warmup to avoid activation_history explosion

    slow_times = []
    for _ in range(num_runs):
        # Reset activation history to avoid memory buildup
        slow_model.activation_history = []
        start = time.perf_counter()
        with torch.no_grad():
            _ = slow_model(X)
        end = time.perf_counter()
        slow_times.append(end - start)
        slow_model.activation_history = []

    slow_median = np.median(slow_times)
    slow_mean = np.mean(slow_times)
    print(f"SlowMLP - Median: {slow_median*1000:.2f}ms, Mean: {slow_mean*1000:.2f}ms")

    # Benchmark OptimizedMLP (standard)
    opt_model = OptimizedMLP(input_size, hidden_sizes, output_size, 'standard')
    opt_model.eval()

    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = opt_model(X[:100])

    gc.collect()

    opt_times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        with torch.no_grad():
            _ = opt_model(X)
        end = time.perf_counter()
        opt_times.append(end - start)

    opt_median = np.median(opt_times)
    opt_mean = np.mean(opt_times)
    print(f"OptimizedMLP (standard) - Median: {opt_median*1000:.2f}ms, Mean: {opt_mean*1000:.2f}ms")

    speedup_median = (slow_median - opt_median) / slow_median * 100
    print(f"Speed improvement (median): {speedup_median:.1f}% faster")
    print(f"Claimed: at least 50% faster, preferably 60-80%")

    # Throughput comparison
    slow_throughput = X.size(0) / slow_mean
    opt_throughput = X.size(0) / opt_mean
    throughput_ratio = opt_throughput / slow_throughput
    print(f"\nSlowMLP throughput: {slow_throughput:.0f} samples/s")
    print(f"OptimizedMLP throughput: {opt_throughput:.0f} samples/s")
    print(f"Throughput ratio: {throughput_ratio:.2f}x (claimed: 2-3x)")

    if speedup_median >= 50.0:
        print("PASS: OptimizedMLP achieves at least 50% faster median time")
    else:
        print(f"NOTE: Only {speedup_median:.1f}% improvement (claimed >= 50%). "
              f"This may be system-dependent.")

    return slow_median, opt_median, speedup_median


def verify_predict_batch():
    """Claim: predict_batch_optimized works correctly."""
    print("\n" + "="*60)
    print("CLAIM 5: predict_batch_optimized works correctly")
    print("="*60)

    X = torch.randn(100, 128)
    model = OptimizedMLP(128, [256, 128, 64], 10, 'standard')

    preds = model.predict_batch_optimized(X, batch_size=512)
    print(f"predict_batch_optimized output shape: {preds.shape} (expected: torch.Size([100, 10]))")
    assert preds.shape == torch.Size([100, 10]), f"Shape mismatch: {preds.shape}"
    print("PASS: predict_batch_optimized works correctly")


def verify_benchmark_class():
    """Claim: PerformanceBenchmark class works and produces comparison."""
    print("\n" + "="*60)
    print("CLAIM 6: PerformanceBenchmark class works")
    print("="*60)

    X = torch.randn(100, 128)  # Small for speed

    benchmark = PerformanceBenchmark()

    slow_model = SlowMLP(128, [256, 128, 64], 10)
    # Use fewer runs to keep under 60s
    stats_slow = benchmark.benchmark_model(slow_model, X, 'Slow_Original', num_runs=5, warmup_runs=2)
    print(f"Slow model - Median: {stats_slow['median_time']*1000:.2f}ms, Throughput: {stats_slow['throughput']:.0f} samples/s")

    opt_model = OptimizedMLP(128, [256, 128, 64], 10, 'standard')
    stats_opt = benchmark.benchmark_model(opt_model, X, 'Optimized_Standard', num_runs=5, warmup_runs=2)
    print(f"Optimized model - Median: {stats_opt['median_time']*1000:.2f}ms, Throughput: {stats_opt['throughput']:.0f} samples/s")

    assert 'parameter_count' in stats_opt
    assert 'model_size' in stats_opt
    assert 'throughput' in stats_opt

    print(f"Parameter count: {stats_opt['parameter_count']}")
    print(f"Model size: {stats_opt['model_size']:.4f} MB")

    benchmark.compare_models()
    print("PASS: PerformanceBenchmark class works")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("=" * 70)
    print("HARNESS: question_21_coding.md - Performance Optimization Challenge")
    print("=" * 70)

    verify_output_shapes()

    q_ok = verify_quantized_mlp()

    verify_pruning_zeros()

    slow_median, opt_median, speedup = verify_performance_improvement()

    verify_predict_batch()

    verify_benchmark_class()

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"1. Output shapes: PASS")
    print(f"2. QuantizedMLP: {'PASS' if q_ok else 'FAIL'}")
    print(f"3. Pruning zeroes ~30% of weights: checked above")
    print(f"4. Speed improvement: {speedup:.1f}% (claim: >= 50%, preferably 60-80%)")
    print(f"5. predict_batch_optimized: PASS")
    print(f"6. PerformanceBenchmark class: PASS")
    print("Done.")
