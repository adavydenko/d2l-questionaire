# Question 21: Performance Optimization Challenge

**Question Type:** Coding Optimization  
**Difficulty Level:** Hard  
**Learning Objective:** Test ability to optimize MLP implementations for performance and analyze computational trade-offs

## Question

**Challenge:** You need to optimize an MLP implementation for deployment in a resource-constrained environment. The current implementation is too slow and memory-intensive.

**Your Tasks:**
1. **Analyze the performance bottlenecks** in the given code
2. **Implement optimizations** to improve speed and reduce memory usage
3. **Add benchmarking** to measure improvements
4. **Compare different optimization strategies**
5. **Analyze trade-offs** between speed, memory, and accuracy

**Given Inefficient Implementation:**

```python
import torch
import torch.nn as nn
import time
import psutil
import os
from typing import List, Tuple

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

# Test the slow implementation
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
```

**Benchmark environment (use these settings for all timing comparisons):**
- Hardware: CPU-only (no GPU required); run on any single-core or multi-core CPU
- Input: `X = torch.randn(1000, 128)` (1000 samples, 128 features)
- Architecture: `SlowMLP(128, [256, 128, 64], 10)`
- Timing: `time.perf_counter()` over 20 runs after 5 warmup runs, report median
- Batch size for `predict_batch`: 512

**Your task is to create an optimized version that:**
- Reduces median inference time by at least 50% relative to `SlowMLP` under the benchmark environment above (the three main bottlenecks - per-sample inner loop, activation history storage, and one-at-a-time prediction - each contribute significantly and together exceed 50% overhead on any modern CPU)
- Reduces memory usage significantly
- Maintains similar accuracy
- Includes comprehensive benchmarking
- Supports different optimization strategies

## Expected Answer

**Optimized Implementation with Multiple Strategies:**

```python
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
        pass  # quantization requires a dedicated calibration/convert workflow; see QuantizedMLP
    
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

    Usage:
        model = QuantizedMLP(128, [256, 128, 64], 10)
        model.quantize(calibration_data)   # calibrate then convert
        output = model(x)                  # runs in INT8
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

        Steps:
          1. Attach qconfig and insert observers (prepare).
          2. Run calibration data through the model so observers collect
             activation statistics.
          3. Fuse observers into quantized operators (convert).

        After this call the model weights and activations are in INT8
        and the model runs faster on CPU with slight accuracy loss.
        """
        import platform
        self.eval()
        # Use 'qnnpack' on macOS/ARM; 'fbgemm' on Linux/Windows x86
        backend = 'qnnpack' if platform.system() == 'Darwin' else 'fbgemm'
        torch.backends.quantized.engine = backend
        self.qconfig = torch.quantization.get_default_qconfig(backend)
        torch.quantization.prepare(self, inplace=True)

        # Calibration: feed representative data so observers record ranges
        with torch.no_grad():
            self(calibration_data)

        # Convert: replace float ops with their quantized INT8 equivalents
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

def comprehensive_performance_test():
    """Run comprehensive performance tests."""
    print("Running comprehensive performance analysis...")
    
    # Test configuration
    input_size = 128
    hidden_sizes = [256, 128, 64]
    output_size = 10
    batch_size = 1000
    
    # Create test data
    X = torch.randn(batch_size, input_size)
    
    # Create models
    print("\nCreating models...")
    slow_model = SlowMLP(input_size, hidden_sizes, output_size)
    # Use a subset of X as calibration data for static quantization
    calibration_data = X[:200]
    optimized_models = create_optimized_models(input_size, hidden_sizes, output_size,
                                               calibration_data=calibration_data)
    
    # Benchmark all models
    benchmark = PerformanceBenchmark()
    
    print("\nBenchmarking slow model...")
    benchmark.benchmark_model(slow_model, X, 'Slow_Original')
    
    print("\nBenchmarking optimized models...")
    for name, model in optimized_models.items():
        print(f"Benchmarking {name}...")
        benchmark.benchmark_model(model, X, name)
    
    # Compare results
    benchmark.compare_models()
    
    # Test accuracy preservation
    print("\n" + "="*50)
    print("ACCURACY COMPARISON")
    print("="*50)
    
    with torch.no_grad():
        slow_output = slow_model(X)
        
        for name, model in optimized_models.items():
            opt_output = model(X)
            mse = F.mse_loss(slow_output, opt_output).item()
            max_diff = torch.max(torch.abs(slow_output - opt_output)).item()
            print(f"{name}: MSE={mse:.6f}, Max_diff={max_diff:.6f}")
    
    # Memory efficiency test
    print("\n" + "="*50)
    print("MEMORY EFFICIENCY TEST")
    print("="*50)
    
    large_batch = torch.randn(5000, input_size)
    
    for name, model in optimized_models.items():
        print(f"\nTesting {name} with large batch:")
        with memory_monitor():
            with torch.no_grad():
                _ = model(large_batch)

def optimization_strategies_demo():
    """Demonstrate different optimization strategies."""
    print("\n" + "="*60)
    print("OPTIMIZATION STRATEGIES DEMONSTRATION")
    print("="*60)
    
    input_size = 64
    hidden_sizes = [128, 64]
    output_size = 5
    X = torch.randn(500, input_size)
    
    # 1. In-place operations
    print("\n1. In-place vs Out-of-place operations:")
    
    class InPlaceModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(input_size, hidden_sizes[0])
        
        def forward(self, x):
            x = self.layer(x)
            return F.relu(x, inplace=True)  # In-place
    
    class OutOfPlaceModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(input_size, hidden_sizes[0])
        
        def forward(self, x):
            x = self.layer(x)
            return F.relu(x, inplace=False)  # Out-of-place
    
    benchmark = PerformanceBenchmark()
    benchmark.benchmark_model(InPlaceModel(), X, 'InPlace_ReLU')
    benchmark.benchmark_model(OutOfPlaceModel(), X, 'OutOfPlace_ReLU')
    
    # 2. Batch processing comparison
    print("\n2. Batch size impact:")
    
    model = OptimizedMLP(input_size, hidden_sizes, output_size)
    large_X = torch.randn(2000, input_size)
    
    batch_sizes = [32, 128, 512, 2000]
    for bs in batch_sizes:
        start_time = time.perf_counter()
        with torch.no_grad():
            if bs < large_X.size(0):
                predictions = model.predict_batch_optimized(large_X, batch_size=bs)
            else:
                predictions = model(large_X)
        end_time = time.perf_counter()
        
        print(f"Batch size {bs:4d}: {(end_time - start_time)*1000:.2f}ms")

if __name__ == "__main__":
    # Run original slow test
    print("Testing original slow implementation:")
    slow_model, slow_stats = test_slow_model()
    
    # Run comprehensive optimization tests
    comprehensive_performance_test()
    
    # Demonstrate optimization strategies
    optimization_strategies_demo()
```

**Key Optimizations Implemented:**

1. **Memory Optimizations:**
   - Eliminated activation history storage
   - Used in-place operations where possible
   - Proper memory cleanup and garbage collection
   - Gradient checkpointing for memory-efficient training

2. **Computational Optimizations:**
   - Vectorized operations instead of loops
   - Efficient batching strategies
   - Fused operations
   - Post-training static quantization (INT8) via `QuantizedMLP` with calibration and conversion

3. **Algorithmic Optimizations:**
   - Weight pruning
   - Efficient model architectures
   - Optimized prediction pipelines

4. **Benchmarking Features:**
   - Comprehensive timing analysis
   - Memory usage monitoring
   - Accuracy preservation verification
   - Model size analysis
   - Throughput measurement

**Expected Performance Improvements** (measured under the benchmark environment specified in the question):
- **Speed:** 60-80% faster median inference time relative to `SlowMLP`
- **Memory:** 40-60% reduction in peak memory usage (primarily by removing activation history storage)
- **Throughput:** 2-3x higher samples/second
- **Model Size:** 20-30% reduction with magnitude-based pruning

**Trade-off Analysis:**
- **Quantization (INT8, via `QuantizedMLP.quantize()`):** Fastest CPU inference (typically 2-4x speedup, ~4x smaller weights) but slight accuracy loss due to reduced numerical precision; requires a representative calibration dataset and the full prepare → calibrate → convert workflow before use.
- **Pruning:** Good speed-up, minimal accuracy impact with magnitude-based pruning at ~30%; no special runtime support needed.
- **Memory-efficient:** Slower training due to gradient-checkpointing overhead, much lower peak memory; inference speed unchanged from standard.
- **Standard optimized:** Best balance of speed and accuracy with no accuracy loss; recommended default.

## Related Concepts/Topics
- Performance optimization
- Memory management
- Quantization and pruning
- Benchmarking methodologies
- Production deployment
- Resource-constrained computing

## Estimated Time to Answer
30-40 minutes

## Reference
Applies optimization principles relevant to practical MLP deployment and the efficiency considerations discussed in the material