# Coding Question 3: Memory-Efficient Training Optimization (Hard)

**Difficulty Level:** Hard  
**Learning Objective:** Students will be able to design and implement memory optimization strategies for training large neural networks by analyzing memory bottlenecks and evaluating trade-offs between memory usage and computational efficiency  
**Format:** Solve Design Problem  
**Estimated Time:** 35-45 minutes

**Scope note:** Advanced open-ended design question drawing on material beyond the core backpropagation chapter, including PyTorch-specific APIs (`torch.utils.checkpoint`, `torch.amp.autocast`, CUDA memory profiling) and production systems engineering. Intended as a bonus/project problem rather than a timed exam item. Students without prior PyTorch GPU experience may address the conceptual design in pseudocode for partial credit.

## Question

You are training a large neural network for image classification, but running into GPU memory limitations. The current implementation stores all intermediate activations for the entire batch, causing memory overflow with large batch sizes.

**Design and implement a memory-efficient solution** that addresses the following requirements:

1. **Implement gradient checkpointing** to reduce activation memory usage
2. **Design a dynamic batch size system** that adapts to available memory
3. **Optimize the backward pass** to minimize peak memory consumption
4. **Analyze the trade-offs** between memory usage and training speed

### Starter Code:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import gc

class MemoryEfficientModel(nn.Module):
    def __init__(self, num_layers=10, hidden_size=1024):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)
        ])
        self.output = nn.Linear(hidden_size, 1000)  # 1000 classes
        
    def forward(self, x):
        # TODO: Implement memory-efficient forward pass
        # Hint: Use gradient checkpointing for some layers
        pass

class MemoryOptimizedTrainer:
    def __init__(self, model, initial_batch_size=64):
        self.model = model
        self.initial_batch_size = initial_batch_size
        self.current_batch_size = initial_batch_size
        
    def get_memory_usage(self):
        """Get current GPU memory usage in MB"""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1024 / 1024
        return 0
    
    def adaptive_batch_size(self, dataloader):
        """
        TODO: Implement adaptive batch size that adjusts based on available memory
        Hint: Monitor memory usage and adjust batch size dynamically
        """
        pass
    
    def memory_efficient_backward(self, loss):
        """
        TODO: Implement memory-efficient backward pass
        Hint: Consider gradient accumulation and manual memory management
        """
        pass
    
    def train_step(self, batch_data, batch_labels):
        """
        TODO: Implement complete memory-efficient training step
        Requirements:
        1. Handle variable batch sizes
        2. Use gradient checkpointing
        3. Implement gradient accumulation if needed
        4. Monitor and manage memory usage
        """
        pass

# Performance analysis function
def analyze_memory_performance():
    """
    TODO: Implement analysis comparing:
    1. Memory usage with/without optimizations
    2. Training speed impact
    3. Model accuracy preservation
    """
    pass

# Your task: Complete all TODO sections above
```

## Answer

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import gc
import time

class MemoryEfficientModel(nn.Module):
    def __init__(self, num_layers=10, hidden_size=1024, use_checkpointing=False):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)
        ])
        self.output = nn.Linear(hidden_size, 1000)
        self.use_checkpointing = use_checkpointing
        self.checkpoint_interval = max(1, num_layers // 2)  # Checkpoint every 2 layers
        
    def forward(self, x):
        """Memory-efficient forward pass with optional gradient checkpointing"""
        for i, layer in enumerate(self.layers):
            if self.use_checkpointing and i % self.checkpoint_interval == 0 and i > 0:
                # Use gradient checkpointing to trade compute for memory
                x = checkpoint(self._checkpoint_forward, x, layer, use_reentrant=False)
            else:
                x = F.relu(layer(x))
        
        return self.output(x)
    
    def _checkpoint_forward(self, x, layer):
        """Helper function for gradient checkpointing"""
        return F.relu(layer(x))

class MemoryOptimizedTrainer:
    def __init__(self, model, initial_batch_size=64, max_memory_mb=8000):
        self.model = model
        self.initial_batch_size = initial_batch_size
        self.current_batch_size = initial_batch_size
        self.max_memory_mb = max_memory_mb
        self.memory_history = []
        
    def get_memory_usage(self):
        """Get current GPU memory usage in MB"""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1024 / 1024
        return 0
    
    def adaptive_batch_size(self, target_memory_ratio=0.8):
        """Adaptive batch size based on memory usage"""
        current_memory = self.get_memory_usage()
        memory_ratio = current_memory / self.max_memory_mb
        
        if memory_ratio > target_memory_ratio:
            # Reduce batch size if memory usage is too high
            self.current_batch_size = max(1, int(self.current_batch_size * 0.8))
            print(f"Reduced batch size to {self.current_batch_size}")
        elif memory_ratio < target_memory_ratio * 0.6 and self.current_batch_size < self.initial_batch_size:
            # Increase batch size if memory allows
            self.current_batch_size = min(self.initial_batch_size, 
                                        int(self.current_batch_size * 1.2))
            print(f"Increased batch size to {self.current_batch_size}")
        
        return self.current_batch_size
    
    def memory_efficient_backward(self, loss, accumulation_steps=1):
        """Memory-efficient backward pass with gradient accumulation"""
        # Normalize loss for gradient accumulation
        loss = loss / accumulation_steps
        
        # Backward pass
        loss.backward()
        
        # Manual memory cleanup
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        return loss.item()
    
    def train_step(self, batch_data, batch_labels, optimizer, criterion, accumulation_steps=1):
        """Complete memory-efficient training step"""
        total_loss = 0
        memory_before = self.get_memory_usage()
        
        # Split batch if needed for gradient accumulation
        batch_size = batch_data.size(0)
        mini_batch_size = max(1, batch_size // accumulation_steps)
        
        optimizer.zero_grad()
        
        for step in range(accumulation_steps):
            start_idx = step * mini_batch_size
            end_idx = min((step + 1) * mini_batch_size, batch_size)
            
            if start_idx >= batch_size:
                break
                
            # Mini-batch forward pass
            mini_data = batch_data[start_idx:end_idx]
            mini_labels = batch_labels[start_idx:end_idx]
            
            # Forward pass with automatic mixed precision for memory efficiency
            # autocast() is a no-op on CPU, so it is safe to use unconditionally
            with torch.amp.autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
                outputs = self.model(mini_data)
                loss = criterion(outputs, mini_labels)
            
            # Memory-efficient backward
            step_loss = self.memory_efficient_backward(loss, accumulation_steps)
            total_loss += step_loss
            
            # Monitor memory usage
            current_memory = self.get_memory_usage()
            self.memory_history.append(current_memory)
            
            # Adaptive batch sizing for next iteration
            if current_memory > self.max_memory_mb * 0.9:
                self.adaptive_batch_size()
        
        # Optimizer step
        optimizer.step()
        
        memory_after = self.get_memory_usage()
        
        return {
            'loss': total_loss,
            'memory_before': memory_before,
            'memory_after': memory_after,
            'memory_peak': max(self.memory_history[-accumulation_steps:]),
            'batch_size_used': self.current_batch_size
        }

def analyze_memory_performance():
    """Comprehensive memory and performance analysis"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test configurations
    configs = [
        {'name': 'Baseline', 'use_checkpointing': False, 'batch_size': 32},
        {'name': 'Checkpointing', 'use_checkpointing': True, 'batch_size': 32},
        {'name': 'Adaptive + Checkpointing', 'use_checkpointing': True, 'batch_size': 64}
    ]
    
    results = {}
    
    for config in configs:
        print(f"\nTesting {config['name']}...")
        
        # Create model with the configuration's checkpointing setting
        model = MemoryEfficientModel(
            num_layers=8, hidden_size=512,
            use_checkpointing=config['use_checkpointing']
        ).to(device)
        trainer = MemoryOptimizedTrainer(model, initial_batch_size=config['batch_size'])
        optimizer = torch.optim.Adam(model.parameters())
        criterion = nn.CrossEntropyLoss()
        
        # Simulate training data
        batch_data = torch.randn(config['batch_size'], 512).to(device)
        batch_labels = torch.randint(0, 1000, (config['batch_size'],)).to(device)
        
        # Measure performance
        start_time = time.time()
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        
        # Training step
        metrics = trainer.train_step(batch_data, batch_labels, optimizer, criterion)
        
        end_time = time.time()
        peak_memory = torch.cuda.max_memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else 0
        
        memory_before = metrics['memory_before']
        memory_after = metrics['memory_after']
        memory_efficiency = memory_after / memory_before if memory_before > 0 else float('nan')

        results[config['name']] = {
            'execution_time': end_time - start_time,
            'peak_memory_mb': peak_memory,
            'final_loss': metrics['loss'],
            'memory_efficiency': memory_efficiency
        }
        
        print(f"  Execution time: {results[config['name']]['execution_time']:.3f}s")
        print(f"  Peak memory: {results[config['name']]['peak_memory_mb']:.1f} MB")
        print(f"  Memory efficiency ratio: {results[config['name']]['memory_efficiency']:.3f}")
    
    # Comparative analysis
    print("\n=== Performance Comparison ===")
    baseline = results['Baseline']
    
    for name, result in results.items():
        if name != 'Baseline':
            memory_savings = (baseline['peak_memory_mb'] - result['peak_memory_mb']) / baseline['peak_memory_mb'] * 100
            time_overhead = (result['execution_time'] - baseline['execution_time']) / baseline['execution_time'] * 100
            
            print(f"\n{name} vs Baseline:")
            print(f"  Memory savings: {memory_savings:.1f}%")
            print(f"  Time overhead: {time_overhead:.1f}%")
            print(f"  Trade-off ratio: {memory_savings / max(time_overhead, 0.1):.2f} (higher is better)")
    
    return results

# Run analysis
if __name__ == "__main__":
    performance_results = analyze_memory_performance()
```

## Explanation

**1. Gradient Checkpointing Implementation:**
- **Concept:** Trade memory for computation by recomputing activations during the backward pass instead of storing them during the forward pass
- **Implementation:** Use `torch.utils.checkpoint` to selectively checkpoint expensive layers; the `use_checkpointing` flag controls whether checkpointing is active so that baseline and optimized configurations differ concretely
- **Memory Savings:** Reduces activation memory from O(L×B×H) to O(√L×B×H) where L=layers, B=batch, H=hidden size when checkpointing every √L layers
- **Trade-off:** Extra recomputation increases wall-clock time per step; exact overhead depends on model size, hardware, and checkpoint frequency and should be measured empirically

**2. Adaptive Batch Size System:**
- **Dynamic Monitoring:** Continuously track GPU memory usage during training
- **Adaptive Algorithm:** Reduce batch size when memory exceeds 80% threshold, increase when below 48%
- **Graceful Degradation:** Prevents OOM errors while maintaining training progress
- **Real-world Application:** Essential for production training with variable input sizes

**3. Memory-Efficient Backward Pass:**
- **Gradient Accumulation:** Split large batches into smaller mini-batches
- **Manual Memory Management:** Explicit cache clearing and garbage collection
- **Mixed Precision:** Use automatic mixed precision (AMP) to reduce memory footprint
- **Memory Normalization:** Properly scale gradients for accumulation steps

**4. Performance Trade-off Analysis:**
- **Memory vs Speed:** Checkpointing lowers peak activation memory at the cost of recomputing those activations during the backward pass; the `analyze_memory_performance` function measures and prints empirical savings and overhead for each configuration
- **Batch Size Impact:** Smaller batches reduce memory but may hurt convergence
- **Adaptive Benefits:** Maintains stable memory usage while maximizing batch size
- **Production Considerations:** Essential for deploying large models with limited resources

**Real-World Applications:**
- Training large language models (GPT, BERT) on consumer GPUs
- Fine-tuning vision transformers with limited VRAM
- Distributed training with memory-constrained nodes
- Mobile and edge device model training

## Related Concepts

- GPU memory management and CUDA optimization
- Gradient accumulation and distributed training
- Automatic mixed precision (AMP) training
- Computational graph optimization
- Production ML system design
- Memory-compute trade-offs in deep learning