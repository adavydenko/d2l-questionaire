# Question 16: Coding Question - Framework Comparison and Performance Analysis

## Question Details
- **Question Number**: 16
- **Type**: Code Analysis and Prediction
- **Difficulty Level**: Medium-Hard
- **Learning Objective**: Analyze code behavior across frameworks and predict performance characteristics
- **Estimated Time**: 10 minutes
- **Related Concepts**: Framework differences, performance analysis, memory usage, computational efficiency

## Question Text
Analyze the following equivalent implementations of softmax regression in PyTorch and TensorFlow. 

**Part A**: Predict what would happen if you run each implementation with the given input
**Part B**: Explain the key differences in memory usage and computational efficiency
**Part C**: Modify both implementations to handle a scenario with 50,000 classes efficiently

```python
# PyTorch Implementation
import torch
import torch.nn as nn
import torch.nn.functional as F

class PyTorchSoftmax(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.linear = nn.LazyLinear(num_classes)
    
    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        logits = self.linear(x)
        return logits
    
    def train_step(self, x, y):
        logits = self.forward(x)
        loss = F.cross_entropy(logits, y)
        return loss

# TensorFlow Implementation  
import tensorflow as tf

class TensorFlowSoftmax(tf.keras.Model):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.flatten = tf.keras.layers.Flatten()
        self.dense = tf.keras.layers.Dense(num_classes)
        
    def call(self, x):
        x = self.flatten(x)
        logits = self.dense(x)
        return logits
    
    def train_step(self, x, y):
        with tf.GradientTape() as tape:
            logits = self(x)
            loss = tf.keras.losses.sparse_categorical_crossentropy(
                y, logits, from_logits=True
            )
        return tf.reduce_mean(loss)

# Test scenario
def run_comparison():
    # Input: batch_size=64, image_size=28x28, num_classes=1000
    input_shape = (64, 28, 28)
    num_classes = 1000
    
    # PyTorch
    torch_model = PyTorchSoftmax(784, num_classes)
    torch_x = torch.randn(*input_shape)
    torch_y = torch.randint(0, num_classes, (64,))
    
    # TensorFlow
    tf_model = TensorFlowSoftmax(784, num_classes)
    tf_x = tf.random.normal(input_shape)
    tf_y = tf.random.uniform((64,), maxval=num_classes, dtype=tf.int32)
    
    # What happens when we run this?
    torch_loss = torch_model.train_step(torch_x, torch_y)
    tf_loss = tf_model.train_step(tf_x, tf_y)
    
    return torch_loss, tf_loss
```

## Expected Answer Elements
Students should analyze:
1. **Execution behavior** and potential issues
2. **Memory and computational differences**
3. **Framework-specific optimizations**
4. **Scalability solutions** for large class numbers
5. **Performance characteristics**

## Model Answer

### Part A: Execution Prediction

#### PyTorch Execution
```python
torch_loss = torch_model.train_step(torch_x, torch_y)
```

**Expected Behavior:**
- **Lazy initialization**: `nn.LazyLinear` will initialize with 784 input features on first forward pass
- **Memory allocation**: Creates weight matrix [784, 1000] + bias [1000] = 785,000 parameters
- **Forward pass**: Successful computation of logits [64, 1000]
- **Loss computation**: `F.cross_entropy` handles softmax + cross-entropy stably
- **Result**: Single scalar loss value

**Potential Issues:**
- First run slightly slower due to lazy initialization
- Memory allocation happens during forward pass

#### TensorFlow Execution
```python
tf_loss = tf_model.train_step(tf_x, tf_y)
```

**Expected Behavior:**
- **Explicit initialization**: `Dense(1000)` layer already knows output dimension
- **GradientTape context**: Automatically tracks operations for gradient computation
- **Memory allocation**: Same parameter count as PyTorch [784, 1000] + [1000]
- **Loss computation**: `sparse_categorical_crossentropy` with `from_logits=True` ensures stability
- **Result**: Single scalar loss value (after `reduce_mean`)

**Key Difference:**
- TensorFlow explicitly tracks gradients in `GradientTape` context
- PyTorch relies on autograd's automatic tracking

### Part B: Memory Usage and Computational Efficiency Analysis

#### Memory Usage Comparison

**Parameter Memory (Both frameworks approximately equal):**
```python
# Weight matrix: 784 × 1000 = 784,000 parameters
# Bias vector: 1000 parameters  
# Total: 785,000 parameters
# FP32: 785,000 × 4 bytes = 3.14 MB parameter memory
```

**Activation Memory Differences:**

**PyTorch Memory Pattern:**
```python
# Input tensor: [64, 28, 28] = 50,176 values
# Flattened: [64, 784] = 50,176 values (view, no copy)
# Logits: [64, 1000] = 64,000 values
# Loss: scalar (1 value)
# Gradient tracking: Automatic computation graph
```

**TensorFlow Memory Pattern:**
```python
# Input tensor: [64, 28, 28] = 50,176 values
# Flattened: [64, 784] = 50,176 values
# Logits: [64, 1000] = 64,000 values  
# Loss per sample: [64] values (before reduce_mean)
# GradientTape: Explicit gradient tracking overhead
```

#### Computational Efficiency Differences

**PyTorch Advantages:**
- **Dynamic graph**: More flexible for debugging and variable inputs
- **In-place operations**: `torch.flatten` uses views when possible
- **Memory efficiency**: Autograd optimizes memory usage automatically

**TensorFlow Advantages:**
- **Static graph optimization**: Better performance for production deployment
- **XLA compilation**: Automatic kernel fusion and optimization
- **Distributed computation**: Better scaling across multiple devices

#### Detailed Performance Analysis

**Forward Pass Computation:**
```python
# Both frameworks perform identical operations:
# 1. Flatten: (64, 28, 28) → (64, 784)
# 2. Linear: (64, 784) @ (784, 1000) + (1000,) → (64, 1000)
# 3. Loss: softmax + cross_entropy → scalar

# Theoretical FLOPs (same for both):
# Matrix multiplication: 64 × 784 × 1000 = 50,176,000 FLOPs
# Bias addition: 64 × 1000 = 64,000 FLOPs
# Softmax + cross-entropy: ~64 × 1000 × 3 = 192,000 FLOPs
# Total: ~50.4 million FLOPs
```

### Part C: Scalable Implementation for 50,000 Classes

#### Challenge Analysis
```python
# Memory requirements for 50,000 classes:
# Weight matrix: 784 × 50,000 = 39,200,000 parameters
# FP32: 39.2M × 4 bytes = 156.8 MB just for final layer weights
# Logits: 64 × 50,000 = 3.2M values per batch
# This becomes computationally and memory intensive
```

#### Solution 1: Hierarchical Softmax

```python
# PyTorch Hierarchical Implementation
import math

class HierarchicalSoftmax(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.num_classes = num_classes
        # Use binary tree structure
        self.tree_depth = int(math.ceil(math.log2(num_classes)))
        
        # Create internal node classifiers
        self.internal_nodes = nn.ModuleList([
            nn.Linear(input_size, 2) for _ in range(num_classes - 1)
        ])
        
    def forward(self, x, target_path=None):
        # For training, use target path; for inference, traverse tree
        if target_path is not None:
            # Training: compute loss for path to target
            return self._compute_path_loss(x, target_path)
        else:
            # Inference: traverse tree to find most likely class
            return self._traverse_tree(x)
            
    def _compute_path_loss(self, x, target_paths):
        total_loss = 0
        for node_idx, target in zip(target_paths, [0, 1]):  # Simplified
            logits = self.internal_nodes[node_idx](x)
            loss = F.cross_entropy(logits, target)
            total_loss += loss
        return total_loss / len(target_paths)

# TensorFlow Hierarchical Implementation
class TensorFlowHierarchical(tf.keras.Model):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.tree_depth = int(math.ceil(math.log2(num_classes)))
        
        # Internal node classifiers
        self.internal_nodes = [
            tf.keras.layers.Dense(2) for _ in range(num_classes - 1)
        ]
        
    def call(self, x, target_path=None):
        if target_path is not None:
            return self._compute_path_loss(x, target_path)
        else:
            return self._traverse_tree(x)
```

#### Solution 2: Sampled Softmax

```python
# PyTorch Sampled Softmax
class SampledSoftmax(nn.Module):
    def __init__(self, input_size, num_classes, num_samples=1000):
        super().__init__()
        self.num_classes = num_classes
        self.num_samples = num_samples
        self.weights = nn.Parameter(torch.randn(num_classes, input_size))
        self.bias = nn.Parameter(torch.zeros(num_classes))
        
    def forward(self, x, targets=None):
        if self.training and targets is not None:
            # Sample negative classes for training
            negative_samples = torch.randint(
                0, self.num_classes, (x.size(0), self.num_samples)
            )
            
            # Include true targets in sample
            sampled_indices = torch.cat([targets.unsqueeze(1), negative_samples], dim=1)
            
            # Compute logits only for sampled classes
            sampled_weights = self.weights[sampled_indices]  # [batch, samples+1, input_size]
            sampled_bias = self.bias[sampled_indices]        # [batch, samples+1]
            
            # Batch matrix multiply
            logits = torch.bmm(sampled_weights, x.unsqueeze(-1)).squeeze(-1) + sampled_bias
            
            # First logit is always the true target
            target_labels = torch.zeros(x.size(0), dtype=torch.long)
            return F.cross_entropy(logits, target_labels)
        else:
            # Full computation for inference
            return F.linear(x, self.weights, self.bias)

# TensorFlow Sampled Softmax
class TensorFlowSampled(tf.keras.Model):
    def __init__(self, input_size, num_classes, num_samples=1000):
        super().__init__()
        self.num_classes = num_classes
        self.num_samples = num_samples
        self.weights = self.add_weight(
            shape=(num_classes, input_size),
            initializer='random_normal',
            trainable=True
        )
        self.bias = self.add_weight(
            shape=(num_classes,),
            initializer='zeros',
            trainable=True
        )
        
    def call(self, x, targets=None, training=None):
        if training and targets is not None:
            # Use TensorFlow's built-in sampled softmax
            return tf.nn.sampled_softmax_loss(
                weights=self.weights,
                biases=self.bias,
                labels=tf.expand_dims(targets, 1),
                inputs=x,
                num_sampled=self.num_samples,
                num_classes=self.num_classes
            )
        else:
            return tf.matmul(x, self.weights, transpose_b=True) + self.bias
```

#### Performance Comparison of Solutions

**Memory Reduction Analysis:**
```python
# Original: 784 × 50,000 = 39.2M parameters
# Hierarchical: 784 × 2 × 49,999 ≈ 78.4M parameters (worse!)
# Sampled Softmax: 784 × 50,000 = 39.2M parameters (same storage, less computation)

# Better Hierarchical approach:
# Group into √50,000 ≈ 224 groups of 224 classes each
# First level: 784 × 224 = 175,616 parameters
# Second level: 224 × (784 × 224) = 39.2M parameters (distributed)
# Computation: Much more efficient during training
```

**Computational Efficiency:**
- **Hierarchical**: O(log n) computation vs O(n)
- **Sampled**: O(k) where k << n during training
- **Trade-off**: Some accuracy loss for significant speedup

### Framework-Specific Optimizations

#### PyTorch Optimizations
```python
# Memory-efficient implementation
def optimize_pytorch_large_classes():
    # Use torch.jit for compilation
    model = torch.jit.script(HierarchicalSoftmax(784, 50000))
    
    # Enable mixed precision training
    scaler = torch.cuda.amp.GradScaler()
    
    # Use gradient checkpointing for memory
    model = torch.utils.checkpoint.checkpoint_sequential(model, segments=2)
    
    return model
```

#### TensorFlow Optimizations
```python
# XLA compilation and distribution
def optimize_tensorflow_large_classes():
    strategy = tf.distribute.MirroredStrategy()
    
    with strategy.scope():
        model = TensorFlowHierarchical(784, 50000)
        
        # Enable XLA compilation
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            experimental_jit_scope=True
        )
    
    return model
```

### Reference to Material:
This analysis extends the material's framework comparison and numerical stability concepts to large-scale scenarios, demonstrating how the basic softmax regression principles must be adapted for real-world applications with massive output vocabularies while maintaining the numerical stability principles discussed in the tutorial.