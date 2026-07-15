# Read/Write Chapter - Deep Learning Course Questions

> **INSTRUCTOR INDEX — NOT A GRADEABLE QUESTION**
> This file is a summary and index of all Read/Write chapter questions. It is not itself a question to be answered or graded. Individual gradeable questions are in the separate `read_write_question_NN.md` files.

## Overview
This document contains 9 comprehensive questions for the "Read/Write" chapter of a Deep Learning course, targeting 3rd year CS students with basic Python/PyTorch knowledge.

**Question Distribution:**
- 3 Foundational (Easy)
- 4 Application (Medium) 
- 2 Synthesis/Analysis (Hard)

---

## FOUNDATIONAL QUESTIONS (Easy)

### Question 1

**Question Type:** Multiple Choice  
**Difficulty Level:** Easy  
**Learning Objective:** Understand basic tensor saving and loading operations in PyTorch  
**Estimated Time:** 3 minutes  

**Question Text:**
Which PyTorch function is used to save a tensor to disk? Select exactly one option from the list below.

**Answer Options:**
A) `torch.save()`
B) `torch.dump()`
C) `torch.export()`
D) `torch.write()`

**Correct Answer:** A) `torch.save()`

**Detailed Explanation:**
`torch.save()` is the primary function in PyTorch for saving tensors, models, and other objects to disk. It uses Python's pickle protocol to serialize objects. The function can save individual tensors, model state dictionaries, entire models, or any other Python object. The saved files typically use the `.pt` or `.pth` extension by convention.

**Related Concepts:** tensor serialization, pickle protocol, file I/O, PyTorch basics

---

### Question 2

**Question Type:** Fill in the Blank  
**Difficulty Level:** Easy  
**Learning Objective:** Know the correct syntax for loading saved tensors  
**Estimated Time:** 2 minutes  

**Question Text:**
Complete the code to load a tensor that was previously saved to 'tensor.pt':

```python
import torch
loaded_tensor = torch.______(________)
```

**Correct Answer:** 
```python
loaded_tensor = torch.load('tensor.pt')
```

**Detailed Explanation:**
`torch.load()` is the complementary function to `torch.save()`. It deserializes objects that were saved using `torch.save()`. The function automatically handles the unpickling process and returns the original object. When loading tensors, it's important to ensure that the device (CPU/GPU) compatibility is maintained, which can be handled using the `map_location` parameter if needed.

**Related Concepts:** tensor deserialization, file loading, device mapping, PyTorch I/O operations

---

### Question 3

**Question Type:** True/False  
**Difficulty Level:** Easy  
**Learning Objective:** Understand the difference between saving model architecture and parameters  
**Estimated Time:** 2 minutes  

**Question Text:**
True or False: When you save a PyTorch model using `torch.save(model, 'model.pt')`, both the model architecture and its trained parameters are saved together.

**Correct Answer:** True

**Detailed Explanation:**
When saving an entire model object using `torch.save(model, 'model.pt')`, PyTorch saves both the model's architecture (class definition, layer structure) and its parameters (weights and biases). However, this approach has limitations: the model class must be available when loading, and it's less flexible for cross-framework compatibility. The preferred approach is usually to save only the state dictionary using `torch.save(model.state_dict(), 'model.pt')` and reconstruct the model separately.

**Related Concepts:** model serialization, state dictionary, model architecture, parameter storage

---

## APPLICATION QUESTIONS (Medium)

### Question 4

**Question Type:** Code Analysis  
**Difficulty Level:** Medium  
**Learning Objective:** Apply proper model saving and loading practices  
**Estimated Time:** 5 minutes  

**Question Text:**
Analyze the following code and identify what's wrong with this model saving/loading approach:

```python
import torch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 1)
    
    def forward(self, x):
        return self.linear(x)

# Training code (simplified)
model = MyModel()
# ... training happens here ...

# Saving
torch.save(model, 'my_model.pt')

# Loading in a different script
loaded_model = torch.load('my_model.pt')
```

**Correct Answer:** 
The main issues are:
1. The model class `MyModel` must be available when loading
2. No device handling for GPU/CPU compatibility
3. Missing error handling
4. Not using the recommended state_dict approach

**Detailed Explanation:**
This code has several problems:

1. **Class Dependency**: When loading the model, the `MyModel` class definition must be available in the namespace, or the loading will fail.

2. **Device Compatibility**: If the model was saved on GPU but loaded on a CPU-only machine (or vice versa), it will cause errors.

3. **Best Practice Violation**: It's generally better to save only the state dictionary and reconstruct the model architecture separately.

**Better Approach:**
```python
# Saving
torch.save(model.state_dict(), 'my_model.pt')

# Loading
model = MyModel()  # Reconstruct architecture
model.load_state_dict(torch.load('my_model.pt', map_location='cpu'))
```

**Related Concepts:** state dictionary, device mapping, model reconstruction, best practices

---

### Question 5

**Question Type:** Practical Implementation  
**Difficulty Level:** Medium  
**Learning Objective:** Implement robust tensor I/O with error handling and device management  
**Estimated Time:** 7 minutes  

**Question Text:**
Write a function `save_tensor_safely(tensor, filepath, device='cpu')` that:
1. Saves a tensor to the specified filepath
2. Handles potential file writing errors
3. Ensures the tensor is on the correct device before saving
4. Returns True if successful, False otherwise

**Correct Answer:**
```python
import torch
import os

def save_tensor_safely(tensor, filepath, device='cpu'):
    try:
        # Ensure tensor is on the correct device
        tensor = tensor.to(device)
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save the tensor
        torch.save(tensor, filepath)
        
        return True
        
    except Exception as e:
        print(f"Error saving tensor: {e}")
        return False
```

**Detailed Explanation:**
This function implements several important practices:

1. **Device Management**: Moves the tensor to the specified device before saving, ensuring consistency.

2. **Directory Creation**: Uses `os.makedirs()` with `exist_ok=True` to create the directory structure if it doesn't exist.

3. **Error Handling**: Wraps the save operation in a try-except block to catch file system errors, permission issues, or other exceptions.

4. **Return Value**: Provides feedback about the operation's success, enabling calling code to handle failures appropriately.

5. **Flexibility**: Allows specifying the target device, which is useful for standardizing saved tensors.

**Related Concepts:** exception handling, file system operations, device management, robust programming

---

### Question 6

**Question Type:** Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Understand checkpoint saving strategies for training  
**Estimated Time:** 4 minutes  

**Question Text:**
When saving training checkpoints that need to resume training later, which information should be included? Select **all** options that apply from the list below. Your answer must be a subset of {A, B, C, D, E, F}.

**Answer Options:**
A) Model state dictionary
B) Optimizer state dictionary  
C) Current epoch number
D) Training loss history
E) Learning rate scheduler state
F) Random number generator states (e.g., `torch.get_rng_state()`)

**Correct Answer:** A, B, C, E, F (all except D)

**Detailed Explanation:**
For complete training resumption, you need:

**Essential Components:**
- **Model state dictionary (A)**: Contains all learnable parameters
- **Optimizer state dictionary (B)**: Contains optimizer's internal state (momentum, running averages, etc.)
- **Current epoch number (C)**: To know where to resume training
- **Learning rate scheduler state (E)**: To maintain the correct learning rate schedule
- **Random number generator states (F)**: For reproducible data shuffling and dropout

**Optional Component:**
- **Training loss history (D)**: Useful for monitoring but not essential for resumption

**Example Checkpoint:**
```python
checkpoint = {
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'epoch': epoch,
    'scheduler_state_dict': scheduler.state_dict(),
    'rng_state': torch.get_rng_state()
}
torch.save(checkpoint, 'checkpoint.pt')
```

**Related Concepts:** checkpointing, training resumption, optimizer states, reproducibility

---

### Question 7

**Question Type:** Code Completion  
**Difficulty Level:** Medium  
**Learning Objective:** Implement cross-framework tensor conversion  
**Estimated Time:** 6 minutes  

**Question Text:**
Complete the function to convert between PyTorch tensors and NumPy arrays, handling both directions and maintaining data integrity:

```python
import torch
import numpy as np

def convert_tensor_numpy(data, target_format='torch', device='cpu'):
    """
    Convert between PyTorch tensors and NumPy arrays
    
    Args:
        data: Input tensor (torch.Tensor) or array (numpy.ndarray)
        target_format: 'torch' or 'numpy'
        device: Target device for PyTorch tensors
    
    Returns:
        Converted data in target format
    """
    # Your code here
```

**Correct Answer:**
```python
def convert_tensor_numpy(data, target_format='torch', device='cpu'):
    if target_format == 'torch':
        if isinstance(data, np.ndarray):
            # Convert NumPy to PyTorch
            return torch.from_numpy(data).to(device)
        elif isinstance(data, torch.Tensor):
            # Already PyTorch, just ensure correct device
            return data.to(device)
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")
    
    elif target_format == 'numpy':
        if isinstance(data, torch.Tensor):
            # Convert PyTorch to NumPy (move to CPU first)
            return data.cpu().numpy()
        elif isinstance(data, np.ndarray):
            # Already NumPy
            return data
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")
    
    else:
        raise ValueError(f"Unsupported target format: {target_format}")
```

**Detailed Explanation:**
This function handles bidirectional conversion between PyTorch and NumPy:

**Key Considerations:**
1. **Type Checking**: Verifies input data type before conversion
2. **Device Handling**: For PyTorch tensors, ensures they're on the correct device
3. **CPU Requirement**: NumPy arrays exist only on CPU, so PyTorch tensors must be moved to CPU before conversion
4. **Memory Sharing**: `torch.from_numpy()` creates tensors that share memory with the original NumPy array
5. **Error Handling**: Provides clear error messages for invalid inputs

**Related Concepts:** cross-framework compatibility, memory management, device handling, type checking

---

## SYNTHESIS/ANALYSIS QUESTIONS (Hard)

### Question 8

**Question Type:** Design Problem  
**Difficulty Level:** Hard  
**Learning Objective:** Design a comprehensive model versioning and compatibility system  
**Estimated Time:** 25 minutes  

**Scope note:** Advanced synthesis question drawing on material beyond this chapter (software versioning patterns, cross-framework interoperability, TensorFlow API). Sub-parts 1–3 are within reach of the d2l read/write chapter; sub-part 4 (PyTorch ↔ TensorFlow exchange) is **(optional bonus)** requiring knowledge of TensorFlow and framework-specific weight conventions not covered in this chapter. Intended as a project or take-home item rather than a timed exam question.

**Question Text:**
Design a model versioning system that can handle:
1. Backward compatibility with older model versions
2. Automatic architecture migration
3. Parameter mapping between different model sizes
4. Cross-framework model exchange (PyTorch ↔ TensorFlow) *(optional bonus)*

Provide the class structure and key methods with explanations.

**Correct Answer:**

```python
import torch
import json
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod

class ModelVersionManager:
    def __init__(self):
        self.version_registry = {}
        self.migration_rules = {}
    
    def register_version(self, version: str, model_class, migration_fn=None):
        """Register a model version with optional migration function"""
        self.version_registry[version] = {
            'model_class': model_class,
            'migration_fn': migration_fn
        }
    
    def save_versioned_model(self, model, filepath: str, version: str, metadata: Dict = None):
        """Save model with version information and metadata"""
        save_data = {
            'version': version,
            'state_dict': model.state_dict(),
            'model_config': model.get_config() if hasattr(model, 'get_config') else {},
            'metadata': metadata or {},
            'framework': 'pytorch'
        }
        torch.save(save_data, filepath)
    
    def load_versioned_model(self, filepath: str, target_version: str = None):
        """Load model with automatic version migration if needed"""
        data = torch.load(filepath, map_location='cpu')
        source_version = data['version']
        
        if target_version and source_version != target_version:
            # Perform migration
            data = self._migrate_model(data, source_version, target_version)
        
        # Reconstruct model
        model_info = self.version_registry[data['version']]
        model = model_info['model_class'](**data['model_config'])
        model.load_state_dict(data['state_dict'])
        
        return model, data['metadata']
    
    def _migrate_model(self, data: Dict, from_version: str, to_version: str):
        """Migrate model data between versions"""
        migration_key = f"{from_version}→{to_version}"
        if migration_key in self.migration_rules:
            return self.migration_rules[migration_key](data)
        else:
            raise ValueError(f"No migration path from {from_version} to {to_version}")

class CrossFrameworkConverter:
    @staticmethod
    def pytorch_to_tensorflow(pytorch_model, tf_model_builder):
        """Convert PyTorch model to TensorFlow format"""
        # Extract parameters
        params = {}
        for name, param in pytorch_model.named_parameters():
            # Handle parameter name mapping and shape conversion
            tf_name = CrossFrameworkConverter._map_parameter_name(name, 'pt_to_tf')
            tf_param = CrossFrameworkConverter._convert_parameter_format(
                param.detach().numpy(), 'pt_to_tf'
            )
            params[tf_name] = tf_param
        
        # Build TensorFlow model and set parameters
        tf_model = tf_model_builder()
        CrossFrameworkConverter._set_tf_parameters(tf_model, params)
        return tf_model
    
    @staticmethod
    def _map_parameter_name(name: str, direction: str) -> str:
        """Map parameter names between frameworks"""
        mapping = {
            'pt_to_tf': {
                'weight': 'kernel',
                'bias': 'bias'
            },
            'tf_to_pt': {
                'kernel': 'weight',
                'bias': 'bias'
            }
        }
        
        for old, new in mapping[direction].items():
            name = name.replace(old, new)
        return name
    
    @staticmethod
    def _convert_parameter_format(param: np.ndarray, direction: str) -> np.ndarray:
        """Convert parameter shapes between frameworks"""
        # Handle different weight matrix conventions
        if direction == 'pt_to_tf' and param.ndim == 2:
            return param.T  # PyTorch: (out, in), TensorFlow: (in, out)
        return param
```

**Detailed Explanation:**

**Design Components:**

1. **Version Registry**: Maintains mapping between version identifiers and model classes
2. **Migration System**: Handles automatic parameter mapping and architecture changes
3. **Metadata Storage**: Preserves training information, hyperparameters, and version history
4. **Cross-Framework Support**: Handles parameter name mapping and format conversion

**Key Features:**
- **Backward Compatibility**: Older models can be loaded and migrated to newer versions
- **Framework Agnostic**: Supports conversion between PyTorch and TensorFlow
- **Extensible**: New versions and migration rules can be easily added
- **Robust Error Handling**: Clear error messages for unsupported migrations

**Related Concepts:** software versioning, model lifecycle management, framework interoperability, software architecture patterns

---

### Question 9

**Question Type:** Critical Analysis  
**Difficulty Level:** Hard  
**Learning Objective:** Analyze and optimize large-scale model I/O performance  
**Estimated Time:** 35 minutes  

**Scope note:** Advanced synthesis question drawing on material beyond this chapter (production MLOps, distributed systems, hardware-aware I/O tuning, LLM-scale engineering). It assumes familiarity with concurrent I/O, compression algorithms, network topology, and large-scale checkpoint management — topics not covered in the introductory d2l read/write chapter. Intended as bonus or project work rather than a timed exam item.

**Question Text:**
You're working with a large language model (10B parameters) that needs to be:
1. Saved frequently during training (every 1000 steps)
2. Loaded quickly for inference in a production environment
3. Shared across multiple machines with varying storage capabilities
4. Stored efficiently to minimize disk usage

Analyze the trade-offs and design an optimized I/O strategy. Consider:
- Memory usage during save/load operations
- Disk space requirements
- Network transfer efficiency
- Parallelization opportunities
- Hardware constraints (SSD vs HDD, network bandwidth)

**Correct Answer:**

**Comprehensive I/O Strategy Analysis:**

**1. Chunked Saving Strategy**
```python
class OptimizedModelIO:
    def __init__(self, chunk_size_mb=512):
        self.chunk_size = chunk_size_mb * 1024 * 1024  # Convert to bytes
        
    def save_model_chunked(self, model, base_path, compression=True):
        """Save large model in chunks to manage memory usage"""
        state_dict = model.state_dict()
        
        # Group parameters by size for optimal chunking
        param_groups = self._group_parameters_by_size(state_dict)
        
        metadata = {
            'total_chunks': len(param_groups),
            'parameter_shapes': {k: v.shape for k, v in state_dict.items()},
            'chunk_mapping': {},
            'compression_used': compression
        }
        
        for i, (chunk_params, chunk_size) in enumerate(param_groups):
            chunk_data = {k: state_dict[k] for k in chunk_params}
            
            if compression:
                chunk_data = self._compress_chunk(chunk_data)
            
            chunk_path = f"{base_path}_chunk_{i}.pt"
            torch.save(chunk_data, chunk_path)
            
            metadata['chunk_mapping'][i] = {
                'path': chunk_path,
                'parameters': chunk_params,
                'size_mb': chunk_size / (1024 * 1024)
            }
        
        # Save metadata
        with open(f"{base_path}_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def load_model_parallel(self, base_path, model, num_workers=4):
        """Load model chunks in parallel"""
        from concurrent.futures import ThreadPoolExecutor
        
        # Load metadata
        with open(f"{base_path}_metadata.json", 'r') as f:
            metadata = json.load(f)
        
        # Initialize model with correct shapes
        state_dict = {}
        
        def load_chunk(chunk_id):
            chunk_info = metadata['chunk_mapping'][str(chunk_id)]
            chunk_data = torch.load(chunk_info['path'], map_location='cpu')
            
            if metadata['compression_used']:
                chunk_data = self._decompress_chunk(chunk_data)
            
            return chunk_data
        
        # Load chunks in parallel
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            chunk_futures = {
                executor.submit(load_chunk, chunk_id): chunk_id 
                for chunk_id in range(metadata['total_chunks'])
            }
            
            for future in chunk_futures:
                chunk_data = future.result()
                state_dict.update(chunk_data)
        
        model.load_state_dict(state_dict)
        return model
```

**2. Trade-off Analysis:**

**Memory Management:**
- **Problem**: Loading 10B parameters (~40GB in FP32) can exceed system RAM
- **Solution**: Stream parameters directly to model without holding full state_dict
- **Implementation**: Load and assign parameters in chunks, clearing each chunk after assignment

**Storage Efficiency:**
- **Compression**: Use lossless compression (saves 20-40% space) with acceptable CPU overhead
- **Precision**: Store in FP16 for non-critical checkpoints (50% space reduction)
- **Deduplication**: Share identical parameter blocks across models

**Network Transfer Optimization:**
```python
def distributed_save_strategy(self, model, network_bandwidth_mbps=1000):
    """Optimize saving strategy based on network conditions"""
    
    # Calculate transfer time vs compression time trade-off
    model_size_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**3)
    
    if network_bandwidth_mbps < 100:  # Slow network
        # High compression, accept longer save time
        return self.save_with_high_compression(model)
    elif network_bandwidth_mbps > 1000:  # Fast network
        # Light compression, prioritize save speed
        return self.save_with_light_compression(model)
    else:
        # Balanced approach
        return self.save_with_balanced_compression(model)
```

**3. Hardware-Aware Optimization:**

**SSD vs HDD Strategy:**
- **SSD**: Use parallel I/O, smaller chunks for better random access
- **HDD**: Use sequential writes, larger chunks to minimize seek time

**Production Inference Optimization:**
```python
class InferenceModelLoader:
    def __init__(self):
        self.model_cache = {}  # LRU cache for frequently used models
        
    def lazy_load_strategy(self, model_path, required_layers=None):
        """Load only required model components for inference"""
        if required_layers:
            # Load only specific layers for tasks like feature extraction
            return self._load_partial_model(model_path, required_layers)
        else:
            return self._load_full_model_optimized(model_path)
    
    def _load_partial_model(self, model_path, required_layers):
        """Load only specified layers to reduce memory footprint"""
        metadata = self._load_metadata(model_path)
        
        # Identify chunks containing required layers
        required_chunks = set()
        for layer in required_layers:
            for chunk_id, chunk_info in metadata['chunk_mapping'].items():
                if any(layer in param for param in chunk_info['parameters']):
                    required_chunks.add(chunk_id)
        
        # Load only required chunks
        partial_state_dict = {}
        for chunk_id in required_chunks:
            chunk_data = self._load_chunk(model_path, chunk_id)
            partial_state_dict.update(chunk_data)
        
        return self._build_partial_model(partial_state_dict, required_layers)
```

**4. Recommendation Summary:**

**For Training Checkpoints:**
- Use chunked saving with moderate compression
- Implement async I/O to avoid blocking training
- Keep last N checkpoints, archive older ones with higher compression

**For Production Deployment:**
- Pre-load model components into memory-mapped files
- Use model sharding across multiple GPUs
- Implement lazy loading for large models

**For Network Transfer:**
- Use differential compression (only save changed parameters)
- Implement resume capability for interrupted transfers
- Compress metadata separately from parameters

**Related Concepts:** system optimization, distributed computing, memory management, I/O performance, production deployment strategies

---

## Summary

These questions comprehensively cover the Read/Write chapter topics across three difficulty levels:

**Foundational (Easy):** Basic syntax and concepts
**Application (Medium):** Practical implementation and best practices  
**Synthesis/Analysis (Hard):** Complex system design and optimization

The questions progress from simple function usage to sophisticated production-level considerations, preparing students for real-world deep learning applications.