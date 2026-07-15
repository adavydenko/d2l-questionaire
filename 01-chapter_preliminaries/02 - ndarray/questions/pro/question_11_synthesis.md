# Question 11: Framework Integration and Migration Strategy

**Question Type:** Complex Design Problem
**Difficulty Level:** Hard
**Learning Objective:** Test ability to synthesize knowledge across frameworks and design integration solutions
**Estimated Time:** 10 minutes

> **Prerequisite note:** This question goes beyond Chapter 2 (NDArray basics). It requires familiarity with multiple ML frameworks, gradient handling, and production system design patterns covered in later chapters. Review Chapters on automatic differentiation, deep learning frameworks, and model training before attempting this question.

## Question

Your organization has multiple teams using different frameworks:
- **Computer Vision Team:** PyTorch models with complex custom layers
- **NLP Team:** JAX/Flax models optimized for TPUs
- **Recommendation Team:** TensorFlow models in production
- **Research Team:** Experiments across all frameworks

You need to design a unified data processing pipeline that can:
1. Load and preprocess data efficiently
2. Convert between framework tensor formats without performance loss
3. Enable model ensemble predictions across frameworks
4. Maintain numerical precision and reproducibility

**Design Challenge:**
Create a comprehensive technical design that addresses:

**A) Data Interchange Format:** What intermediate format would you use for tensors, and why?

**B) Conversion Strategy:** Design conversion functions that preserve numerical precision while minimizing memory overhead.

**C) Memory Management:** How would you handle the different memory models (mutable vs immutable) efficiently?

**D) Ensemble Architecture:** Design a system for combining predictions from models in different frameworks.

**E) Error Handling:** What potential issues could arise and how would you handle them?

## Sample Excellent Answer

**A) Data Interchange Format:**

**Recommended Format: NumPy arrays as the universal intermediary**

**Justification:**
```python
class UniversalTensor:
    def __init__(self, data, metadata=None):
        # Core data as NumPy array (universal compatibility)
        self.data = np.asarray(data)
        # Metadata for preserving framework-specific info
        self.metadata = metadata or {
            'dtype': str(self.data.dtype),
            'shape': self.data.shape,
            'source_framework': None,
            'requires_grad': False,  # For PyTorch compatibility
            'device': 'cpu'  # For GPU memory management
        }
        
    def to_pytorch(self):
        tensor = torch.from_numpy(self.data)
        if self.metadata.get('requires_grad'):
            tensor.requires_grad_(True)
        if self.metadata.get('device') != 'cpu':
            tensor = tensor.to(self.metadata['device'])
        return tensor
        
    def to_jax(self):
        return jnp.array(self.data)
        
    def to_tensorflow(self):
        return tf.constant(self.data)
```

**Why NumPy:**
- **Universal compatibility:** All frameworks can convert to/from NumPy
- **Memory efficiency:** Most frameworks can share memory with NumPy arrays
- **Mature ecosystem:** Existing tools for serialization, compression
- **CPU fallback:** Always available regardless of GPU setup

**B) Conversion Strategy:**

```python
class FrameworkConverter:
    def __init__(self):
        self.conversion_cache = {}  # LRU cache for repeated conversions
        
    def convert(self, tensor, target_framework, preserve_gradients=False):
        # Generate cache key
        cache_key = (id(tensor), target_framework, preserve_gradients)
        
        if cache_key in self.conversion_cache:
            return self.conversion_cache[cache_key]
            
        # Detect source framework
        source_framework = self._detect_framework(tensor)
        
        # Direct conversion if same framework
        if source_framework == target_framework:
            return tensor
            
        # Convert through NumPy intermediate
        numpy_array = self._to_numpy(tensor, source_framework)
        target_tensor = self._from_numpy(numpy_array, target_framework, 
                                        preserve_gradients)
        
        # Cache result (with size limits)
        if len(self.conversion_cache) < 1000:  # Prevent memory leaks
            self.conversion_cache[cache_key] = target_tensor
            
        return target_tensor
        
    def _to_numpy(self, tensor, framework):
        """Framework-specific conversion to NumPy with error handling"""
        try:
            if framework == 'pytorch':
                if tensor.requires_grad:
                    return tensor.detach().cpu().numpy()
                return tensor.cpu().numpy()
            elif framework == 'jax':
                return np.array(tensor)  # JAX arrays copy automatically
            elif framework == 'tensorflow':
                return tensor.numpy()
            else:
                raise ValueError(f"Unsupported framework: {framework}")
        except Exception as e:
            raise ConversionError(f"Failed to convert {framework} to NumPy: {e}")
            
    def _from_numpy(self, array, target_framework, preserve_gradients):
        """Convert NumPy to target framework"""
        if target_framework == 'pytorch':
            tensor = torch.from_numpy(array)
            if preserve_gradients:
                tensor.requires_grad_(True)
            return tensor
        elif target_framework == 'jax':
            return jnp.array(array)
        elif target_framework == 'tensorflow':
            if preserve_gradients:
                return tf.Variable(array)
            return tf.constant(array)
```

**Precision Preservation Strategy:**
```python
def verify_conversion_precision(original, converted, tolerance=1e-7):
    """Verify numerical precision is maintained across conversions"""
    orig_np = np.asarray(original)
    conv_np = np.asarray(converted) 
    
    if not np.allclose(orig_np, conv_np, atol=tolerance):
        max_diff = np.max(np.abs(orig_np - conv_np))
        raise PrecisionError(f"Conversion lost precision: max diff {max_diff}")
    
    return True
```

**C) Memory Management Strategy:**

```python
class MemoryEfficientConverter:
    def __init__(self, max_cache_size_gb=4.0):
        self.max_cache_size = max_cache_size_gb * 1e9
        self.current_cache_size = 0
        self.conversion_cache = OrderedDict()  # LRU ordering
        
    def smart_convert(self, tensor, target_framework):
        # Check if conversion shares memory (PyTorch <-> NumPy)
        if self._can_share_memory(tensor, target_framework):
            return self._zero_copy_convert(tensor, target_framework)
            
        # For immutable frameworks (JAX), use copy-on-write strategy
        if target_framework == 'jax':
            return self._cow_convert(tensor)
            
        # Standard conversion with memory management
        return self._managed_convert(tensor, target_framework)
        
    def _can_share_memory(self, tensor, target_framework):
        """Check if frameworks can share memory"""
        source = self._detect_framework(tensor)
        
        # PyTorch <-> NumPy can share memory on CPU only;
        # GPU tensors must be moved to CPU first (.cpu()) before sharing memory.
        if ((source == 'pytorch' and target_framework == 'numpy') or
            (source == 'numpy' and target_framework == 'pytorch')):
            return hasattr(tensor, 'is_cuda') and not tensor.is_cuda
            
        return False
        
    def _manage_cache_memory(self):
        """Evict old cache entries when memory limit reached"""
        while self.current_cache_size > self.max_cache_size:
            oldest_key = next(iter(self.conversion_cache))
            removed_tensor = self.conversion_cache.pop(oldest_key)
            self.current_cache_size -= self._tensor_size(removed_tensor)
```

**D) Ensemble Architecture:**

```python
class MultiFrameworkEnsemble:
    def __init__(self, models):
        """
        models: List of (model, framework, weight) tuples
        """
        self.models = models
        self.converter = FrameworkConverter()
        
    def predict(self, inputs, output_framework='numpy'):
        predictions = []
        weights = []
        
        for model, framework, weight in self.models:
            # Convert input to model's framework
            model_input = self.converter.convert(inputs, framework)
            
            # Get prediction in model's framework
            with self._framework_context(framework):
                pred = model(model_input)
                
            # Convert prediction to common format (NumPy)
            pred_numpy = self.converter.convert(pred, 'numpy')
            
            predictions.append(pred_numpy)
            weights.append(weight)
            
        # Weighted ensemble in NumPy
        ensemble_pred = np.average(predictions, weights=weights, axis=0)
        
        # Convert to desired output framework
        return self.converter.convert(ensemble_pred, output_framework)
        
    @contextmanager
    def _framework_context(self, framework):
        """Set appropriate context for each framework"""
        if framework == 'pytorch':
            with torch.no_grad():  # Inference mode
                yield
        elif framework == 'jax':
            # JAX inference doesn't need special context
            yield
        elif framework == 'tensorflow':
            # Could add tf.function context if needed
            yield
        else:
            yield
```

**E) Error Handling Strategy:**

**Potential Issues and Solutions:**

1. **Shape Mismatches:**
```python
class ShapeError(Exception):
    def __init__(self, expected, actual):
        self.expected = expected
        self.actual = actual
        super().__init__(f"Shape mismatch: expected {expected}, got {actual}")

def validate_tensor_compatibility(tensors):
    shapes = [t.shape for t in tensors]
    if len(set(shapes)) > 1:
        raise ShapeError(shapes[0], shapes)
```

2. **Device Mismatches (GPU/CPU):**
```python
def ensure_device_compatibility(tensors, target_device='cpu'):
    compatible_tensors = []
    for tensor in tensors:
        if hasattr(tensor, 'device') and str(tensor.device) != target_device:
            tensor = tensor.to(target_device)
        compatible_tensors.append(tensor)
    return compatible_tensors
```

3. **Precision Loss:**
```python
class PrecisionMonitor:
    def __init__(self, tolerance=1e-6):
        self.tolerance = tolerance
        self.conversion_errors = []
        
    def validate_conversion(self, original, converted, operation_id):
        precision_loss = self._compute_precision_loss(original, converted)
        
        if precision_loss > self.tolerance:
            error = PrecisionError(f"Operation {operation_id}: "
                                 f"precision loss {precision_loss}")
            self.conversion_errors.append(error)
            
        return precision_loss <= self.tolerance
```

4. **Memory Leaks:**
```python
def cleanup_unused_tensors():
    """Framework-specific cleanup"""
    # PyTorch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    # TensorFlow  
    tf.keras.backend.clear_session()
    
    # Python garbage collection
    import gc
    gc.collect()
```

**System Integration Example:**
```python
class UnifiedMLPipeline:
    def __init__(self):
        self.converter = FrameworkConverter()
        self.precision_monitor = PrecisionMonitor()
        self.ensemble = None
        
    def process_batch(self, data, models, output_format='numpy'):
        try:
            # Convert input data to universal format
            universal_data = UniversalTensor(data)
            
            # Run ensemble prediction
            ensemble = MultiFrameworkEnsemble(models)
            predictions = ensemble.predict(universal_data.data, output_format)
            
            # Validate precision
            self.precision_monitor.validate_conversion(
                universal_data.data, predictions, "ensemble_prediction"
            )
            
            return predictions
            
        except Exception as e:
            self._handle_error(e)
            raise
        finally:
            cleanup_unused_tensors()
            
    def _handle_error(self, error):
        # Log error with context
        logging.error(f"Pipeline error: {type(error).__name__}: {error}")
        
        # Framework-specific error recovery
        if isinstance(error, ConversionError):
            # Attempt alternative conversion path
            pass
        elif isinstance(error, PrecisionError):
            # Switch to higher precision mode
            pass
```

This design provides a robust, extensible foundation for multi-framework integration while handling the key challenges of tensor conversion, memory management, and error handling.

## Related Concepts
- Multi-framework machine learning systems
- Tensor interchange formats
- Memory management across frameworks
- Model ensemble techniques
- Error handling in distributed systems
- Performance optimization strategies