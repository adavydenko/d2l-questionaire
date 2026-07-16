# Read Write - Question 8

**Course:** Introduction to Deep Learning
**Level:** 3rd Year Computer Science

---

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
4. Cross-framework model exchange (PyTorch ↔ TensorFlow)

Provide the class structure and key methods with explanations.

**Correct Answer:**

```python
import torch
import json
import numpy as np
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

#
