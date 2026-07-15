# Question 10: Coding Exercise (Mixed Difficulty)

**Question Type:** Code Implementation and Debug  
**Difficulty Level:** Basic to Hard (Progressive)  
**Learning Objective:** Test practical implementation skills and deep understanding of model persistence workflows  
**Estimated Time:** 10 minutes

## Question:
You are given the following PyTorch code that has several deliberate bugs and missing implementations. Your task is to:

1. **Fix the bugs** in the existing code
2. **Complete the missing implementations** 
3. **Answer the prediction question** about program output
4. **Implement the advanced feature** described at the bottom

```python
import time
import torch
import torch.nn as nn
import torch.optim as optim
import os

class SimpleNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Bug 1: Model initialization
model = SimpleNN(10, 20)  # Missing output_size parameter
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Bug 2: Saving approach violates best practice
# (This line runs without error, but storing the whole model object
#  rather than only its state_dict is fragile across code changes
#  and Python versions — fix it to use the recommended pattern.)
torch.save(model, 'complete_model.pth')

# Bug 3: Incorrect loading approach  
loaded_model = torch.load('complete_model.pth')
print("Model loaded successfully")

# Missing Implementation 1: Save and load with verification
def save_model_safely(model, filepath):
    # TODO: Implement safe saving with verification
    pass

def load_model_safely(model_class, filepath, *args):
    # TODO: Implement safe loading with error handling
    pass

# Missing Implementation 2: Checkpoint system
def save_checkpoint(model, optimizer, epoch, loss, filepath):
    # TODO: Complete implementation
    pass

def load_checkpoint(filepath):
    # TODO: Complete implementation  
    pass

# Test the implementations
if __name__ == "__main__":
    # Create test data
    test_input = torch.randn(5, 10)
    
    # Bug 4: This will fail - predict why
    try:
        output1 = model(test_input)
        save_model_safely(model, 'safe_model.pth', 10, 20, 5)
        
        new_model = SimpleNN(10, 20, 5)
        new_model = load_model_safely(SimpleNN, 'safe_model.pth', 10, 20, 5)
        output2 = new_model(test_input)
        
        print(f"Outputs match: {torch.allclose(output1, output2)}")
    except Exception as e:
        print(f"Error occurred: {e}")
```

**Advanced Feature to Implement:**
Create a `ModelManager` class that can:
- Save multiple model versions
- Track model performance metrics
- Automatically keep only the best N models
- Provide rollback functionality

## Expected Answer:

### 1. Bug Fixes:

```python
# Fix Bug 1: Complete model initialization
model = SimpleNN(10, 20, 5)  # Added missing output_size=5

# Fix Bug 2: Save only state_dict (best practice)
# torch.save(model, ...) works but is fragile; state_dict is the recommended approach.
torch.save(model.state_dict(), 'model_params.pth')

# Fix Bug 3: Proper loading procedure
loaded_model = SimpleNN(10, 20, 5)  # Recreate architecture
loaded_model.load_state_dict(torch.load('model_params.pth'))
loaded_model.eval()  # Set to evaluation mode
print("Model loaded successfully")
```

### 2. Missing Implementations:

```python
def save_model_safely(model, filepath, *model_args):
    """Save model with verification and error handling"""
    try:
        # Save state dict together with architecture args so verification is generic
        torch.save({'state_dict': model.state_dict(), 'model_args': model_args}, filepath)
        
        # Verify by loading and comparing
        temp_model = type(model)(*model_args)
        temp_model.load_state_dict(torch.load(filepath)['state_dict'])
        print(f"Model saved and verified successfully at {filepath}")
        
    except Exception as e:
        print(f"Error saving model: {e}")
        if os.path.exists(filepath):
            os.remove(filepath)  # Clean up partial file
        raise

def load_model_safely(model_class, filepath, *args):
    """Load model with comprehensive error handling"""
    try:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        # Create model instance
        model = model_class(*args)
        
        # Load state dict (supports both plain state_dict and wrapped format)
        checkpoint = torch.load(filepath, map_location='cpu')  # CPU fallback
        state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
        model.load_state_dict(state_dict)
        model.eval()
        
        print(f"Model loaded successfully from {filepath}")
        return model
        
    except Exception as e:
        print(f"Error loading model: {e}")
        raise

def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """Save complete training checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'model_architecture': {
            'class_name': model.__class__.__name__,
            'input_size': model.fc1.in_features,
            'hidden_size': model.fc1.out_features,
            'output_size': model.fc2.out_features
        }
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: epoch {epoch}, loss {loss:.4f}")

def load_checkpoint(filepath):
    """Load complete training checkpoint"""
    checkpoint = torch.load(filepath, map_location='cpu')
    
    # Recreate model from saved architecture info
    arch = checkpoint['model_architecture']
    model = SimpleNN(arch['input_size'], arch['hidden_size'], arch['output_size'])
    
    # Load states
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Recreate optimizer (simplified - in practice, would need more info)
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return model, optimizer, checkpoint['epoch'], checkpoint['loss']
```

### 3. Program Output Prediction:

**Bug 4 Analysis:**
The original code will fail because:
1. `model = SimpleNN(10, 20)` missing the required `output_size` parameter
2. This will cause a `TypeError` during model instantiation
3. The error message will be: "SimpleNN.__init__() missing 1 required positional argument: 'output_size'"

### 4. Advanced Feature - ModelManager Class:

```python
class ModelManager:
    def __init__(self, base_dir='models', max_models=5):
        self.base_dir = base_dir
        self.max_models = max_models
        self.model_registry = {}  # Track model performance
        os.makedirs(base_dir, exist_ok=True)
    
    def save_model_version(self, model, version_name, metrics=None):
        """Save model version with performance tracking"""
        filepath = os.path.join(self.base_dir, f'{version_name}.pth')
        
        # Save model
        torch.save({
            'state_dict': model.state_dict(),
            'architecture': {
                'input_size': model.fc1.in_features,
                'hidden_size': model.fc1.out_features,
                'output_size': model.fc2.out_features
            },
            'metrics': metrics or {},
            'timestamp': time.time()
        }, filepath)
        
        # Update registry
        self.model_registry[version_name] = {
            'filepath': filepath,
            'metrics': metrics or {},
            'timestamp': time.time()
        }
        
        # Cleanup old models
        self._cleanup_old_models()
        print(f"Model version '{version_name}' saved with metrics: {metrics}")
    
    def load_model_version(self, version_name):
        """Load specific model version"""
        if version_name not in self.model_registry:
            raise ValueError(f"Model version '{version_name}' not found")
        
        filepath = self.model_registry[version_name]['filepath']
        checkpoint = torch.load(filepath)
        
        arch = checkpoint['architecture']
        model = SimpleNN(arch['input_size'], arch['hidden_size'], arch['output_size'])
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        
        return model
    
    def get_best_model(self, metric_name='accuracy'):
        """Get the best performing model based on specified metric"""
        if not self.model_registry:
            raise ValueError("No models in registry")
        
        best_version = max(
            self.model_registry.keys(),
            key=lambda v: self.model_registry[v]['metrics'].get(metric_name, 0)
        )
        return self.load_model_version(best_version)
    
    def _cleanup_old_models(self):
        """Keep only the best performing models"""
        if len(self.model_registry) <= self.max_models:
            return
        
        # Sort by performance (simplified - using accuracy)
        sorted_models = sorted(
            self.model_registry.items(),
            key=lambda x: x[1]['metrics'].get('accuracy', 0),
            reverse=True
        )
        
        # Remove worst performing models
        for version_name, info in sorted_models[self.max_models:]:
            os.remove(info['filepath'])
            del self.model_registry[version_name]
            print(f"Removed old model version: {version_name}")

# Usage example:
# manager = ModelManager(max_models=3)
# manager.save_model_version(model, 'v1.0', {'accuracy': 0.85, 'loss': 0.3})
# best_model = manager.get_best_model('accuracy')
```

## Detailed Explanation:

**Key Learning Points:**
1. **Proper Model Persistence**: Always save `state_dict()`, not the entire model
2. **Error Handling**: Implement comprehensive error checking for file operations
3. **Verification**: Always verify saved models can be loaded correctly
4. **Architecture Recovery**: Store sufficient information to recreate model architecture
5. **Production Readiness**: Include version management and performance tracking

## Related Concepts/Topics:
- Error handling in ML pipelines
- Model versioning strategies
- Production ML deployment
- Code debugging techniques
- Software engineering best practices

## Reference to Material:
Combines all chapter concepts in a practical implementation exercise that tests both understanding and application skills.