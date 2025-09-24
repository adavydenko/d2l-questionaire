# Question 7 - Application (Medium)

## **Question Type:** Multi-Framework Comparison
## **Difficulty Level:** Medium
## **Learning Objective:** Test ability to work with parameters across different deep learning frameworks
## **Estimated Time:** 12 minutes

---

## **Question:**
You are working in a research team that uses multiple deep learning frameworks (PyTorch, MXNet, and TensorFlow). You need to create a utility function that can extract and display parameter information from models trained in any of these frameworks.

**Your Task:** 
Create a framework-agnostic parameter analysis function that:
1. Identifies which framework the model belongs to
2. Extracts all parameter names and shapes
3. Calculates the total number of parameters
4. Returns results in a standardized format

**Input:** A trained model from any of the three frameworks
**Output:** A dictionary with parameter information

---

## **Solution:**

```python
import numpy as np

def analyze_model_parameters(model):
    """
    Framework-agnostic parameter analysis function
    
    Args:
        model: Trained model from PyTorch, MXNet, or TensorFlow
    
    Returns:
        dict: Standardized parameter information
    """
    
    result = {
        'framework': None,
        'parameters': [],
        'total_params': 0,
        'parameter_details': {}
    }
    
    # Detect framework and extract parameters
    try:
        # Try PyTorch first
        if hasattr(model, 'named_parameters'):
            result['framework'] = 'PyTorch'
            for name, param in model.named_parameters():
                param_info = {
                    'name': name,
                    'shape': tuple(param.shape),
                    'num_params': param.numel(),
                    'requires_grad': param.requires_grad
                }
                result['parameters'].append(param_info)
                result['total_params'] += param.numel()
            
        # Try MXNet
        elif hasattr(model, 'collect_params'):
            result['framework'] = 'MXNet'
            params = model.collect_params()
            for name, param in params.items():
                param_shape = param.shape
                num_params = np.prod(param_shape) if param_shape else 0
                param_info = {
                    'name': name,
                    'shape': param_shape,
                    'num_params': int(num_params),
                    'requires_grad': not param.grad_req == 'null'
                }
                result['parameters'].append(param_info)
                result['total_params'] += int(num_params)
        
        # Try TensorFlow/Keras
        elif hasattr(model, 'get_weights') or hasattr(model, 'trainable_variables'):
            result['framework'] = 'TensorFlow'
            
            if hasattr(model, 'trainable_variables'):
                # TensorFlow 2.x style
                for var in model.trainable_variables:
                    param_info = {
                        'name': var.name,
                        'shape': tuple(var.shape),
                        'num_params': np.prod(var.shape),
                        'requires_grad': var.trainable
                    }
                    result['parameters'].append(param_info)
                    result['total_params'] += np.prod(var.shape)
            else:
                # Keras style with get_weights
                weights = model.get_weights()
                for i, weight in enumerate(weights):
                    param_info = {
                        'name': f'layer_{i//2}_{"weight" if i%2==0 else "bias"}',
                        'shape': tuple(weight.shape),
                        'num_params': np.prod(weight.shape),
                        'requires_grad': True  # Assume trainable
                    }
                    result['parameters'].append(param_info)
                    result['total_params'] += np.prod(weight.shape)
        
        else:
            result['framework'] = 'Unknown'
            result['error'] = 'Framework not recognized'
    
    except Exception as e:
        result['error'] = str(e)
    
    # Create detailed summary
    if result['parameters']:
        result['parameter_details'] = {
            'num_layers': len(result['parameters']),
            'largest_layer': max(result['parameters'], key=lambda x: x['num_params']),
            'smallest_layer': min(result['parameters'], key=lambda x: x['num_params']),
            'trainable_params': sum(p['num_params'] for p in result['parameters'] if p['requires_grad'])
        }
    
    return result

def print_parameter_summary(model):
    \"\"\"Pretty print parameter analysis results\"\"\"
    
    analysis = analyze_model_parameters(model)
    
    print(f\"Framework: {analysis['framework']}\")
    print(f\"Total Parameters: {analysis['total_params']:,}\")
    
    if 'error' in analysis:
        print(f\"Error: {analysis['error']}\")
        return
    
    print(\"\\nParameter Breakdown:\")
    for param in analysis['parameters']:
        print(f\"  {param['name']}: {param['shape']} -> {param['num_params']:,} params\")
    
    if 'parameter_details' in analysis:
        details = analysis['parameter_details']
        print(f\"\\nSummary:\")
        print(f\"  Number of parameter tensors: {details['num_layers']}\")
        print(f\"  Largest layer: {details['largest_layer']['name']} ({details['largest_layer']['num_params']:,} params)\")
        print(f\"  Smallest layer: {details['smallest_layer']['name']} ({details['smallest_layer']['num_params']:,} params)\")
        print(f\"  Trainable parameters: {details['trainable_params']:,}\")

# Example usage:
# For PyTorch model:
# analysis = analyze_model_parameters(pytorch_model)

# For MXNet model:  
# analysis = analyze_model_parameters(mxnet_model)

# For TensorFlow model:
# analysis = analyze_model_parameters(tf_model)
```

## **Key Features of This Solution:**

1. **Framework Detection:** Uses duck typing to identify the framework based on available methods
2. **Standardized Output:** Returns consistent data structure regardless of input framework
3. **Error Handling:** Gracefully handles unsupported frameworks or errors
4. **Comprehensive Analysis:** Provides detailed statistics about the model parameters
5. **Pretty Printing:** Includes a helper function for readable output

## **Framework-Specific Adaptations:**

- **PyTorch:** Uses `named_parameters()` and `param.numel()`
- **MXNet:** Uses `collect_params()` and manual shape calculation
- **TensorFlow:** Uses `trainable_variables` or `get_weights()` depending on availability

## **Real-World Applications:**
- Model comparison across frameworks
- Parameter budget analysis
- Debugging model architectures
- Research collaboration tools

---

## **Related Concepts:**
- Cross-framework compatibility
- Parameter counting methodologies  
- Model introspection techniques
- Framework abstraction patterns