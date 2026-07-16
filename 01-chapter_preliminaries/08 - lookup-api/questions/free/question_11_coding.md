# Question 11 - Coding Exercise

**Difficulty Level:** Medium to Hard  
**Question Type:** Code Implementation  
**Learning Objective:** Apply documentation exploration techniques in practical code  
**Estimated Time:** 8 minutes

## Question

Implement a Python function called `explore_module` that takes a module as input and returns a structured analysis of its contents. Your function should:

1. Separate public functions from private/internal ones
2. Identify classes vs functions
3. Group related functions by common prefixes
4. Return results in a structured format

Include error handling and demonstrate usage with `torch.nn.functional`.

## Expected Solution

```python
import inspect
from collections import defaultdict
from typing import Dict, List, Any

def explore_module(module) -> Dict[str, Any]:
    """
    Systematically explore a Python module and categorize its contents.
    
    Args:
        module: Python module object to explore
        
    Returns:
        Dictionary with categorized module contents
    """
    try:
        # Get all attributes using dir()
        all_attributes = dir(module)
        
        # Initialize result structure
        result = {
            'module_name': getattr(module, '__name__', 'Unknown'),
            'public_functions': [],
            'public_classes': [],
            'private_items': [],
            'function_groups': defaultdict(list),
            'total_count': len(all_attributes)
        }
        
        for attr_name in all_attributes:
            try:
                attr_obj = getattr(module, attr_name)
                
                # Skip private/internal items (__ and _)
                if attr_name.startswith('__') or attr_name.startswith('_'):
                    result['private_items'].append(attr_name)
                    continue
                
                # Identify classes vs functions
                if inspect.isclass(attr_obj):
                    result['public_classes'].append({
                        'name': attr_name,
                        'type': 'class',
                        'doc': (getattr(attr_obj, '__doc__', None) or 'No documentation')[:100]
                    })
                elif inspect.isfunction(attr_obj) or callable(attr_obj):
                    result['public_functions'].append({
                        'name': attr_name,
                        'type': 'function',
                        'doc': (getattr(attr_obj, '__doc__', None) or 'No documentation')[:100]
                    })
                    
                    # Group by common prefixes
                    prefix = attr_name.split('_')[0] if '_' in attr_name else 'misc'
                    result['function_groups'][prefix].append(attr_name)
                    
            except (AttributeError, ImportError) as e:
                # Handle cases where attribute can't be accessed
                result['private_items'].append(f"{attr_name} (error: {str(e)})")
                
        # Convert defaultdict to regular dict
        result['function_groups'] = dict(result['function_groups'])
        
        return result
        
    except Exception as e:
        return {'error': f"Failed to explore module: {str(e)}"}

# Demonstration usage
if __name__ == "__main__":
    import torch
    import torch.nn.functional as F
    
    # Explore torch.nn.functional
    analysis = explore_module(F)
    
    print(f"Module: {analysis['module_name']}")
    print(f"Total attributes: {analysis['total_count']}")
    print(f"Public functions: {len(analysis['public_functions'])}")
    print(f"Public classes: {len(analysis['public_classes'])}")
    print(f"Private/internal items: {len(analysis['private_items'])}")
    
    print("\nFunction groups:")
    for group, functions in analysis['function_groups'].items():
        print(f"  {group}: {len(functions)} functions")
        if len(functions) <= 5:
            print(f"    {', '.join(functions)}")
        else:
            print(f"    {', '.join(functions[:3])}, ... (+{len(functions)-3} more)")
    
    print("\nSample public functions:")
    for func in analysis['public_functions'][:3]:
        print(f"  {func['name']}: {func['doc'][:50]}...")
```

## Expected Output Sample
```
Module: torch.nn.functional
Total attributes: 200+
Public functions: 130+
Public classes: 5+
Private/internal items: 30+

Function groups:
  misc: 40+ functions
  adaptive: 9 functions
  conv: 4 functions
  max: 9 functions
  ...
```

Note: Exact counts depend on the PyTorch version. Functions without underscores (e.g., `relu`, `dropout`, `conv1d`) fall into the `misc` group because the prefix-splitting logic only activates when `_` appears in the name.

## Evaluation Criteria

**Full Credit (100%):**
- Correct use of `dir()` and `getattr()`
- Proper classification of functions vs classes
- Effective grouping strategy
- Comprehensive error handling
- Clean, documented code

**Partial Credit (70-90%):**
- Basic functionality works
- Some classification issues
- Limited error handling
- Less sophisticated grouping

**Minimal Credit (50-70%):**
- Basic `dir()` usage
- Simple output format
- Minimal error handling

## Related Concepts
- Python introspection
- Module analysis
- Error handling
- Data structures
- Code organization

## Real-world Application
This type of module exploration is useful for API analysis, documentation generation, and understanding large codebases systematically.