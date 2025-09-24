# Question 16: Coding Exercise - Interactive API Explorer

## **Difficulty Level:** Medium-Hard
## **Learning Objective:** Build a tool that automates API exploration using the techniques from the chapter
## **Topic:** API Exploration Tool Development

## **Question:**
Create an interactive API exploration tool that helps other students discover and understand deep learning framework functions. Your tool should implement the exploration techniques from the chapter in an automated, user-friendly way.

**Requirements:**
Your `APIExplorer` class should provide methods that:

1. **Smart Discovery**: Find functions in a module based on keywords or patterns
2. **Comparative Help**: Show documentation for the same function across multiple frameworks
3. **Interactive Testing**: Allow users to test functions with sample inputs safely
4. **Learning Path**: Suggest related functions to explore next

**Starter Code:**
```python
class APIExplorer:
    def __init__(self, frameworks=None):
        """
        Initialize with a list of framework modules to explore
        Default: ['torch', 'tensorflow', 'jax.numpy']
        """
        # TODO: Implement initialization
        pass
    
    def smart_find(self, keyword, framework=None):
        """
        Find functions containing keyword in their name
        If framework is None, search all loaded frameworks
        Return: dict with framework names as keys, function lists as values
        """
        # TODO: Implement using dir() to find matching functions
        pass
    
    def compare_help(self, function_name):
        """
        Show help documentation for the same function across all frameworks
        Return: dict with framework names and their help text
        """
        # TODO: Implement using help() for cross-framework comparison
        pass
    
    def safe_test(self, framework_name, function_name, *args, **kwargs):
        """
        Safely test a function with provided arguments
        Should handle errors gracefully and return results
        """
        # TODO: Implement safe function testing
        pass
    
    def suggest_related(self, function_name, framework_name):
        """
        Suggest related functions based on naming patterns
        E.g., if given 'ones', suggest 'zeros', 'empty', 'full'
        """
        # TODO: Implement using dir() and pattern matching
        pass
    
    def interactive_session(self):
        """
        Run an interactive exploration session
        Allow user to explore functions step by step
        """
        # TODO: Implement interactive loop
        pass

# Example usage that should work:
# explorer = APIExplorer()
# results = explorer.smart_find('ones')
# help_info = explorer.compare_help('ones')
# test_result = explorer.safe_test('torch', 'ones', 2, 3)
# related = explorer.suggest_related('ones', 'torch')
# explorer.interactive_session()
```

**Your Tasks:**
1. Complete all method implementations using API exploration techniques
2. Add proper error handling and user-friendly output formatting
3. Include at least one advanced feature (your choice)
4. Demonstrate your tool with examples

## **Sample Solution:**

```python
import importlib
import io
import sys
from contextlib import redirect_stdout
import re

class APIExplorer:
    def __init__(self, frameworks=None):
        """
        Initialize with a list of framework modules to explore
        Default: ['torch', 'tensorflow', 'jax.numpy']
        """
        if frameworks is None:
            frameworks = ['torch', 'tensorflow', 'jax.numpy']
        
        self.frameworks = {}
        self.framework_names = []
        
        # Try to import each framework
        for fw_name in frameworks:
            try:
                if '.' in fw_name:
                    # Handle nested imports like jax.numpy
                    main_module, sub_module = fw_name.split('.', 1)
                    main = importlib.import_module(main_module)
                    module = getattr(main, sub_module)
                else:
                    module = importlib.import_module(fw_name)
                
                self.frameworks[fw_name] = module
                self.framework_names.append(fw_name)
                print(f"✓ Loaded {fw_name}")
            except ImportError:
                print(f"✗ Could not load {fw_name}")
        
        print(f"\nReady to explore {len(self.frameworks)} frameworks!\n")
    
    def smart_find(self, keyword, framework=None):
        """
        Find functions containing keyword in their name
        If framework is None, search all loaded frameworks
        Return: dict with framework names as keys, function lists as values
        """
        results = {}
        
        frameworks_to_search = [framework] if framework else self.framework_names
        
        for fw_name in frameworks_to_search:
            if fw_name not in self.frameworks:
                continue
                
            module = self.frameworks[fw_name]
            
            # Use dir() to get all available names
            all_names = dir(module)
            
            # Filter for functions containing the keyword
            matching_functions = [
                name for name in all_names 
                if keyword.lower() in name.lower() 
                and not name.startswith('_')  # Skip private functions
                and callable(getattr(module, name, None))
            ]
            
            results[fw_name] = matching_functions
        
        # Pretty print results
        print(f"\n=== Functions containing '{keyword}' ===")
        for fw_name, functions in results.items():
            print(f"\n{fw_name}: {len(functions)} functions found")
            if functions:
                for func in sorted(functions)[:10]:  # Show first 10
                    print(f"  - {func}")
                if len(functions) > 10:
                    print(f"  ... and {len(functions) - 10} more")
            else:
                print("  No matching functions found")
        
        return results
    
    def compare_help(self, function_name):
        """
        Show help documentation for the same function across all frameworks
        Return: dict with framework names and their help text
        """
        help_info = {}
        
        print(f"\n=== Comparing help for '{function_name}' ===")
        
        for fw_name, module in self.frameworks.items():
            try:
                # Check if function exists
                if hasattr(module, function_name):
                    func = getattr(module, function_name)
                    
                    # Capture help output
                    help_capture = io.StringIO()
                    with redirect_stdout(help_capture):
                        help(func)
                    
                    help_text = help_capture.getvalue()
                    help_info[fw_name] = help_text
                    
                    # Show abbreviated version
                    print(f"\n--- {fw_name}.{function_name} ---")
                    lines = help_text.split('\n')
                    for line in lines[:5]:  # Show first 5 lines
                        print(line)
                    if len(lines) > 5:
                        print("... (use get_full_help() for complete documentation)")
                else:
                    help_info[fw_name] = f"Function '{function_name}' not found"
                    print(f"\n--- {fw_name} ---")
                    print(f"Function '{function_name}' not available")
                    
            except Exception as e:
                help_info[fw_name] = f"Error accessing help: {e}"
                print(f"\n--- {fw_name} ---")
                print(f"Error: {e}")
        
        return help_info
    
    def safe_test(self, framework_name, function_name, *args, **kwargs):
        """
        Safely test a function with provided arguments
        Should handle errors gracefully and return results
        """
        if framework_name not in self.frameworks:
            return {"error": f"Framework '{framework_name}' not loaded"}
        
        module = self.frameworks[framework_name]
        
        if not hasattr(module, function_name):
            return {"error": f"Function '{function_name}' not found in {framework_name}"}
        
        try:
            func = getattr(module, function_name)
            result = func(*args, **kwargs)
            
            # Format result for display
            result_info = {
                "success": True,
                "result": result,
                "result_type": type(result).__name__,
                "result_str": str(result)[:200] + "..." if len(str(result)) > 200 else str(result)
            }
            
            # Add shape info if it's a tensor/array
            if hasattr(result, 'shape'):
                result_info["shape"] = result.shape
            if hasattr(result, 'dtype'):
                result_info["dtype"] = result.dtype
            
            print(f"\n=== Test Result: {framework_name}.{function_name} ===")
            print(f"Call: {framework_name}.{function_name}({args}, {kwargs})")
            print(f"Result type: {result_info['result_type']}")
            if 'shape' in result_info:
                print(f"Shape: {result_info['shape']}")
            if 'dtype' in result_info:
                print(f"Dtype: {result_info['dtype']}")
            print(f"Value: {result_info['result_str']}")
            
            return result_info
            
        except Exception as e:
            error_info = {
                "success": False,
                "error": str(e),
                "error_type": type(e).__name__
            }
            
            print(f"\n=== Test Error: {framework_name}.{function_name} ===")
            print(f"Call: {framework_name}.{function_name}({args}, {kwargs})")
            print(f"Error: {error_info['error']}")
            
            return error_info
    
    def suggest_related(self, function_name, framework_name):
        """
        Suggest related functions based on naming patterns
        E.g., if given 'ones', suggest 'zeros', 'empty', 'full'
        """
        if framework_name not in self.frameworks:
            return []
        
        module = self.frameworks[framework_name]
        all_functions = [
            name for name in dir(module) 
            if not name.startswith('_') and callable(getattr(module, name, None))
        ]
        
        suggestions = set()
        
        # Pattern-based suggestions
        patterns = {
            'ones': ['zeros', 'empty', 'full', 'eye', 'rand', 'randn'],
            'zeros': ['ones', 'empty', 'full', 'eye'],
            'rand': ['randn', 'randint', 'ones', 'zeros'],
            'conv': ['pool', 'batch', 'dropout', 'linear'],
            'linear': ['conv', 'relu', 'sigmoid', 'dropout']
        }
        
        # Add direct pattern matches
        for pattern, related in patterns.items():
            if pattern in function_name.lower():
                suggestions.update(related)
        
        # Find functions with similar prefixes
        prefix = function_name.split('_')[0] if '_' in function_name else function_name[:4]
        prefix_matches = [name for name in all_functions if name.startswith(prefix) and name != function_name]
        suggestions.update(prefix_matches[:5])  # Limit to 5
        
        # Find functions with similar suffixes
        if '_' in function_name:
            suffix = '_' + function_name.split('_')[-1]
            suffix_matches = [name for name in all_functions if name.endswith(suffix) and name != function_name]
            suggestions.update(suffix_matches[:5])  # Limit to 5
        
        # Filter to only existing functions
        valid_suggestions = [name for name in suggestions if name in all_functions]
        
        print(f"\n=== Suggestions related to '{function_name}' in {framework_name} ===")
        for suggestion in sorted(valid_suggestions)[:10]:  # Show top 10
            print(f"  - {suggestion}")
        
        return valid_suggestions
    
    def interactive_session(self):
        """
        Run an interactive exploration session
        Allow user to explore functions step by step
        """
        print("\n=== Interactive API Explorer ===")
        print("Available commands:")
        print("  find <keyword>        - Find functions containing keyword")
        print("  help <function>       - Compare help across frameworks")
        print("  test <fw> <func> <args> - Test a function")
        print("  related <func> <fw>   - Find related functions")
        print("  frameworks           - List loaded frameworks")
        print("  quit                 - Exit explorer")
        print()
        
        while True:
            try:
                command = input("Explorer> ").strip()
                
                if not command:
                    continue
                    
                parts = command.split()
                cmd = parts[0].lower()
                
                if cmd == 'quit':
                    print("Happy exploring!")
                    break
                elif cmd == 'find' and len(parts) > 1:
                    keyword = parts[1]
                    self.smart_find(keyword)
                elif cmd == 'help' and len(parts) > 1:
                    function_name = parts[1]
                    self.compare_help(function_name)
                elif cmd == 'test' and len(parts) >= 3:
                    fw_name = parts[1]
                    func_name = parts[2]
                    # Simple argument parsing (for demo purposes)
                    args = []
                    for arg in parts[3:]:
                        try:
                            # Try to convert to number
                            args.append(int(arg))
                        except ValueError:
                            try:
                                args.append(float(arg))
                            except ValueError:
                                args.append(arg)
                    self.safe_test(fw_name, func_name, *args)
                elif cmd == 'related' and len(parts) > 2:
                    func_name = parts[1]
                    fw_name = parts[2]
                    self.suggest_related(func_name, fw_name)
                elif cmd == 'frameworks':
                    print(f"Loaded frameworks: {list(self.frameworks.keys())}")
                else:
                    print("Invalid command. Type a valid command or 'quit' to exit.")
                    
            except KeyboardInterrupt:
                print("\nExiting explorer...")
                break
            except Exception as e:
                print(f"Error: {e}")

# Demonstration
if __name__ == "__main__":
    # Create explorer instance
    explorer = APIExplorer()
    
    print("\n=== DEMONSTRATION ===")
    
    # Demo 1: Smart find
    print("\n1. Finding functions with 'ones' in the name:")
    results = explorer.smart_find('ones')
    
    # Demo 2: Compare help
    print("\n2. Comparing help documentation:")
    help_info = explorer.compare_help('ones')
    
    # Demo 3: Safe testing
    print("\n3. Safe function testing:")
    test_result = explorer.safe_test('torch', 'ones', 2, 3)
    
    # Demo 4: Related suggestions
    print("\n4. Finding related functions:")
    related = explorer.suggest_related('ones', 'torch')
    
    # Demo 5: Interactive session (commented out for automated testing)
    # print("\n5. Starting interactive session (uncomment to try):")
    # explorer.interactive_session()
```

## **Advanced Features Implemented:**

1. **Smart Import Handling**: Automatically detects which frameworks are available
2. **Error-Safe Testing**: Handles function calls gracefully with detailed error reporting
3. **Pattern-Based Suggestions**: Uses intelligent patterns to suggest related functions
4. **Interactive Mode**: Full command-line interface for exploration
5. **Result Formatting**: Pretty-prints results with relevant metadata

## **Key Learning Demonstrations:**

1. **Systematic use of `dir()`**: For discovering available functions
2. **Automated `help()` usage**: Programmatically captures and compares documentation
3. **Safe function calling**: Handles errors when testing unknown functions
4. **Cross-framework comparison**: Shows differences and similarities between frameworks
5. **Interactive exploration**: Mimics manual exploration process

## **Usage Examples:**

```python
# Initialize explorer
explorer = APIExplorer(['torch', 'tensorflow'])

# Find tensor creation functions
results = explorer.smart_find('tensor')

# Compare documentation for 'ones' function
help_comparison = explorer.compare_help('ones')

# Test PyTorch ones function
test_result = explorer.safe_test('torch', 'ones', 3, 4, dtype='float32')

# Get related function suggestions
related_funcs = explorer.suggest_related('ones', 'torch')

# Start interactive exploration
explorer.interactive_session()
```

## **Assessment Criteria:**
- **Correctness**: All methods work as specified
- **API Integration**: Proper use of `dir()`, `help()`, and function calling
- **Error Handling**: Graceful handling of missing functions/frameworks
- **User Experience**: Clear, helpful output formatting
- **Code Quality**: Well-structured, documented code
- **Innovation**: Additional features beyond requirements

## **Common Challenges Students Face:**
- Capturing `help()` output programmatically
- Handling dynamic imports for different frameworks
- Safe function calling with unknown parameters
- Creating user-friendly output from raw API data

## **Reference:** Chapter 2.7 Documentation - Advanced application of all exploration concepts

## **Estimated Time to Complete:** 35-40 minutes

## **Related Concepts:**
- Tool development using API exploration
- Cross-framework compatibility
- Interactive programming interfaces
- Educational software design
- API introspection automation