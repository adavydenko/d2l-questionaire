# HARNESS for: question_16_coding.md (same folder)
# QUESTION-SHA256: f3efceba6886b109f6e9f6a5f75a70c33f227d10180f53047f22ea7913c35ab2
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 08 - lookup-api / pro / question_16_coding.md
Verifying: APIExplorer class - smart_find, compare_help, safe_test, suggest_related
"""
import importlib
import io
import sys
from contextlib import redirect_stdout
import re

# ─── Sample Solution ──────────────────────────────────────────────────────────

class APIExplorer:
    def __init__(self, frameworks=None):
        if frameworks is None:
            frameworks = ['torch', 'tensorflow', 'jax.numpy']

        self.frameworks = {}
        self.framework_names = []

        for fw_name in frameworks:
            try:
                if '.' in fw_name:
                    main_module, sub_module = fw_name.split('.', 1)
                    main = importlib.import_module(main_module)
                    module = getattr(main, sub_module)
                else:
                    module = importlib.import_module(fw_name)

                self.frameworks[fw_name] = module
                self.framework_names.append(fw_name)
                print(f"Loaded {fw_name}")
            except ImportError:
                print(f"Could not load {fw_name}")

        print(f"\nReady to explore {len(self.frameworks)} frameworks!\n")

    def smart_find(self, keyword, framework=None):
        results = {}
        frameworks_to_search = [framework] if framework else self.framework_names

        for fw_name in frameworks_to_search:
            if fw_name not in self.frameworks:
                continue
            module = self.frameworks[fw_name]
            all_names = dir(module)
            matching_functions = [
                name for name in all_names
                if keyword.lower() in name.lower()
                and not name.startswith('_')
                and callable(getattr(module, name, None))
            ]
            results[fw_name] = matching_functions

        print(f"\n=== Functions containing '{keyword}' ===")
        for fw_name, functions in results.items():
            print(f"\n{fw_name}: {len(functions)} functions found")
            if functions:
                for func in sorted(functions)[:10]:
                    print(f"  - {func}")
                if len(functions) > 10:
                    print(f"  ... and {len(functions) - 10} more")
            else:
                print("  No matching functions found")

        return results

    def compare_help(self, function_name):
        help_info = {}
        print(f"\n=== Comparing help for '{function_name}' ===")

        for fw_name, module in self.frameworks.items():
            try:
                if hasattr(module, function_name):
                    func = getattr(module, function_name)
                    help_capture = io.StringIO()
                    with redirect_stdout(help_capture):
                        help(func)
                    help_text = help_capture.getvalue()
                    help_info[fw_name] = help_text
                    print(f"\n--- {fw_name}.{function_name} ---")
                    lines = help_text.split('\n')
                    for line in lines[:5]:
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
        if framework_name not in self.frameworks:
            return {"error": f"Framework '{framework_name}' not loaded"}

        module = self.frameworks[framework_name]

        if not hasattr(module, function_name):
            return {"error": f"Function '{function_name}' not found in {framework_name}"}

        try:
            func = getattr(module, function_name)
            result = func(*args, **kwargs)

            result_info = {
                "success": True,
                "result": result,
                "result_type": type(result).__name__,
                "result_str": str(result)[:200] + "..." if len(str(result)) > 200 else str(result)
            }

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
        if framework_name not in self.frameworks:
            return []

        module = self.frameworks[framework_name]
        all_functions = [
            name for name in dir(module)
            if not name.startswith('_') and callable(getattr(module, name, None))
        ]

        suggestions = set()

        patterns = {
            'ones': ['zeros', 'empty', 'full', 'eye', 'rand', 'randn'],
            'zeros': ['ones', 'empty', 'full', 'eye'],
            'rand': ['randn', 'randint', 'ones', 'zeros'],
            'conv': ['pool', 'batch', 'dropout', 'linear'],
            'linear': ['conv', 'relu', 'sigmoid', 'dropout']
        }

        for pattern, related in patterns.items():
            if pattern in function_name.lower():
                suggestions.update(related)

        prefix = function_name.split('_')[0] if '_' in function_name else function_name[:4]
        prefix_matches = [name for name in all_functions if name.startswith(prefix) and name != function_name]
        suggestions.update(prefix_matches[:5])

        if '_' in function_name:
            suffix = '_' + function_name.split('_')[-1]
            suffix_matches = [name for name in all_functions if name.endswith(suffix) and name != function_name]
            suggestions.update(suffix_matches[:5])

        valid_suggestions = [name for name in suggestions if name in all_functions]

        print(f"\n=== Suggestions related to '{function_name}' in {framework_name} ===")
        for suggestion in sorted(valid_suggestions)[:10]:
            print(f"  - {suggestion}")

        return valid_suggestions


# ─── TEST HARNESS ──────────────────────────────────────────────────────────────

print("=" * 60)
print("HARNESS: 08-lookup-api--pro--question_16_coding")
print("=" * 60)

# Only use torch (available); skip tensorflow and jax.numpy (not installed)
explorer = APIExplorer(frameworks=['torch'])

# ── CLAIM 1: smart_find('ones') returns a dict with 'torch' key
#    The list should be non-empty and all names should contain 'ones'
print("\n--- CLAIM 1: smart_find('ones') ---")
results = explorer.smart_find('ones')
assert isinstance(results, dict), "smart_find must return a dict"
assert 'torch' in results, "torch must be a key in results"
ones_funcs = results['torch']
assert isinstance(ones_funcs, list), "value must be a list"
assert len(ones_funcs) > 0, "should find at least one function with 'ones' in torch"
# All returned names should contain 'ones'
for fname in ones_funcs:
    assert 'ones' in fname.lower(), f"'{fname}' does not contain 'ones'"
print(f"CLAIM 1 PASS: found {len(ones_funcs)} torch functions containing 'ones': {sorted(ones_funcs)}")

# ── CLAIM 2: compare_help('ones') returns dict with torch key containing help text
print("\n--- CLAIM 2: compare_help('ones') ---")
help_info = explorer.compare_help('ones')
assert isinstance(help_info, dict), "compare_help must return a dict"
assert 'torch' in help_info, "torch must be in help_info"
assert isinstance(help_info['torch'], str), "help text should be a string"
assert len(help_info['torch']) > 0, "help text should not be empty"
assert 'ones' in help_info['torch'].lower() or 'tensor' in help_info['torch'].lower(), \
    "help text should contain relevant content"
print(f"CLAIM 2 PASS: got help text for torch.ones, length={len(help_info['torch'])}")

# ── CLAIM 3: safe_test('torch', 'ones', 2, 3) returns a 2x3 ones tensor
print("\n--- CLAIM 3: safe_test('torch', 'ones', 2, 3) ---")
test_result = explorer.safe_test('torch', 'ones', 2, 3)
assert isinstance(test_result, dict), "safe_test must return a dict"
assert test_result.get('success') is True, f"Expected success=True, got: {test_result}"
import torch
tensor = test_result['result']
assert isinstance(tensor, torch.Tensor), "result should be a torch.Tensor"
assert tensor.shape == torch.Size([2, 3]), f"Expected shape (2,3), got {tensor.shape}"
assert (tensor == 1.0).all(), "All values should be 1.0"
assert test_result['result_type'] == 'Tensor', f"Expected 'Tensor', got {test_result['result_type']}"
assert test_result['shape'] == torch.Size([2, 3]), f"Expected shape (2,3), got {test_result['shape']}"
print(f"CLAIM 3 PASS: safe_test returned 2x3 ones tensor, shape={test_result['shape']}, dtype={test_result['dtype']}")

# ── CLAIM 4: suggest_related('ones', 'torch') returns related functions
#    Pattern dict for 'ones' includes: ['zeros', 'empty', 'full', 'eye', 'rand', 'randn']
print("\n--- CLAIM 4: suggest_related('ones', 'torch') ---")
related = explorer.suggest_related('ones', 'torch')
assert isinstance(related, list), "suggest_related must return a list"
assert len(related) > 0, "should find at least some related functions"
# Core pattern-based suggestions that exist in torch
expected_core = ['zeros', 'empty', 'full', 'eye', 'rand', 'randn']
found_core = [f for f in expected_core if f in related]
print(f"CLAIM 4 PASS: suggest_related returned {len(related)} suggestions: {sorted(related)}")
print(f"  Pattern-based suggestions found: {found_core}")
assert len(found_core) >= 3, f"Expected at least 3 core pattern suggestions, found {len(found_core)}: {found_core}"

# ── CLAIM 5: Error handling - framework not loaded
print("\n--- CLAIM 5: safe_test with non-existent framework ---")
err_result = explorer.safe_test('tensorflow', 'ones', 2, 3)
assert isinstance(err_result, dict), "should return dict on error"
assert 'error' in err_result, "should have error key"
print(f"CLAIM 5 PASS: graceful error for unloaded framework: {err_result['error']}")

# ── CLAIM 6: Error handling - function not found
print("\n--- CLAIM 6: safe_test with non-existent function ---")
err_result2 = explorer.safe_test('torch', 'nonexistent_function_xyz', 2, 3)
assert isinstance(err_result2, dict), "should return dict on error"
assert 'error' in err_result2, "should have error key"
print(f"CLAIM 6 PASS: graceful error for missing function: {err_result2['error']}")

print("\n" + "=" * 60)
print("ALL CLAIMS VERIFIED SUCCESSFULLY")
print("=" * 60)
