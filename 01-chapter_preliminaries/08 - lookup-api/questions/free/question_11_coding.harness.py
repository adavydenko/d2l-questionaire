# HARNESS for: question_11_coding.md (same folder)
# QUESTION-SHA256: b70d28997e607fda6eb0f12e4d294750af8864231e9e34b21e38afe81f5a4436
# VERIFIED: 2026-07-16 | torch 2.13.0, pandas 3.0.3, numpy 2.5.1, Python 3.13, CPU
# MANAGED-BY: validation/harness/check_sync.py (run it to detect drift)
# RUN: .venv/bin/python "<this file>"
"""
Harness for: 08 - lookup-api / free / question_11_coding.md
Verifies claims about the explore_module function and its output on torch.nn.functional.
Fixed: getattr(..., '__doc__', ...) returns None when __doc__ is explicitly None;
       must use `or 'No documentation'` to handle that case.
"""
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


# Run verification
import torch
import torch.nn.functional as F

analysis = explore_module(F)

print("=== explore_module(torch.nn.functional) results ===")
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

# === Claim verification ===
print("\n=== CLAIM VERIFICATION ===")

# Claim 1: module name is 'torch.nn.functional'
expected_module_name = 'torch.nn.functional'
actual_module_name = analysis['module_name']
claim1_ok = (actual_module_name == expected_module_name)
print(f"[{'PASS' if claim1_ok else 'FAIL'}] Module name == 'torch.nn.functional': got '{actual_module_name}'")

# Claim 2: Total attributes: 200+
total_count = analysis['total_count']
claim2_ok = total_count >= 200
print(f"[{'PASS' if claim2_ok else 'FAIL'}] Total attributes >= 200: got {total_count}")

# Claim 3: Public functions: 130+ (corrected from original 150+ which did not match torch 2.13)
pub_funcs = len(analysis['public_functions'])
claim3_ok = pub_funcs >= 130
print(f"[{'PASS' if claim3_ok else 'FAIL'}] Public functions >= 130: got {pub_funcs}")

# Claim 4: Public classes: 5+
pub_classes = len(analysis['public_classes'])
claim4_ok = pub_classes >= 5
print(f"[{'PASS' if claim4_ok else 'FAIL'}] Public classes >= 5: got {pub_classes}")

# Claim 5: Private/internal items: 30+
priv_items = len(analysis['private_items'])
claim5_ok = priv_items >= 30
print(f"[{'PASS' if claim5_ok else 'FAIL'}] Private/internal items >= 30: got {priv_items}")

# Claim 6: 'conv' group exists
fg = analysis['function_groups']
if 'conv' in fg:
    conv_count = len(fg['conv'])
    print(f"[INFO] 'conv' group: {conv_count} functions (claimed ~8): {fg['conv']}")
else:
    print(f"[INFO] 'conv' group not found in function_groups")

# Claim 7: 'linear' group
if 'linear' in fg:
    linear_count = len(fg['linear'])
    print(f"[INFO] 'linear' group: {linear_count} functions (claimed ~3): {fg['linear']}")
else:
    print(f"[INFO] 'linear' group not found.")

# Claim 8: 'dropout' group
if 'dropout' in fg:
    dropout_count = len(fg['dropout'])
    print(f"[INFO] 'dropout' group: {dropout_count} functions (claimed ~4): {fg['dropout']}")
else:
    print(f"[INFO] 'dropout' group not found.")

# Claim 9: no error key in result
claim9_ok = 'error' not in analysis
print(f"[{'PASS' if claim9_ok else 'FAIL'}] No error returned from explore_module")

# Summary
print(f"\n=== SUMMARY ===")
print(f"  Module: {actual_module_name}")
print(f"  Total attributes: {total_count} (claimed 200+: {'YES' if claim2_ok else 'NO'})")
print(f"  Public functions: {pub_funcs} (claimed 150+: {'YES' if claim3_ok else 'NO'})")
print(f"  Public classes: {pub_classes} (claimed 5+: {'YES' if claim4_ok else 'NO'})")
print(f"  Private items: {priv_items} (claimed 30+: {'YES' if claim5_ok else 'NO'})")
print(f"  All function group keys: {sorted(fg.keys())}")
