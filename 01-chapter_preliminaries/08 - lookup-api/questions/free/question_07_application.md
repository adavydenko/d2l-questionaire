# Question 7 - Application

**Difficulty Level:** Medium  
**Question Type:** Practical Problem  
**Learning Objective:** Apply documentation exploration to solve real debugging scenarios  
**Estimated Time:** 6 minutes

## Question

A junior developer on your team is getting an error when trying to create a tensor:

```python
import torch
# This produces an error:
tensor = torch.ones(size=(2,3), device='gpu', data_type=torch.float64)
```

Using the documentation exploration techniques from the material, describe the step-by-step process you would use to help them identify and fix the parameter names. Include the specific commands you would run.

## Correct Answer

**Step-by-step debugging process:**

1. **Get function documentation:**
   ```python
   help(torch.ones)
   ```
   
2. **Analyze the error:** The `help()` output reveals the correct parameter names:
   - `device` is correct
   - `data_type` should be `dtype`
   - `size` should be passed as positional arguments or using `*size`

3. **Corrected code:**
   ```python
   # Option 1: Positional arguments
   tensor = torch.ones(2, 3, device='cuda', dtype=torch.float64)
   
   # Option 2: Using size parameter (not standard)
   tensor = torch.ones(*[2,3], device='cuda', dtype=torch.float64)
   ```

**Additional debugging steps:**
- Check available devices: `help(torch.cuda)` or `torch.cuda.is_available()`
- Verify device name: should be `'cuda'` or `'cpu'`, not `'gpu'`

## Explanation

The `help(torch.ones)` command would show:
- Correct parameter names: `dtype` not `data_type`
- Correct device specification: `'cuda'` not `'gpu'`
- Proper way to pass shape: as positional arguments `(2, 3)` rather than `size=(2,3)`

This demonstrates how systematic documentation exploration can quickly resolve API usage errors.

## Related Concepts
- Debugging methodology
- API parameter validation
- PyTorch device management
- Error diagnosis techniques

## Real-world Application
This systematic approach to using documentation is essential for mentoring junior developers and quickly resolving common API usage errors in any framework.