# Question 11: Application - Error Resolution

## **Difficulty Level:** Medium
## **Learning Objective:** Apply documentation tools to diagnose and fix function usage errors
## **Topic:** Debugging with Documentation

## **Question:**
**Scenario:** A junior developer in your team is getting errors with this code and asks for your help:

```python
import torch

# This code produces an error:
result = torch.ones(shape=(3, 4), dtype='float32', cuda=True)
print(result)
```

**Error message:**
```
TypeError: ones() got an unexpected keyword argument 'shape'
TypeError: ones() got an unexpected keyword argument 'cuda'
```

**Your task:**
1. What documentation command would you use first to understand the correct parameter names?
2. Identify the specific parameter errors in the code
3. Provide the corrected code
4. Explain how you would teach the developer to avoid similar errors in the future

## **Sample Answer:**

**1. Documentation command:**
```python
help(torch.ones)
# This reveals the correct parameter names and usage
```

**2. Parameter errors identified:**

From `help(torch.ones)` output, the correct parameters are:
- ❌ `shape=` → ✅ First positional argument or `size=`
- ❌ `dtype='float32'` → ✅ `dtype=torch.float32`
- ❌ `cuda=True` → ✅ `device='cuda'` or `device=torch.device('cuda')`

**3. Corrected code:**
```python
import torch

# Method 1: Using positional argument for size
result = torch.ones(3, 4, dtype=torch.float32, device='cuda')
print(result)

# Method 2: Using size parameter explicitly
result = torch.ones(size=(3, 4), dtype=torch.float32, device='cuda')
print(result)

# Method 3: With device availability check
device = 'cuda' if torch.cuda.is_available() else 'cpu'
result = torch.ones(3, 4, dtype=torch.float32, device=device)
print(result)
```

**4. Teaching approach:**

**Best practices to share:**
- **Always check documentation first:** Use `help()` before trying new parameters
- **Understand parameter types:** String literals vs torch constants (`'float32'` vs `torch.float32`)
- **Learn common patterns:** PyTorch uses `device` not `cuda`, `size` not `shape`
- **Test with simple examples:** Start with basic cases before adding complexity
- **Check availability:** Always verify GPU availability before using CUDA

**Debugging workflow to teach:**
1. Read error message carefully
2. Use `help()` to see correct parameter names
3. Compare your usage with documentation examples
4. Fix one parameter at a time
5. Test after each fix

## **Key Learning Points:**
- Documentation prevents common parameter naming errors
- Framework-specific conventions must be learned
- Error messages often point to parameter name issues
- `help()` is the first line of defense for debugging

## **Reference:** Chapter 2.7 Documentation - Using help() for error resolution

## **Estimated Time to Answer:** 12 minutes

## **Related Concepts:**
- Error diagnosis
- Parameter validation
- Framework-specific syntax
- Mentoring and teaching strategies