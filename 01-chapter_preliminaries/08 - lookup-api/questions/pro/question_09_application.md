# Question 9: Application - Practical Problem Solving

## **Difficulty Level:** Medium
## **Learning Objective:** Apply API exploration to solve real development challenges
## **Topic:** Parameter Optimization and Function Customization

## **Question:**
**Scenario:** You're implementing a neural network initialization function and need to create weight tensors with specific properties. You know that `torch.ones()` exists, but you need to:

1. Create tensors with 64-bit floating-point precision (float64 instead of the default float32)
2. Place the tensor on GPU if available
3. Enable gradient computation for the tensor

You've never used these specific parameters before.

**Tasks:**
a) What command would you use to discover all available parameters for `torch.ones()`?
b) How would you determine the correct parameter names and values for each requirement?
c) Write the final function call that meets all three requirements
d) How would you verify that your tensor has the correct properties?

## **Sample Answer:**

**a) Discover available parameters:**
```python
help(torch.ones)
# This shows all parameters: size, out, dtype, layout, device, requires_grad
```

**b) Determine correct parameter names and values:**
```python
# From help() output, identify:
# - dtype: for data type (torch.float64)
# - device: for GPU placement (torch.device('cuda') if available)
# - requires_grad: for gradient computation (True)

# Check GPU availability:
torch.cuda.is_available()
```

**c) Final function call:**
```python
# Complete solution meeting all requirements:
device = 'cuda' if torch.cuda.is_available() else 'cpu'
tensor = torch.ones(3, 4, 
                    dtype=torch.float64, 
                    device=device, 
                    requires_grad=True)
```

**d) Verify tensor properties:**
```python
print(f"Data type: {tensor.dtype}")           # Should show torch.float64
print(f"Device: {tensor.device}")             # Should show cuda:0 or cpu
print(f"Requires grad: {tensor.requires_grad}") # Should show True
print(f"Shape: {tensor.shape}")               # Should show torch.Size([3, 4])
print(f"Values: {tensor}")                     # Should show tensor of 1s
```

## **Key Learning Points:**
- `help()` reveals all function parameters and their purposes
- Parameter names are consistent across PyTorch functions
- Verification is crucial to ensure requirements are met
- GPU availability should be checked before using CUDA device

## **Common Mistakes to Address:**
- Forgetting to check GPU availability before specifying 'cuda'
- Using wrong parameter names (e.g., `data_type` instead of `dtype`)
- Not verifying the final tensor properties

## **Reference:** PyTorch documentation - Function parameter exploration (`help()`, `dir()`)

## **Estimated Time to Answer:** 10 minutes

## **Related Concepts:**
- PyTorch tensor creation
- Parameter customization
- GPU programming
- Gradient computation setup