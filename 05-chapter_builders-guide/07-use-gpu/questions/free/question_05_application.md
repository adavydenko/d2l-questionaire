# Question 5: Application (Medium)

## Question Type: Problem-solving Scenario
**Difficulty Level:** Medium  
**Learning Objective:** Analyze and solve tensor device mismatch problems

## Question Text:
A student is trying to run the following PyTorch code but encounters an error:

```python
device1 = torch.device('cuda:0')
device2 = torch.device('cuda:1')

X = torch.ones(3, 4, device=device1)
Y = torch.ones(3, 4, device=device2)
Z = X + Y  # Error occurs here
```

**Questions:**
1. What type of error will occur and why?
2. Provide two different solutions to fix this problem
3. Which solution would be more efficient and why?

## Correct Answer:

**1. Error Type and Cause:**
The code will raise a **RuntimeError** (device mismatch error). This occurs because PyTorch requires all tensors in an operation to reside on the same device. Here, `X` is on GPU 0 and `Y` is on GPU 1, violating this rule.

**2. Two Solutions:**

**Solution A - Move Y to device1:**
```python
X = torch.ones(3, 4, device=device1)
Y = torch.ones(3, 4, device=device2)
Y = Y.to(device1)  # Move Y to same device as X
Z = X + Y
```

**Solution B - Move X to device2:**
```python
X = torch.ones(3, 4, device=device1)
Y = torch.ones(3, 4, device=device2)
X = X.to(device2)  # Move X to same device as Y
Z = X + Y
```

**3. Efficiency Analysis:**
Both solutions have similar computational cost since they involve one tensor transfer. However, the choice depends on:
- **Memory availability** on each GPU
- **Subsequent operations** - choose the device where most future computations will occur
- **Data locality** - minimize total transfers throughout the program

In practice, you should move data to the device where the model resides or where most subsequent operations will take place.

## Detailed Explanation:
This scenario demonstrates the fundamental rule that **all tensors in an operation must reside on the same device**. The error occurs because:
- Deep learning frameworks cannot perform operations across different devices
- Each GPU has separate memory space
- Cross-device operations would require implicit data transfer, which frameworks avoid for performance transparency

The `.to(device)` method in PyTorch efficiently handles device transfers and returns the same tensor if it's already on the target device.

## Estimated Time to Answer: 10-12 minutes

## Related Concepts/Topics:
- Device mismatch errors
- Tensor device management
- Cross-device operations
- Memory and performance optimization
- PyTorch tensor methods
