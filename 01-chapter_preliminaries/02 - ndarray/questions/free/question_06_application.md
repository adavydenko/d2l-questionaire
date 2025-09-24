# Question 6: Tensor Operations Analysis

**Question Type:** Scenario-based Multiple Choice  
**Difficulty Level:** Medium  
**Learning Objective:** Students can analyze and predict the outcome of tensor operations  
**Estimated Time:** 4 minutes  

## Question Text

Consider the following sequence of tensor operations:

```python
import torch
X = torch.ones((2, 3))
Y = torch.arange(6).reshape(2, 3)
Z = X + Y
W = torch.cat([Z, Y], dim=1)
```

What will be the shape and a sample of values in tensor `W`?

A) Shape: (2, 6), Values: `[[1, 2, 3, 0, 1, 2], [4, 5, 6, 3, 4, 5]]`  
B) Shape: (4, 3), Values: `[[1, 2, 3], [4, 5, 6], [0, 1, 2], [3, 4, 5]]`  
C) Shape: (2, 6), Values: `[[1, 2, 3, 1, 2, 3], [4, 5, 6, 4, 5, 6]]`  
D) Shape: (2, 3), Values: `[[1, 2, 3], [4, 5, 6]]`  

## Answer Options
- **Correct Answer:** A) Shape: (2, 6), Values: `[[1, 2, 3, 0, 1, 2], [4, 5, 6, 3, 4, 5]]`

## Detailed Explanation

**Step-by-step analysis:**

1. **X = torch.ones((2, 3))** creates:
   ```
   [[1, 1, 1],
    [1, 1, 1]]
   ```

2. **Y = torch.arange(6).reshape(2, 3)** creates:
   ```
   [[0, 1, 2],
    [3, 4, 5]]
   ```

3. **Z = X + Y** (elementwise addition):
   ```
   [[1, 2, 3],
    [4, 5, 6]]
   ```

4. **W = torch.cat([Z, Y], dim=1)** concatenates along columns (axis 1):
   ```
   [[1, 2, 3, 0, 1, 2],
    [4, 5, 6, 3, 4, 5]]
   ```
   Shape: (2, 6) - same number of rows, columns = 3 + 3 = 6

**Why other options are wrong:**
- **B:** Wrong concatenation axis (shows dim=0 result)
- **C:** Incorrectly duplicates Z instead of concatenating Z and Y
- **D:** Shows only Z, ignoring the concatenation step

## Related Concepts/Topics
- Elementwise tensor operations
- Tensor concatenation along specific axes
- Shape transformation through operations
- Sequential operation analysis

## References
Section 2.1.3 "Operations" - Elementwise operations and concatenation