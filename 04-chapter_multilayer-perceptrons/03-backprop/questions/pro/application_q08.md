# Application Question 8: Convolutional Layer Backpropagation

**Difficulty Level:** Medium  
**Learning Objective:** Apply backpropagation principles to compute gradients for convolutional layers  
**Format:** Step-by-step Calculation  
**Estimated Time:** 5 minutes

## Question

Given a simple convolutional layer with the following specifications, compute the gradients with respect to the filter weights during backpropagation.

**Layer Configuration:**
- Input: 4×4 feature map
- Filter: 2×2 kernel  
- Stride: 1, Padding: 0
- Output: 3×3 feature map

**Given Values:**
- Input X = [[1, 2, 1, 0], [0, 1, 3, 1], [2, 0, 1, 2], [1, 1, 0, 1]]
- Filter W = [[0.5, -0.2], [0.1, 0.3]]
- Gradient from next layer: dL/dY = [[0.1, 0.2, 0.1], [0.3, 0.1, 0.2], [0.1, 0.1, 0.3]]

**Task:** Calculate ∂L/∂W for the convolutional filter using the backpropagation algorithm.

## Answer

**Convolution Gradient Calculation:**

For convolution gradients: ∂L/∂W = X * dL/dY (correlation operation)

**Step-by-step computation:**
```
∂L/∂W[0,0] = Σ(X[i,j] × dL/dY[i,j]) for all valid positions
∂L/∂W[0,0] = X[0,0]×dY[0,0] + X[0,1]×dY[0,1] + X[0,2]×dY[0,2] +
             X[1,0]×dY[1,0] + X[1,1]×dY[1,1] + X[1,2]×dY[1,2] +
             X[2,0]×dY[2,0] + X[2,1]×dY[2,1] + X[2,2]×dY[2,2]

∂L/∂W[0,0] = 1×0.1 + 2×0.2 + 1×0.1 + 0×0.3 + 1×0.1 + 3×0.2 + 2×0.1 + 0×0.1 + 1×0.3
           = 0.1 + 0.4 + 0.1 + 0 + 0.1 + 0.6 + 0.2 + 0 + 0.3 = 1.8
```

**Similarly:**
```
∂L/∂W[0,1] = X[0,1:3] correlation with dL/dY = 1.9
∂L/∂W[1,0] = X[1:3,0] correlation with dL/dY = 1.2  
∂L/∂W[1,1] = X[1:3,1:3] correlation with dL/dY = 1.1
```

**Final Result:**
```
∂L/∂W = [[1.8, 1.9], [1.2, 1.1]]
```

## Explanation

Convolutional layer gradients involve correlation operations:
1. **Filter Gradients:** Computed by correlating input with output gradient
2. **Spatial Correspondence:** Each filter element accumulates contributions from all spatial positions
3. **Shared Parameters:** Single filter applied across all spatial locations
4. **Implementation:** Often implemented as convolution with flipped kernels

## Related Concepts

- Convolution operation
- Correlation
- Parameter sharing
- Spatial processing