# Question 12: Gradient Calculation Scenario

**Question Type**: Calculation Problem  
**Difficulty Level**: Medium  
**Learning Objective**: Calculate gradients for parameter updates in linear regression  
**Estimated Time**: 8 minutes  
**Related Concepts**: Gradients, Optimization, Parameter Updates, Backpropagation

## Question:

A linear regression model with one feature is being trained. Given:

**Current Parameters:**
- Weight: w = 2.0
- Bias: b = 1.0

**Training Example:**
- Feature: x = 3.0
- True label: y = 8.0
- Learning rate: η = 0.1

**Tasks:**
1. Calculate the current prediction ŷ
2. Compute the gradients ∂L/∂w and ∂L/∂b for squared loss
3. Determine the updated parameters after one gradient descent step
4. Verify the loss decreased

## Correct Answer:

**Step 1: Current Prediction**
ŷ = w × x + b = 2.0 × 3.0 + 1.0 = **7.0**

**Step 2: Gradient Calculations**

Error: e = ŷ - y = 7.0 - 8.0 = -1.0

**Weight gradient:**
∂L/∂w = ∂/∂w [1/2 × (w×x + b - y)²] = (w×x + b - y) × x = e × x
∂L/∂w = (-1.0) × 3.0 = **-3.0**

**Bias gradient:**
∂L/∂b = ∂/∂b [1/2 × (w×x + b - y)²] = (w×x + b - y) × 1 = e
∂L/∂b = -1.0 = **-1.0**

**Step 3: Parameter Updates**

w_new = w - η × ∂L/∂w = 2.0 - 0.1 × (-3.0) = 2.0 + 0.3 = **2.3**
b_new = b - η × ∂L/∂b = 1.0 - 0.1 × (-1.0) = 1.0 + 0.1 = **1.1**

**Step 4: Loss Verification**

**Original loss:**
L_old = 1/2 × (7.0 - 8.0)² = 1/2 × 1.0 = **0.5**

**New prediction:**
ŷ_new = w_new × x + b_new = 2.3 × 3.0 + 1.1 = 6.9 + 1.1 = 8.0

**New loss:**
L_new = 1/2 × (8.0 - 8.0)² = **0.0**

**Loss decreased:** ✓ (0.5 → 0.0)

## Explanation:

**Key Insights:**

1. **Gradient Direction**:
   - Both gradients were negative, indicating parameters should increase
   - This makes sense: we under-predicted (7.0 vs 8.0), so we need larger output

2. **Update Logic**:
   - Weight increase (2.0 → 2.3): Stronger feature influence
   - Bias increase (1.0 → 1.1): Higher baseline prediction
   - Both changes help increase the prediction

3. **Perfect Convergence**:
   - New prediction exactly matches target (8.0)
   - Loss reduced to zero in one step
   - This happens because linear regression with one example has a direct solution

**Gradient Formulas (General Case)**:
- ∂L/∂w = (1/n) × Σ(i=1 to n) [(ŷ^(i) - y^(i)) × x^(i)]
- ∂L/∂b = (1/n) × Σ(i=1 to n) [ŷ^(i) - y^(i)]

**Practical Notes**:
- Real training uses minibatches, not single examples
- Learning rates typically much smaller (0.001-0.01)
- Multiple epochs needed for convergence
- This example demonstrates the core mechanism of gradient descent

**Connection to Deep Learning**: These same gradient principles extend to neural networks, just with more complex chain rule applications.
