# Application Question 7: Optimization Algorithm Application

**Difficulty Level:** Medium  
**Learning Objective:** Apply different optimization algorithms to update network parameters during backpropagation  
**Format:** Implementation Problem  
**Estimated Time:** 4 minutes

## Question

You are implementing a training loop for a neural network using the Adam optimizer. Given the following scenario, implement the parameter update step.

**Given Information:**
- Current weights: W = [[0.5, -0.2], [0.1, 0.8]]
- Computed gradients: ∇W = [[0.1, -0.05], [0.02, 0.15]]
- Learning rate: α = 0.001
- Adam parameters: β₁ = 0.9, β₂ = 0.999, ε = 1e-8
- Time step: t = 100
- Previous first moment: m = [[0.08, -0.04], [0.015, 0.12]]
- Previous second moment: v = [[0.01, 0.002], [0.0004, 0.018]]

**Task:** Calculate the updated weights using the Adam optimization algorithm. Show all intermediate steps including bias correction.

## Answer

**Adam Update Steps:**

**Step 1: Update biased first moment estimate**
```
m_new = β₁ * m + (1 - β₁) * ∇W
m_new = 0.9 * [[0.08, -0.04], [0.015, 0.12]] + 0.1 * [[0.1, -0.05], [0.02, 0.15]]
m_new = [[0.082, -0.041], [0.0155, 0.123]]
```

**Step 2: Update biased second moment estimate**
```
v_new = β₂ * v + (1 - β₂) * ∇W²
v_new = 0.999 * [[0.01, 0.002], [0.0004, 0.018]] + 0.001 * [[0.01, 0.0025], [0.0004, 0.0225]]
v_new = [[0.009999, 0.001998], [0.0003996, 0.017982]]
```

**Step 3: Bias correction**
```
m_hat = m_new / (1 - β₁^t) = m_new / (1 - 0.9^100) ≈ m_new / 1.0
v_hat = v_new / (1 - β₂^t) = v_new / (1 - 0.999^100) ≈ v_new / 0.095
```

**Step 4: Parameter update**
```
W_new = W - α * m_hat / (√v_hat + ε)
W_new = [[0.5, -0.2], [0.1, 0.8]] - 0.001 * [[0.82, -2.9], [2.45, 0.92]]
W_new ≈ [[0.4992, -0.1971], [0.0976, 0.7991]]
```

## Explanation

Adam optimization combines momentum and adaptive learning rates:
1. **Momentum (m):** Accumulates gradient history with exponential decay
2. **Adaptive Rates (v):** Scales learning rate based on gradient variance
3. **Bias Correction:** Compensates for initialization bias in early training steps
4. **Stability:** Epsilon prevents division by zero in adaptive scaling

## Related Concepts

- Adaptive optimization
- Momentum
- Learning rate scheduling
- Numerical stability