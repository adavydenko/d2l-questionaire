# Application Question 7: Optimization Algorithm Application

**Difficulty Level:** Medium  
**Learning Objective:** Apply different optimization algorithms to update network parameters during backpropagation  
**Format:** Implementation Problem  
**Estimated Time:** 8 minutes

**Scope note:** Advanced synthesis question requiring detailed matrix arithmetic and careful tracking of bias-correction denominators for Adam. At t = 100, β₁^100 ≈ 2.66×10⁻⁵ (effectively 0) but β₂^100 ≈ 0.905 (not near 0), so the v̂ bias correction is substantial and must be applied. Intended as a challenging exam item; allow extra time or treat as bonus work in a 4-minute timed setting.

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
v_new = [[0.01000, 0.00200050], [0.00040, 0.01800450]]
```

**Step 3: Bias correction**
```
1 - β₁^t = 1 - 0.9^100 ≈ 1.0000   →  m_hat ≈ m_new
1 - β₂^t = 1 - 0.999^100 ≈ 0.09521 →  v_hat = v_new / 0.09521

m_hat = [[0.0820, -0.0410], [0.0155, 0.1230]]
v_hat = [[0.10503, 0.02101], [0.00420, 0.18911]]
```

**Step 4: Parameter update**
```
W_new = W - α * m_hat / (√v_hat + ε)

m_hat / (√v_hat + ε):
  [0,0]: 0.0820 / (√0.10503 + ε) = 0.0820 / 0.32409 ≈  0.2530
  [0,1]: -0.0410 / (√0.02101 + ε) = -0.0410 / 0.14496 ≈ -0.2829
  [1,0]: 0.0155 / (√0.00420 + ε) = 0.0155 / 0.06482 ≈  0.2391
  [1,1]: 0.1230 / (√0.18911 + ε) = 0.1230 / 0.43487 ≈  0.2829

W_new = [[0.5, -0.2], [0.1, 0.8]] - 0.001 * [[0.2530, -0.2829], [0.2391, 0.2829]]
W_new ≈ [[0.49975, -0.19972], [0.09976, 0.79972]]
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