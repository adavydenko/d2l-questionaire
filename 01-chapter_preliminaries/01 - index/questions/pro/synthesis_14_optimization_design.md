# Question 14: Optimization Algorithm Design — UWAGD Update Rule

## Question Metadata
- **Question Number**: 14
- **Question Type**: Multiple Choice (Single Best Answer)
- **Difficulty Level**: Hard (Synthesis & Analysis)
- **Learning Objective**: Test ability to synthesize calculus, probability, and automatic differentiation concepts to evaluate a novel optimization update rule
- **Bloom's Taxonomy Level**: Evaluate / Analyze
- **Related Topics**: Calculus (2.4), Linear Algebra (2.3), Probability (2.6), Automatic Differentiation (2.5)
- **Estimated Time to Answer**: 8-12 minutes

## Background

A researcher proposes the **Uncertainty-Weighted Adaptive Gradient Descent (UWAGD)** optimizer. Its core update equations are:

```
μ_t  = γ μ_{t-1}  + (1 - γ) g_t                    (gradient mean EMA)
σ_t² = γ σ_{t-1}² + (1 - γ)(g_t - μ_t)²            (gradient variance EMA)
α_t  = α_0 · exp(-λ |g_t|)                          (adaptive learning rate)
θ_{t+1} = θ_t - α_t ⊙ (σ_t² + ε)^{-1/2} ⊙ g_t    (parameter update)
```

where `γ = 0.9`, `α_0 = 0.001`, `λ = 0.1`, `ε = 1e-8`, and all operations are element-wise. The Python implementation below follows these equations directly:

```python
import torch

class UWAGDOptimizer:
    def __init__(self, base_lr=0.001, lambda_param=0.1,
                 gamma=0.9, eps=1e-8):
        self.base_lr = base_lr
        self.lambda_param = lambda_param
        self.gamma = gamma
        self.eps = eps
        self.gradient_mean = None
        self.gradient_variance = None

    def update(self, params, gradients):
        if self.gradient_mean is None:
            self.gradient_mean = torch.zeros_like(gradients)
            self.gradient_variance = torch.ones_like(gradients)

        # Step 1: update gradient mean EMA
        self.gradient_mean = (self.gamma * self.gradient_mean
                              + (1 - self.gamma) * gradients)

        # Step 2: update gradient variance EMA
        self.gradient_variance = (self.gamma * self.gradient_variance
                                  + (1 - self.gamma)
                                  * (gradients - self.gradient_mean) ** 2)

        # Step 3: compute uncertainty inverse
        uncertainty_inv = 1.0 / torch.sqrt(self.gradient_variance + self.eps)

        # Step 4: compute adaptive learning rate
        adaptive_lr = self.base_lr * torch.exp(
            -self.lambda_param * torch.abs(gradients)
        )

        # Step 5: apply update
        params -= adaptive_lr * uncertainty_inv * gradients
```

## Question

On the **very first call** to `update()` with `gradients = torch.tensor([2.0])`, which of the following correctly computes the **effective learning rate** (the scalar `adaptive_lr * uncertainty_inv` from steps 3-4) that multiplies `gradients` in step 5?

**A)** ≈ 0.000819, because `gradient_variance` is not updated on the first call — it is only initialized to 1.0 and step 2 is skipped — so `uncertainty_inv = 1.0` and `adaptive_lr = 0.001 · exp(-0.2) ≈ 0.000819`.

**B)** ≈ 0.000719, because step 2 uses the *old* `gradient_mean = 0.0` (from before step 1 runs), giving `gradient_variance = 0.9 · 1.0 + 0.1 · (2.0 - 0.0)² = 1.3`, so `uncertainty_inv = 1/√1.3 ≈ 0.877` and `adaptive_lr ≈ 0.000819`; product ≈ 0.000719.

**C)** ≈ 0.000740, because step 1 first updates `gradient_mean` to `0.9·0 + 0.1·2 = 0.2`, then step 2 uses this new value: `gradient_variance = 0.9·1.0 + 0.1·(2.0 - 0.2)² = 1.224`, giving `uncertainty_inv = 1/√1.224 ≈ 0.904` and `adaptive_lr = 0.001·exp(-0.2) ≈ 0.000819`; product ≈ 0.000740.

**D)** ≈ 0.000605, because step 2 correctly uses the updated `gradient_mean = 0.2`, giving `gradient_variance = 1.224` and `uncertainty_inv ≈ 0.904`, but the adaptive learning rate formula uses `|g|²` in the exponent: `adaptive_lr = 0.001 · exp(-0.1 · 2.0²) = 0.001 · exp(-0.4) ≈ 0.000670`; product ≈ 0.000605.

## Expected Answer

**Correct Answer: C**

### Full Worked Trace

**Initialization** (`gradient_mean is None` is True on the first call):
```python
gradient_mean     = torch.zeros_like(gradients)  # tensor([0.0])
gradient_variance = torch.ones_like(gradients)   # tensor([1.0])
```

**Step 1** — update gradient mean EMA:
```
gradient_mean = 0.9 * 0.0 + 0.1 * 2.0 = 0.2
```

**Step 2** — update gradient variance EMA (reads `self.gradient_mean`, which is now 0.2):
```
gradient_variance = 0.9 * 1.0 + 0.1 * (2.0 - 0.2)^2
                  = 0.9 + 0.1 * (1.8)^2
                  = 0.9 + 0.1 * 3.24
                  = 1.224
```

**Step 3** — uncertainty inverse:
```
uncertainty_inv = 1 / sqrt(1.224 + 1e-8) = 1 / 1.10635 ≈ 0.9039
```

**Step 4** — adaptive learning rate (exponent uses `|g|`, not `|g|²`):
```
adaptive_lr = 0.001 * exp(-0.1 * |2.0|) = 0.001 * exp(-0.2) ≈ 0.001 * 0.81873 ≈ 0.00081873
```

**Effective learning rate** (step 5 multiplier):
```
adaptive_lr * uncertainty_inv ≈ 0.00081873 * 0.9039 ≈ 0.000740
```

Verification with Python:
```python
import math
gm = 0.9 * 0.0 + 0.1 * 2.0               # 0.2
gv = 0.9 * 1.0 + 0.1 * (2.0 - gm) ** 2  # 1.224
ui = 1.0 / math.sqrt(gv + 1e-8)           # 0.9039
lr = 0.001 * math.exp(-0.1 * 2.0)         # 0.00081873
print(f"{lr * ui:.6f}")                   # 0.000740
```

### Why Each Distractor Is Wrong

| Option | Error |
|--------|-------|
| A | Assumes step 2 is skipped on first call; it is not — initialization only sets the starting state, then steps 1-2 execute unconditionally |
| B | Uses `gradient_mean = 0.0` in step 2; but step 1 already overwrites `self.gradient_mean` to 0.2 before step 2 reads it |
| D | Applies `exp(-λ |g|²)` instead of `exp(-λ |g|)` as specified in the algorithm |

### Key Concept: Sequential In-Place State Update

The central subtlety is that `self.gradient_mean` is **overwritten** in step 1, so when step 2 executes `(gradients - self.gradient_mean)`, it reads the *new* value (0.2), not the initial value (0.0). This differs from computing the mean and variance simultaneously from the same snapshot, and introduces a slight bias in the variance estimate — a common pitfall when implementing online statistics algorithms.

## Scoring Rubric

| Score | Criteria |
|-------|----------|
| 4/4 | Selects C; correctly traces the sequential update of `gradient_mean` before `gradient_variance` |
| 3/4 | Selects C without explaining the sequential-update subtlety |
| 1/4 | Selects B (correct adaptive_lr but wrong mechanism: uses old mean in variance step) |
| 0/4 | Selects A or D |

## Learning Connections

- **Automatic Differentiation (2.5)**: The optimizer consumes gradients produced by autograd; understanding gradient magnitudes is prerequisite to evaluating adaptive step sizes.
- **Probability (2.6)**: EMA-based variance estimation is a streaming estimator; using the updated mean in the same step introduces a slight bias compared to the Welford online algorithm.
- **Calculus (2.4)**: `exp(-λ|g|)` is a gradient-magnitude-dependent decay; larger gradients compress the learning rate exponentially.
- **Linear Algebra (2.3)**: All operations are element-wise (`⊙`); the scalar trace here generalizes directly to parameter tensors of any shape via broadcasting.

*Course: Introduction to Deep Learning*
*Chapter: 2. Preliminaries — Advanced Synthesis*
