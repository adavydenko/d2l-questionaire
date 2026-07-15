# Question 10 - Medium

## Question Type
Problem Solving

## Difficulty Level
Medium

## Learning Objective
Apply label shift correction using confusion matrix

## Question
You have a 3-class classification problem with confusion matrix C = [[0.8, 0.1, 0.1], [0.1, 0.9, 0.0], [0.2, 0.1, 0.7]] and observed predictions μ(ŷ) = [0.4, 0.3, 0.3] on the target domain. Calculate the estimated true label distribution p(y) in the target domain.

## Answer Options
N/A

## Correct Answer
p(y) ≈ [0.375, 0.25, 0.375]. Calculated by solving C^T p(y) = μ(ŷ), so p(y) = (C^T)^(-1) μ(ŷ).

Step 1 — confirm C is row-stochastic: each row of C sums to 1 (0.8+0.1+0.1=1, 0.1+0.9+0.0=1, 0.2+0.1+0.7=1), confirming C[i,j] = P(ŷ=j | y=i).

Step 2 — set up the system: the marginal prediction frequency on the target domain is
  μ(ŷ=k) = Σ_j P(ŷ=k | y=j) · p(y=j) = Σ_j C[j,k] · p(y=j) = (C^T p(y))_k
so the system is C^T p(y) = μ(ŷ).

Step 3 — solve: (C^T)^(-1) ≈ [[1.3125, -0.1458, -0.3542], [-0.125, 1.125, -0.125], [-0.1875, 0.0208, 1.4792]].
Multiplying by μ = [0.4, 0.3, 0.3] gives p(y) ≈ [0.375, 0.25, 0.375], which sums to 1. ✓

Verification: C^T · [0.375, 0.25, 0.375] = [0.4, 0.3, 0.3] = μ(ŷ). ✓

## Detailed Explanation
Under label shift, the confusion matrix C is estimated on the source domain where ground-truth labels are available, with C[i,j] = P(ŷ=j | y=i). Because C is row-stochastic (each row sums to 1), the correct linear system linking the unknown target label distribution p(y) to the observable target prediction frequencies μ(ŷ) is:

  C^T p(y) = μ(ŷ)

(Not C p(y) = μ(ŷ).) The transpose arises because μ(ŷ=k) marginalizes over true classes j: it is Σ_j C[j,k]·p(y=j), i.e., the k-th column of C dotted with p(y), which equals the k-th entry of C^T p(y).

Solving p(y) = (C^T)^(-1) μ(ŷ) gives [0.375, 0.25, 0.375]. This differs from the observed prediction frequencies [0.4, 0.3, 0.3], indicating a moderate label shift: class 1 is under-represented in the target domain relative to classes 0 and 2. These estimated proportions can be used to reweight training examples (w(x,y) = p_target(y) / p_source(y)) for importance-weighted empirical risk minimization.

## Estimated Time
12 minutes

## Related Concepts
Linear Systems, Matrix Inversion, Class Rebalancing

---
*Generated for Deep Learning Course - Environment and Distribution Shift*  
*Date: 2025-09-19*
