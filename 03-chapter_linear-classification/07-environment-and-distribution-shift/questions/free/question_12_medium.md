# Question 12: Confusion Matrix for Label Shift

**Type:** Computational Problem  
**Difficulty:** Medium  
**Learning Objective:** Apply confusion matrix method for label shift correction  
**Estimated Time:** 7 minutes

## Question

You have a 3-class classifier with the following confusion matrix on validation data.

> **Convention used throughout this question:** C is defined so that entry C[i, j] = P(ŷ = i | y = j) — rows index the **predicted** class, columns index the **true** class. Under this convention each column sums to 1, and the label-shift identity is **C · p(y) = μ(ŷ)**.

```
Confusion Matrix C (rows = Predicted class, columns = True class):
Each column sums to 1.

              True 0   True 1   True 2
Pred 0        0.8      0.1      0.1
Pred 1        0.1      0.7      0.2
Pred 2        0.1      0.2      0.7
```

The inverse of this matrix is provided for your use:

```
C^(-1) ≈  [[ 1.286  -0.143  -0.143]
            [-0.143   1.571  -0.429]
            [-0.143  -0.429   1.571]]
```

On test data, your model's predictions have the following distribution:
μ(ŷ) = [0.5, 0.3, 0.2]

1. Set up the linear system to estimate the true test label distribution
2. Solve for the true label distribution p(y) (use the provided inverse)
3. If the source distribution was q(y) = [0.33, 0.33, 0.34], calculate the importance weights

## Answer

**Correct Answer:**

**1. Linear System Setup:**
C * p(y) = μ(ŷ)
```
[0.8  0.1  0.1] [p(y_0)]   [0.5]
[0.1  0.7  0.2] [p(y_1)] = [0.3]
[0.1  0.2  0.7] [p(y_2)]   [0.2]
```

**2. Solving for p(y):**
p(y) = C^(-1) * μ(ŷ)

det(C) = 0.35

C^(-1) = (1/0.35) * [ 0.45  -0.05  -0.05]
                     [-0.05   0.55  -0.15]
                     [-0.05  -0.15   0.55]

p(y) ≈ [0.571, 0.314, 0.114]

**Verification:** C * p(y) = [0.8·0.571 + 0.1·0.314 + 0.1·0.114,
                               0.1·0.571 + 0.7·0.314 + 0.2·0.114,
                               0.1·0.571 + 0.2·0.314 + 0.7·0.114]
                            ≈ [0.5, 0.3, 0.2] = μ(ŷ) ✓

**3. Importance Weights:**
For each class i: β_i = p(y_i) / q(y_i)

- β_0 = 0.571 / 0.33 ≈ 1.73
- β_1 = 0.314 / 0.33 ≈ 0.95
- β_2 = 0.114 / 0.34 ≈ 0.34

## Explanation

This method leverages the relationship that the observed predictions are a linear combination of true label probabilities weighted by the confusion matrix. By inverting this relationship, we can estimate the true target distribution and correct for label shift.

**Key assumptions:**
- Classifier is reasonably accurate (C is invertible)
- Same classes appear in both domains
- Label shift assumption holds

## Related Concepts
- Matrix Inversion
- Linear Systems
- Confusion Matrix Analysis
- Importance Weighting