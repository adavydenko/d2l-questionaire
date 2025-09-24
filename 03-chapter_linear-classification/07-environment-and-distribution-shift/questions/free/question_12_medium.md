# Question 12: Confusion Matrix for Label Shift

**Type:** Computational Problem  
**Difficulty:** Medium  
**Learning Objective:** Apply confusion matrix method for label shift correction  
**Estimated Time:** 7 minutes

## Question

You have a 3-class classifier with the following confusion matrix on validation data:

```
Confusion Matrix C:
        True Label
       0    1    2
    0 [0.8  0.1  0.1]
P   1 [0.1  0.7  0.2] 
r   2 [0.1  0.2  0.7]
e
d
```

On test data, your model's predictions have the following distribution:
μ(ŷ) = [0.5, 0.3, 0.2]

1. Set up the linear system to estimate the true test label distribution
2. Solve for the true label distribution p(y)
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

C^(-1) = (1/0.42) * [0.45  0.05  0.05]
                     [0.05  0.53  0.13]
                     [0.05  0.13  0.53]

p(y) ≈ [0.595, 0.238, 0.167]

**3. Importance Weights:**
For each class i: β_i = p(y_i) / q(y_i)

- β_0 = 0.595 / 0.33 ≈ 1.80
- β_1 = 0.238 / 0.33 ≈ 0.72  
- β_2 = 0.167 / 0.34 ≈ 0.49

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