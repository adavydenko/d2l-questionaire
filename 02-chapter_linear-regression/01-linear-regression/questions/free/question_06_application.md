# Question 6: Application - Minibatch Selection

**Difficulty Level:** Medium  
**Question Type:** Scenario-based Multiple Choice  
**Learning Objective:** Test understanding of minibatch size selection in practice  
**Estimated Time:** 4 minutes

## Question

You're training a linear regression model on a dataset with 10,000 examples. You need to choose an appropriate minibatch size for minibatch stochastic gradient descent. Consider the following options:

A) Minibatch size = 1 (pure SGD)  
B) Minibatch size = 50  
C) Minibatch size = 128  
D) Minibatch size = 10,000 (full batch)

Rank these options from most to least appropriate, explaining your reasoning.

## Correct Answer
Ranking: C > B > A > D

## Explanation

**Best Choice - C) Minibatch size = 128:**
- Falls within the recommended range of 32-256
- Is a power of 2, which optimizes computational efficiency
- Provides good balance between statistical properties and computational speed
- Enables effective vectorization

**Second Choice - B) Minibatch size = 50:**
- Within reasonable range but not optimal
- Not a power of 2, potentially less computationally efficient
- Still provides reasonable balance

**Third Choice - A) Minibatch size = 1 (SGD):**
- Very noisy gradient estimates
- Slow convergence despite fast individual updates
- Doesn't leverage vectorization effectively
- Can be useful in some specialized cases

**Worst Choice - D) Minibatch size = 10,000 (full batch):**
- Requires entire dataset in memory
- Very slow updates
- May get stuck in poor local minima
- Computationally expensive per iteration

## Related Concepts
- Bias-variance tradeoff in gradient estimation
- Computational efficiency
- Memory constraints

## Reference
D2L Chapter: Linear Regression - Minibatch stochastic gradient descent