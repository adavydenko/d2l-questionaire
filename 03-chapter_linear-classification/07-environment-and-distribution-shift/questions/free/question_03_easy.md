# Question 3: Empirical Risk vs True Risk

**Type:** True/False  
**Difficulty:** Easy  
**Learning Objective:** Understand the relationship between empirical and true risk  
**Estimated Time:** 2 minutes

## Question

True or False: Empirical risk is the exact same as the true risk in machine learning.

## Answer

**Correct Answer:** False

## Explanation

Empirical risk and true risk are related but distinct concepts:

**Empirical Risk:** The average loss over the training data, calculated as:
```
(1/n) * Σ l(f(x_i), y_i)
```

**True Risk:** The expectation of the loss over the entire population:
```
E_{p(x,y)} [l(f(x), y)]
```

Empirical risk is an *approximation* of the true risk using finite training data. We use empirical risk minimization as a practical strategy because we cannot access the entire population distribution. The goal is that empirical risk approximates true risk well when we have sufficient representative data.

## Related Concepts
- Law of Large Numbers
- Generalization Error
- Overfitting
- Statistical Learning Theory