# Question 17: Training vs. Generalization Error (Foundational)

**Question Type:** Fill-in-the-blank  
**Difficulty Level:** Easy  
**Learning Objective:** Test recall of mathematical definitions of training and generalization error  
**Estimated Time:** 3 minutes

## Question:
Complete the mathematical formulations for training and generalization error:

1. Training error (empirical risk): R_emp[X, y, f] = _______ ∑(i=1 to n) l(x^(i), y^(i), f(x^(i)))

2. Generalization error: R[p, f] = E_(x,y)~P [l(x, y, f(x))] = ∫∫ l(x, y, f(x)) _______ dx dy

## Correct Answer:
1. Training error: R_emp[X, y, f] = **1/n** ∑(i=1 to n) l(x^(i), y^(i), f(x^(i)))
2. Generalization error: R[p, f] = E_(x,y)~P [l(x, y, f(x))] = ∫∫ l(x, y, f(x)) **p(x, y)** dx dy

## Explanation:
- **Training error** is calculated as the average loss over the finite training dataset (1/n times the sum)
- **Generalization error** is the expected loss with respect to the true underlying probability distribution p(x,y)
- The key difference: training error is a finite sum over observed data, while generalization error is an expectation over the entire population distribution
- We can calculate training error exactly, but can only estimate generalization error using test sets

## Related Concepts:
- Empirical risk minimization
- Population vs. sample statistics
- Loss functions
- Statistical estimation